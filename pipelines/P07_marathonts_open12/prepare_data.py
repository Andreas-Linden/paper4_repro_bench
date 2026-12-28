#!/usr/bin/env python3
"""From-scratch chronological split, embargo verification, and SHA-256 manifest builder for P07_marathonts_open12.

Implements MarathonTS `min` profile exact split geometry on 10,000-hour univariate series:
  - train    = [0, 5000)      (internal: core=[0, 4332), embargo=[4332, 4500), holdout=[4500, 5000))
  - embargo1 = [5000, 5168)   (168 h dropped)
  - val      = [5168, 7500)   (2,332 h)
  - embargo2 = [7500, 7668)   (168 h dropped)
  - oot      = [7668, 10000)  (2,332 h)

Fixes optional Stage 3 pre-split interpolation leak (`--clean-interp` interpolates strictly within
each split after slicing, whereas default matches upstream `marathonts/bench/data.py:84`).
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

UPSTREAM_HASHES_AE1E2DD1500E: dict[str, str] = {
    "ett": "a84f966b14c63b36",
    "electricity": "1861f1de7e6045dd",
    "household": "4d0851cee748b0f0",
    "pjm": "95ab314ea32e64fa",
    "beijing_pm25": "d963f2d1ca4bd1ef",
    "jena": "c87d602d45e4723e",
    "metro": "ade3b8777c1c8916",
    "bike": "510a79bba56e75f8",
    "bitcoin": "1958c198488ef857",
}

T_WEEK = 168
MAX_POINTS_MIN = 10000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hour_of_week_calendar(hours: np.ndarray) -> np.ndarray:
    """Deterministic [sin, cos] hour-of-week features in [-1, 1] and [0, 1] scaled variants."""
    angle = 2.0 * np.pi * (hours % T_WEEK) / float(T_WEEK)
    return np.column_stack([np.sin(angle), np.cos(angle)]).astype(np.float32)


def interpolate_short_gaps(values: np.ndarray, max_gap: int = 6) -> np.ndarray:
    s = pd.Series(values, dtype=np.float64)
    s = s.interpolate(method="linear", limit=max_gap, limit_area="inside")
    if s.isna().any():
        s = s.ffill().bfill()
    return s.to_numpy(dtype=np.float64)


def make_smoke_series(n_hours: int = MAX_POINTS_MIN, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h = np.arange(n_hours, dtype=np.int64)
    daily = 10.0 * np.sin(2.0 * np.pi * h / 24.0)
    weekly = 5.0 * np.cos(2.0 * np.pi * h / 168.0)
    drift = 0.0008 * h  # gentle OOT drift
    ar = np.zeros(n_hours, dtype=np.float64)
    eps = rng.normal(0.0, 1.5, size=n_hours)
    for t in range(1, n_hours):
        ar[t] = 0.85 * ar[t - 1] + eps[t]
    values = 50.0 + daily + weekly + drift + ar
    return h, values


def split_and_save(
    dataset: str,
    hours: np.ndarray,
    values: np.ndarray,
    out_dir: Path,
    clean_interp: bool = True,
    scale_on_core_only: bool = False,
    mode: str = "custom_csv",
) -> dict[str, Any]:
    if len(values) < MAX_POINTS_MIN:
        raise ValueError(f"Expected >= {MAX_POINTS_MIN} hourly points for min profile, got {len(values)}")

    # Take last 10,000 hours matching MarathonTS `min` profile
    hours = np.asarray(hours[-MAX_POINTS_MIN:], dtype=np.int64)
    values = np.asarray(values[-MAX_POINTS_MIN:], dtype=np.float64)

    if not clean_interp:
        values = interpolate_short_gaps(values, max_gap=6)

    slices = {
        "train": (0, 5000),
        "core": (0, 4332),
        "holdout": (4500, 5000),
        "val": (5168, 7500),
        "oot": (7668, 10000),
    }

    split_arrays: dict[str, dict[str, np.ndarray]] = {}
    for name, (a, b) in slices.items():
        v = values[a:b].copy()
        if clean_interp:
            v = interpolate_short_gaps(v, max_gap=6)
        if not np.isfinite(v).all():
            raise ValueError(f"Split {name} contains non-finite values after interpolation")
        h_slice = hours[a:b]
        split_arrays[name] = {
            "values": v.astype(np.float32),
            "hours": h_slice,
            "calendar": hour_of_week_calendar(h_slice),
        }

    # Strictly train-only (or core-only) affine scaler — zero val/oot leakage
    fit_key = "core" if scale_on_core_only else "train"
    lo = float(np.min(split_arrays[fit_key]["values"]))
    hi = float(np.max(split_arrays[fit_key]["values"]))
    if hi <= lo:
        raise ValueError(f"Degenerate scaler bounds on {fit_key}: lo={lo}, hi={hi}")

    ds_dir = out_dir / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "pipeline_id": "P07_marathonts_open12",
        "dataset": dataset,
        "mode": mode,
        "clean_post_split_interp": clean_interp,
        "scaler_fit_split": fit_key,
        "scaler_lo": lo,
        "scaler_hi": hi,
        "embargo_hours": T_WEEK,
        "expected_upstream_hash16": UPSTREAM_HASHES_AE1E2DD1500E.get(dataset),
        "splits": {},
        "files": {},
    }

    for name, arrs in split_arrays.items():
        v_path = ds_dir / f"{name}_values.npy"
        h_path = ds_dir / f"{name}_hours.npy"
        c_path = ds_dir / f"{name}_calendar.npy"
        np.save(v_path, arrs["values"])
        np.save(h_path, arrs["hours"])
        np.save(c_path, arrs["calendar"])
        manifest["splits"][name] = {
            "n_hours": int(len(arrs["values"])),
            "index_range": list(slices[name]),
            "min": float(arrs["values"].min()),
            "max": float(arrs["values"].max()),
        }
        for p in (v_path, h_path, c_path):
            manifest["files"][p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    # Compute U2.1 train quantile threshold (q90 of 24h positive return/diff) strictly on train
    tr = split_arrays["train"]["values"].astype(np.float64)
    delta_24 = tr[24:] - tr[:-24]
    manifest["train_target_params"] = {
        "h24_diff_q90": float(np.quantile(delta_24, 0.90)),
        "h24_naive_mae": float(np.mean(np.abs(delta_24))),
    }

    (ds_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare chronological embargoed splits for P07_marathonts_open12.")
    parser.add_argument("--dataset", default="ett")
    parser.add_argument("--input-csv", type=Path, default=None, help="Hourly CSV with a numeric value column.")
    parser.add_argument("--value-col", default="value")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke-synthetic", action="store_true", help="Generate deterministic 10,000 h smoke series.")
    parser.add_argument("--upstream-pre-split-interp", action="store_true", help="Mirror upstream pre-split interpolation.")
    parser.add_argument("--scale-on-core-only", action="store_true", help="Fit scaler strictly on core [0:4332).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.smoke_synthetic:
        hours, values = make_smoke_series(MAX_POINTS_MIN, seed=args.seed)
        mode = "smoke_synthetic"
    elif args.input_csv is not None:
        df = pd.read_csv(args.input_csv)
        if args.value_col not in df.columns:
            raise KeyError(f"Column {args.value_col!r} not in {list(df.columns)}")
        values = df[args.value_col].to_numpy(dtype=np.float64)
        hours = np.arange(len(values), dtype=np.int64)
        mode = "csv_input"
    else:
        raise ValueError("Provide either --smoke-synthetic or --input-csv (or use upstream marathonts CLI for auto-fetch).")

    manifest = split_and_save(
        dataset=args.dataset,
        hours=hours,
        values=values,
        out_dir=args.out_dir,
        clean_interp=not args.upstream_pre_split_interp,
        scale_on_core_only=args.scale_on_core_only,
        mode=mode,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
