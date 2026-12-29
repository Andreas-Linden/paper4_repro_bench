#!/usr/bin/env python3
"""From-scratch data preparation, strict chronological split, and SHA-256 manifest for P04_electricity_forecast.

Canonical Electricity NIPS (`electricity_nips`, K=370 customers, hourly 168 -> 24, total_length=6001) protocol:
  - Train series: [0, 5713)  -> 5,713 hours (5,522 stride-1 W=192 windows)
  - Scaler fit:   [0, 5713)  -> STRICTLY train-only (fixes CSDI's [0, 5833) val-period scaler leak
                                and TSDiff's `_, val_gen` validation-in-train leak)
  - Val targets:  [5713, 5833) -> 5 rolling 24h windows (starts: 5545, 5569, 5593, 5617, 5641)
  - Test targets: [5833, 6001) -> 7 rolling 24h windows (starts: 5665, 5689, 5713, 5737, 5761, 5785, 5809;
                                  2014-09-01 to 2014-09-07; history 168h + forecast 24h = W=192)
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
from scipy.signal import lfilter

PIPELINE_ID = "P04_electricity_forecast"
DATASET_NAME = "electricity_nips"

HISTORY_LEN = 168
PRED_LEN = 24
WINDOW_LEN = HISTORY_LEN + PRED_LEN  # 192
N_VAL_WINDOWS = 5
N_TEST_WINDOWS = 7
VALID_LEN = PRED_LEN * N_VAL_WINDOWS  # 120
TEST_LEN = PRED_LEN * N_TEST_WINDOWS  # 168

TRAIN_END = 5713
VAL_END = 5833
TEST_END = 6001

# Exact CSDI dataset_forecasting.py:36-43 rolling window start offsets (window = [s, s + 192), target = [s + 168, s + 192))
VAL_START_INDICES: list[int] = [TRAIN_END - HISTORY_LEN + PRED_LEN * i for i in range(N_VAL_WINDOWS)]
TEST_START_INDICES: list[int] = [VAL_END - HISTORY_LEN + PRED_LEN * i for i in range(N_TEST_WINDOWS)]

CALENDAR_ORIGIN_ISO = "2014-01-01T00:00:00"
CALENDAR_ORIGIN_DOW = 2  # 2014-01-01 is Wednesday (Mon=0 .. Sun=6)

STD_FLOOR = 1e-8
MEAN_ABS_FLOOR = 1e-7


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_synthetic_electricity(
    n_customers: int = 370,
    total_length: int = TEST_END,
    seed: int = 42,
) -> np.ndarray:
    """Generate a fast, realistic non-negative multi-customer hourly load matrix (6001, K).

    Includes shared diurnal & weekly harmonics, seasonal envelope, correlated latent AR(1) grid/weather
    factors (driving genuine cross-customer covariance), idiosyncratic customer AR(1) fluctuations,
    and heterogeneous log-normal customer load scales. Runs in < 0.3s for (6001, 370) in pure NumPy/SciPy.
    """
    if n_customers < 1:
        raise ValueError(f"n_customers must be >= 1, got {n_customers}")
    if total_length != TEST_END:
        raise ValueError(f"Expected total_length={TEST_END}, got {total_length}")

    rng = np.random.default_rng(seed)

    # Exact hourly calendar anchored at 2014-01-01 00:00:00 (Wednesday)
    timestamps = pd.date_range(CALENDAR_ORIGIN_ISO, periods=total_length, freq="h")
    hour = timestamps.hour.to_numpy(dtype=np.float64)
    dow = timestamps.dayofweek.to_numpy(dtype=np.float64)
    t_idx = np.arange(total_length, dtype=np.float64)

    # Heterogeneous customer baselines & scales (log-normal span ~15 to ~2500 kW)
    base_scale = np.exp(rng.normal(loc=5.2, scale=0.85, size=n_customers))  # (K,)
    diurnal_amp = rng.uniform(0.22, 0.42, size=n_customers)
    diurnal_phase = rng.uniform(-0.35, 0.35, size=n_customers)
    evening_amp = rng.uniform(0.06, 0.16, size=n_customers)
    weekend_drop = rng.uniform(0.05, 0.28, size=n_customers)

    # Shared diurnal harmonics (peak afternoon/evening, trough ~04:00)
    h_rad = 2.0 * np.pi * hour[:, None] / 24.0
    diurnal = (
        diurnal_amp[None, :] * np.sin(h_rad - 2.1 + diurnal_phase[None, :])
        + evening_amp[None, :] * np.cos(2.0 * h_rad - 0.8)
    )

    # Weekly harmonic + weekend load dip (Sat=5, Sun=6)
    is_weekend = (dow >= 5.0).astype(np.float64)[:, None]
    weekly = -weekend_drop[None, :] * is_weekend + 0.04 * np.cos(2.0 * np.pi * dow[:, None] / 7.0)

    # Smooth Jan-Sep seasonal envelope (higher winter/summer demand)
    seasonal = 1.0 + 0.12 * np.cos(2.0 * np.pi * (t_idx[:, None] / (365.0 * 24.0)))

    # Shared correlated latent grid/weather factors (strong positive cross-customer correlation)
    n_factors = 6
    factor_eps = rng.normal(0.0, 1.0, size=(total_length, n_factors))
    factors = np.empty_like(factor_eps)
    phis = np.linspace(0.86, 0.96, n_factors)
    for j in range(n_factors):
        f_j = lfilter([1.0], [1.0, -phis[j]], factor_eps[:, j])
        factors[:, j] = f_j / max(float(np.std(f_j)), 1e-8)

    # Factor 0 is a strictly positive-loaded common grid/temperature factor; factors 1..5 are sector factors
    loadings = np.empty((n_factors, n_customers), dtype=np.float64)
    loadings[0] = rng.uniform(0.10, 0.20, size=n_customers)
    loadings[1:] = rng.normal(0.0, 0.06, size=(n_factors - 1, n_customers))
    shared_component = factors @ loadings  # (T, K)

    # Per-customer idiosyncratic AR(1) + white observation noise
    idio_eps = rng.normal(0.0, 0.055, size=(total_length, n_customers))
    idio_ar = lfilter([1.0], [1.0, -0.70], idio_eps, axis=0)
    white = rng.normal(0.0, 0.03, size=(total_length, n_customers))

    # Multiplicative positive load structure with floor >= 0.0
    rel_load = seasonal * (1.0 + diurnal + weekly + shared_component + idio_ar + white)
    load = base_scale[None, :] * np.maximum(rel_load, 0.02)
    return load.astype(np.float32)


def load_raw_npy(raw_npy: Path) -> np.ndarray:
    if not raw_npy.exists():
        raise FileNotFoundError(f"Raw .npy file not found: {raw_npy}")
    arr = np.load(raw_npy)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (6001, K), got shape {arr.shape}")
    if arr.shape[0] != TEST_END:
        raise ValueError(
            f"Expected exact total_length={TEST_END} rows (5833 GluonTS train + 168 test), got {arr.shape[0]}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"Raw array {raw_npy} contains NaN or Inf values")
    if float(np.min(arr)) < 0.0:
        raise ValueError(
            f"Electricity load data must be non-negative, found min={float(np.min(arr))}"
        )
    return arr.astype(np.float32, copy=False)


def extract_rolling_windows(data: np.ndarray, start_indices: list[int]) -> np.ndarray:
    windows = np.stack([data[s : s + WINDOW_LEN, :] for s in start_indices], axis=0)
    return windows.astype(np.float32, copy=False)


def fit_train_only_scaler(train_series: np.ndarray) -> dict[str, Any]:
    """Fit per-customer standardizer (mean, std) and GluonTS mean-abs scale strictly on [0, 5713)."""
    assert train_series.ndim == 2 and train_series.shape[0] == TRAIN_END, (
        f"Scaler MUST be fit strictly on train_series of length {TRAIN_END}, got {train_series.shape}"
    )
    x64 = train_series.astype(np.float64)
    mean = np.mean(x64, axis=0)
    raw_std = np.std(x64, axis=0, ddof=0)
    zero_std_mask = raw_std <= STD_FLOOR
    std = np.where(zero_std_mask, 1.0, raw_std)
    mean_abs = np.maximum(np.mean(np.abs(x64), axis=0), MEAN_ABS_FLOOR)

    return {
        "pipeline_id": PIPELINE_ID,
        "dataset": DATASET_NAME,
        "scaler_fit_slice": f"[0, {TRAIN_END})",
        "scaler_fit_start": 0,
        "scaler_fit_end": TRAIN_END,
        "n_customers": int(train_series.shape[1]),
        "std_ddof": 0,
        "std_floor": STD_FLOOR,
        "mean_abs_floor": MEAN_ABS_FLOOR,
        "zero_std_channels": [int(i) for i in np.flatnonzero(zero_std_mask)],
        "calendar_origin_iso": CALENDAR_ORIGIN_ISO,
        "calendar_origin_dow": CALENDAR_ORIGIN_DOW,
        "val_start_indices": VAL_START_INDICES,
        "test_start_indices": TEST_START_INDICES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "mean_abs": mean_abs.tolist(),
    }


def prepare_pipeline_data(
    data: np.ndarray,
    out_dir: Path,
    mode: str,
    seed: int | None = None,
    raw_source: str | None = None,
) -> dict[str, Any]:
    # Hard split-boundary integrity assertions
    assert TRAIN_END == 5713 < VAL_END == 5833 < TEST_END == 6001, (
        f"Broken chronological split boundaries: {TRAIN_END}, {VAL_END}, {TEST_END}"
    )
    if data.ndim != 2 or data.shape[0] != TEST_END:
        raise ValueError(f"Expected (6001, K) matrix, got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("Input load matrix contains NaN/Inf")
    if float(np.min(data)) < 0.0:
        raise ValueError(f"Input load matrix contains negative values (min={float(np.min(data))})")

    data_f32 = data.astype(np.float32, copy=False)
    n_customers = int(data_f32.shape[1])

    # Strictly disjoint chronological slicing
    train_series = data_f32[:TRAIN_END, :].copy()  # (5713, K)
    val_windows = extract_rolling_windows(data_f32, VAL_START_INDICES)    # (5, 192, K)
    test_windows = extract_rolling_windows(data_f32, TEST_START_INDICES)  # (7, 192, K)

    # Verify exact non-overlapping target coverage of val [5713, 5833) and test [5833, 6001)
    assert train_series.shape == (TRAIN_END, n_customers)
    assert val_windows.shape == (N_VAL_WINDOWS, WINDOW_LEN, n_customers)
    assert test_windows.shape == (N_TEST_WINDOWS, WINDOW_LEN, n_customers)
    assert VAL_START_INDICES[0] + HISTORY_LEN == TRAIN_END
    assert VAL_START_INDICES[-1] + WINDOW_LEN == VAL_END
    assert TEST_START_INDICES[0] + HISTORY_LEN == VAL_END
    assert TEST_START_INDICES[-1] + WINDOW_LEN == TEST_END

    val_targets_flat = val_windows[:, HISTORY_LEN:, :].reshape(VALID_LEN, n_customers)
    test_targets_flat = test_windows[:, HISTORY_LEN:, :].reshape(TEST_LEN, n_customers)
    assert np.array_equal(val_targets_flat, data_f32[TRAIN_END:VAL_END, :])
    assert np.array_equal(test_targets_flat, data_f32[VAL_END:TEST_END, :])

    # Fit scalers STRICTLY on train_series = data[:5713] (zero val/test leakage)
    scaler_stats = fit_train_only_scaler(train_series)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_series.npy"
    val_path = out_dir / "val_windows.npy"
    test_path = out_dir / "test_windows.npy"
    scaler_path = out_dir / "scaler_stats.json"
    manifest_path = out_dir / "manifest.json"

    np.save(train_path, train_series)
    np.save(val_path, val_windows)
    np.save(test_path, test_windows)
    scaler_path.write_text(json.dumps(scaler_stats, indent=2) + "\n", encoding="utf-8")

    exported_files = [train_path, val_path, test_path, scaler_path]
    file_hashes = {
        p.name: {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)}
        for p in exported_files
    }

    manifest: dict[str, Any] = {
        "pipeline_id": PIPELINE_ID,
        "dataset": DATASET_NAME,
        "mode": mode,
        "seed": seed,
        "raw_source": raw_source,
        "split_topology": "CHRONOLOGICAL_SPLIT",
        "scaler_fit_slice": f"[0, {TRAIN_END})",
        "leakage_guards": {
            "strict_chronological_order": bool(TRAIN_END == 5713 < VAL_END == 5833 < TEST_END == 6001),
            "val_excluded_from_scaler": True,
            "test_excluded_from_scaler": True,
            "fixes_csdi_val_scaler_leak": True,
            "fixes_tsdiff_val_in_train_leak": True,
        },
        "geometry": {
            "total_length": TEST_END,
            "n_customers": n_customers,
            "history_length": HISTORY_LEN,
            "pred_length": PRED_LEN,
            "window_length": WINDOW_LEN,
            "train_end": TRAIN_END,
            "val_end": VAL_END,
            "test_end": TEST_END,
            "train_stride1_windows": TRAIN_END - WINDOW_LEN + 1,
            "val_start_indices": VAL_START_INDICES,
            "test_start_indices": TEST_START_INDICES,
            "calendar_origin_iso": CALENDAR_ORIGIN_ISO,
            "calendar_origin_dow": CALENDAR_ORIGIN_DOW,
        },
        "splits": {
            "train_series": {
                "shape": list(train_series.shape),
                "index_range": [0, TRAIN_END],
                "min": float(train_series.min()),
                "max": float(train_series.max()),
                "mean": float(train_series.mean()),
            },
            "val_windows": {
                "shape": list(val_windows.shape),
                "target_index_range": [TRAIN_END, VAL_END],
                "window_starts": VAL_START_INDICES,
                "target_min": float(val_targets_flat.min()),
                "target_max": float(val_targets_flat.max()),
            },
            "test_windows": {
                "shape": list(test_windows.shape),
                "target_index_range": [VAL_END, TEST_END],
                "window_starts": TEST_START_INDICES,
                "target_min": float(test_targets_flat.min()),
                "target_max": float(test_targets_flat.max()),
            },
        },
        "files": file_hashes,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare strict chronological splits and train-only [0, 5713) scalers for P04_electricity_forecast."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for prepared splits & manifests.")
    parser.add_argument(
        "--raw-npy",
        type=Path,
        default=None,
        help="Path to raw electricity_nips .npy matrix of shape (6001, K).",
    )
    parser.add_argument(
        "--smoke-synthetic",
        action="store_true",
        help="Generate realistic non-negative multi-customer hourly load matrix (6001, K) offline.",
    )
    parser.add_argument(
        "--n-customers",
        type=int,
        default=370,
        help="Number of customers K for --smoke-synthetic mode (default: 370).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --smoke-synthetic mode.")
    args = parser.parse_args()

    if args.smoke_synthetic and args.raw_npy is not None:
        raise ValueError("Specify either --smoke-synthetic or --raw-npy, not both.")
    if not args.smoke_synthetic and args.raw_npy is None:
        raise ValueError("Provide either --smoke-synthetic or --raw-npy PATH.")

    if args.smoke_synthetic:
        data = generate_synthetic_electricity(
            n_customers=args.n_customers,
            total_length=TEST_END,
            seed=args.seed,
        )
        manifest = prepare_pipeline_data(
            data=data,
            out_dir=args.out_dir,
            mode="smoke_synthetic",
            seed=args.seed,
            raw_source="deterministic_synthetic_electricity_generator",
        )
    else:
        assert args.raw_npy is not None
        data = load_raw_npy(args.raw_npy)
        manifest = prepare_pipeline_data(
            data=data,
            out_dir=args.out_dir,
            mode="raw_npy",
            seed=None,
            raw_source=str(args.raw_npy.resolve()),
        )

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
