#!/usr/bin/env python3
"""Exact DISB WindowAxial packing/decoding adapter for P04_electricity_forecast.

Packing Contract:
  - Window length: W = 192 (168h observed history + 24h forecast horizon)
  - Continuous channels: q = K (370 customers), standardized strictly via train-only [0, 5713) scaler stats
  - Categorical channels: 0
  - Observation/conditioning mask: obs_mask (B, 192) with 1 on [0:168] and 0 on [168:192]
  - Active grid mask: active_mask (B, 192) all-True (regular hourly grid)
  - Supplied deterministic calendar design: design_D (B, 192, 4)
      [sin(2*pi*hour/24), cos(2*pi*hour/24), sin(2*pi*dow/7), cos(2*pi*dow/7)]
    anchored at 2014-01-01T00:00:00 (Wednesday, dow=2). Never synthesized by the generator.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

PIPELINE_ID = "P04_electricity_forecast"
HISTORY_LEN = 168
PRED_LEN = 24
WINDOW_LEN = HISTORY_LEN + PRED_LEN  # 192
TRAIN_END = 5713
REQUIRED_SCALER_SLICE = f"[0, {TRAIN_END})"
DEFAULT_ORIGIN_DOW = 2  # 2014-01-01 is Wednesday (Mon=0 .. Sun=6)
DEFAULT_TEST_STARTS = [5665, 5689, 5713, 5737, 5761, 5785, 5809]


@dataclass(frozen=True)
class DISBElectricityBatch:
    x_cont: np.ndarray          # (B, 192, K) standardized via strictly train-only [0, 5713) stats
    x_cat: np.ndarray           # (B, 192, 0) int64
    obs_mask: np.ndarray        # (B, 192) uint8: 1 on [0:168], 0 on [168:192]
    active_mask: np.ndarray     # (B, 192) bool: all True on regular hourly grid
    design_D: np.ndarray        # (B, 192, 4) float32 cyclic [sin/cos hour, sin/cos dow]
    window_starts: np.ndarray   # (B,) int64 hour offset from 2014-01-01T00:00:00
    scaler_mode: str            # "standard" or "mean_abs"
    scaler_fit_slice: str       # strictly "[0, 5713)"


def load_scaler_stats(path: Path) -> dict[str, Any]:
    stats = json.loads(path.read_text(encoding="utf-8"))
    validate_train_only_scaler(stats)
    return stats


def validate_train_only_scaler(scaler_stats: dict[str, Any], n_customers: int | None = None) -> None:
    """Enforce zero val/test scaler leakage by rejecting any scaler not fit strictly on [0, 5713)."""
    fit_slice = scaler_stats.get("scaler_fit_slice")
    fit_start = scaler_stats.get("scaler_fit_start")
    fit_end = scaler_stats.get("scaler_fit_end")
    if fit_slice != REQUIRED_SCALER_SLICE or fit_start != 0 or fit_end != TRAIN_END:
        raise ValueError(
            f"Scaler leakage guard tripped: expected strictly train-only slice {REQUIRED_SCALER_SLICE} "
            f"(start=0, end={TRAIN_END}), got slice={fit_slice!r}, start={fit_start!r}, end={fit_end!r}"
        )
    for key in ("mean", "std", "mean_abs"):
        if key not in scaler_stats:
            raise KeyError(f"scaler_stats missing required key {key!r}")
    mean = np.asarray(scaler_stats["mean"], dtype=np.float64)
    std = np.asarray(scaler_stats["std"], dtype=np.float64)
    mean_abs = np.asarray(scaler_stats["mean_abs"], dtype=np.float64)
    if mean.ndim != 1 or std.shape != mean.shape or mean_abs.shape != mean.shape:
        raise ValueError("scaler_stats mean/std/mean_abs must be 1D arrays of identical length K")
    if n_customers is not None and len(mean) != n_customers:
        raise ValueError(f"scaler_stats K={len(mean)} does not match windows K={n_customers}")
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and np.isfinite(mean_abs).all()):
        raise ValueError("scaler_stats contains NaN/Inf")
    if np.any(std <= 0.0) or np.any(mean_abs <= 0.0):
        raise ValueError("scaler_stats std and mean_abs must be strictly positive")


def build_cyclic_calendar_design(
    window_start_hours: np.ndarray,
    window_len: int = WINDOW_LEN,
    origin_dow: int = DEFAULT_ORIGIN_DOW,
) -> np.ndarray:
    """Build deterministic cyclic calendar design_D of shape (B, W, 4).

    Channels:
      0: sin(2*pi * hour_of_day / 24)
      1: cos(2*pi * hour_of_day / 24)
      2: sin(2*pi * day_of_week / 7)
      3: cos(2*pi * day_of_week / 7)
    """
    starts = np.asarray(window_start_hours, dtype=np.int64)
    if starts.ndim != 1:
        raise ValueError(f"window_start_hours must be 1D (B,), got {starts.shape}")
    t = starts[:, None] + np.arange(window_len, dtype=np.int64)[None, :]  # (B, W)
    hour = np.mod(t, 24).astype(np.float64)
    dow = np.mod(origin_dow + np.floor_divide(t, 24), 7).astype(np.float64)

    ang_h = 2.0 * np.pi * hour / 24.0
    ang_d = 2.0 * np.pi * dow / 7.0
    design = np.stack([np.sin(ang_h), np.cos(ang_h), np.sin(ang_d), np.cos(ang_d)], axis=-1)
    return design.astype(np.float32)


def pack_forecast_windows(
    windows_phys: np.ndarray,
    scaler_stats: dict[str, Any],
    window_start_hours: np.ndarray | list[int] | None = None,
    scaler_mode: Literal["standard", "mean_abs"] = "standard",
    zero_target_horizon: bool = False,
    dtype: Any = np.float64,
) -> DISBElectricityBatch:
    """Pack physical electricity windows (B, 192, K) into DISB WindowAxial contract tensors.

    Args:
      windows_phys: Raw physical load windows of shape (B, 192, K) or (192, K).
      scaler_stats: Train-only [0, 5713) scaler dict loaded from `scaler_stats.json`.
      window_start_hours: Optional 1D hour offsets from 2014-01-01T00:00:00 for cyclic calendar D.
      scaler_mode: `"standard"` -> `(x - mean) / std` (default) or `"mean_abs"` -> `x / mean_abs`.
      zero_target_horizon: If True (inference conditioning mode), zero `x_cont[:, 168:192, :]`.
      dtype: Floating dtype for `x_cont` (default `np.float64` for <1e-11 exact round-trip across
             multi-thousand-kW loads; pass `np.float32` for GPU training tensors).
    """
    arr = np.asarray(windows_phys, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1] != WINDOW_LEN:
        raise ValueError(f"Expected windows_phys (B, {WINDOW_LEN}, K), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("windows_phys contains NaN/Inf")

    batch_size, _, n_customers = arr.shape
    validate_train_only_scaler(scaler_stats, n_customers=n_customers)

    if scaler_mode == "standard":
        mean = np.asarray(scaler_stats["mean"], dtype=np.float64)[None, None, :]
        std = np.asarray(scaler_stats["std"], dtype=np.float64)[None, None, :]
        x_scaled = (arr - mean) / std
    elif scaler_mode == "mean_abs":
        mean_abs = np.asarray(scaler_stats["mean_abs"], dtype=np.float64)[None, None, :]
        x_scaled = arr / mean_abs
    else:
        raise ValueError(f"Unsupported scaler_mode={scaler_mode!r}; expected 'standard' or 'mean_abs'")

    obs_mask = np.zeros((batch_size, WINDOW_LEN), dtype=np.uint8)
    obs_mask[:, :HISTORY_LEN] = 1  # Strictly 1 on [0:168], 0 on [168:192]

    if zero_target_horizon:
        x_scaled = x_scaled.copy()
        x_scaled[:, HISTORY_LEN:, :] = 0.0

    if window_start_hours is None:
        if batch_size == len(DEFAULT_TEST_STARTS) and "test_start_indices" in scaler_stats:
            starts = np.asarray(scaler_stats["test_start_indices"], dtype=np.int64)
        else:
            starts = np.arange(batch_size, dtype=np.int64) * PRED_LEN
    else:
        starts = np.asarray(window_start_hours, dtype=np.int64)
        if starts.shape != (batch_size,):
            raise ValueError(f"window_start_hours must have shape ({batch_size},), got {starts.shape}")

    origin_dow = int(scaler_stats.get("calendar_origin_dow", DEFAULT_ORIGIN_DOW))
    design_D = build_cyclic_calendar_design(starts, window_len=WINDOW_LEN, origin_dow=origin_dow)

    return DISBElectricityBatch(
        x_cont=x_scaled.astype(dtype, copy=False),
        x_cat=np.zeros((batch_size, WINDOW_LEN, 0), dtype=np.int64),
        obs_mask=obs_mask,
        active_mask=np.ones((batch_size, WINDOW_LEN), dtype=bool),
        design_D=design_D,
        window_starts=starts,
        scaler_mode=scaler_mode,
        scaler_fit_slice=str(scaler_stats["scaler_fit_slice"]),
    )


def decode_forecast_horizon(
    x_cont: np.ndarray,
    scaler_stats: dict[str, Any],
    scaler_mode: Literal["standard", "mean_abs"] = "standard",
    clamp_nonnegative: bool = False,
) -> np.ndarray:
    """Decode DISB WindowAxial outputs back to raw physical 24h forecast horizon.

    Accepts:
      - 3D `(B, 192, K)` or `(B, 24, K)` -> returns `(B, 24, K)`
      - 4D `(B, S, 192, K)` or `(B, S, 24, K)` -> returns `(B, S, 24, K)` (directly ready for evaluate.py)

    By default `clamp_nonnegative=False` so `evaluate.py` can audit raw physical integrity
    (`negative_load_count`) without silently hiding negative-load tails.
    """
    arr = np.asarray(x_cont, dtype=np.float64)
    if arr.ndim not in (3, 4):
        raise ValueError(f"Expected 3D (B, W|24, K) or 4D (B, S, W|24, K), got {arr.shape}")
    time_dim = arr.shape[-2]
    n_customers = arr.shape[-1]
    if time_dim == WINDOW_LEN:
        horizon_scaled = arr[..., HISTORY_LEN:, :]
    elif time_dim == PRED_LEN:
        horizon_scaled = arr
    else:
        raise ValueError(f"Expected time axis {WINDOW_LEN} or {PRED_LEN}, got {time_dim}")
    if not np.isfinite(horizon_scaled).all():
        raise ValueError("x_cont contains NaN/Inf")

    validate_train_only_scaler(scaler_stats, n_customers=n_customers)

    bcast = (1,) * (horizon_scaled.ndim - 1) + (n_customers,)
    if scaler_mode == "standard":
        mean = np.asarray(scaler_stats["mean"], dtype=np.float64).reshape(bcast)
        std = np.asarray(scaler_stats["std"], dtype=np.float64).reshape(bcast)
        phys = horizon_scaled * std + mean
    elif scaler_mode == "mean_abs":
        mean_abs = np.asarray(scaler_stats["mean_abs"], dtype=np.float64).reshape(bcast)
        phys = horizon_scaled * mean_abs
    else:
        raise ValueError(f"Unsupported scaler_mode={scaler_mode!r}; expected 'standard' or 'mean_abs'")

    if clamp_nonnegative:
        phys = np.clip(phys, 0.0, None)
    return phys


def self_test() -> dict[str, Any]:
    rng = np.random.default_rng(123)
    k = 370
    b = 7

    # Synthetic train-only [0, 5713) statistics with realistic heterogeneous scales (15..2500 kW)
    mean = np.exp(rng.normal(5.2, 0.85, size=k))
    std = mean * rng.uniform(0.15, 0.45, size=k)
    mean_abs = mean.copy()
    scaler_stats: dict[str, Any] = {
        "pipeline_id": PIPELINE_ID,
        "scaler_fit_slice": REQUIRED_SCALER_SLICE,
        "scaler_fit_start": 0,
        "scaler_fit_end": TRAIN_END,
        "n_customers": k,
        "calendar_origin_dow": DEFAULT_ORIGIN_DOW,
        "test_start_indices": DEFAULT_TEST_STARTS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "mean_abs": mean_abs.tolist(),
    }

    # 1. Verify strict rejection of leaked CSDI [0, 5833) scaler stats
    leaked_scaler = dict(scaler_stats, scaler_fit_slice="[0, 5833)", scaler_fit_end=5833)
    leaked_rejected = False
    try:
        validate_train_only_scaler(leaked_scaler, n_customers=k)
    except ValueError:
        leaked_rejected = True
    assert leaked_rejected, "Adapter failed to reject leaked [0, 5833) scaler!"

    # 2. Pack and round-trip decode (B=7, W=192, K=370) under both standard & mean_abs modes
    raw_windows = np.maximum(
        mean[None, None, :] + std[None, None, :] * rng.normal(size=(b, WINDOW_LEN, k)),
        0.0,
    )
    batch_std = pack_forecast_windows(
        raw_windows,
        scaler_stats=scaler_stats,
        window_start_hours=DEFAULT_TEST_STARTS,
        scaler_mode="standard",
    )
    assert batch_std.x_cont.shape == (b, WINDOW_LEN, k)
    assert batch_std.x_cat.shape == (b, WINDOW_LEN, 0)
    assert batch_std.obs_mask.shape == (b, WINDOW_LEN)
    assert batch_std.active_mask.shape == (b, WINDOW_LEN) and bool(batch_std.active_mask.all())
    assert batch_std.design_D.shape == (b, WINDOW_LEN, 4)

    # Strict mask separation check: obs_mask[:, :168] == 1 and obs_mask[:, 168:] == 0
    assert bool(np.all(batch_std.obs_mask[:, :HISTORY_LEN] == 1)), "History mask must be strictly 1"
    assert bool(np.all(batch_std.obs_mask[:, HISTORY_LEN:] == 0)), "Forecast mask must be strictly 0"
    assert bool(np.all(batch_std.obs_mask.sum(axis=1) == HISTORY_LEN)), "Exactly 168 observed steps required"

    # Calendar design unit-circle & 24h / 168h periodicity check
    h_norm = batch_std.design_D[..., 0] ** 2 + batch_std.design_D[..., 1] ** 2
    d_norm = batch_std.design_D[..., 2] ** 2 + batch_std.design_D[..., 3] ** 2
    assert float(np.max(np.abs(h_norm - 1.0))) < 1e-6, "Hour cyclic norm mismatch"
    assert float(np.max(np.abs(d_norm - 1.0))) < 1e-6, "DOW cyclic norm mismatch"
    assert np.allclose(batch_std.design_D[:, 0:24, :2], batch_std.design_D[:, 24:48, :2], atol=1e-6)
    assert np.allclose(batch_std.design_D[:, 0:24, :], batch_std.design_D[:, 168:192, :], atol=1e-6)

    # Round-trip decode accuracy (< 1e-5) for standard mode
    decoded_std = decode_forecast_horizon(batch_std.x_cont, scaler_stats, scaler_mode="standard")
    target_phys = raw_windows[:, HISTORY_LEN:, :]
    max_abs_err_std = float(np.max(np.abs(decoded_std - target_phys)))
    assert decoded_std.shape == (b, PRED_LEN, k)
    assert max_abs_err_std < 1e-5, f"Standard round-trip error {max_abs_err_std} >= 1e-5"

    # Round-trip decode accuracy (< 1e-5) for mean_abs mode
    batch_ma = pack_forecast_windows(
        raw_windows,
        scaler_stats=scaler_stats,
        window_start_hours=DEFAULT_TEST_STARTS,
        scaler_mode="mean_abs",
    )
    decoded_ma = decode_forecast_horizon(batch_ma.x_cont, scaler_stats, scaler_mode="mean_abs")
    max_abs_err_ma = float(np.max(np.abs(decoded_ma - target_phys)))
    assert max_abs_err_ma < 1e-5, f"mean_abs round-trip error {max_abs_err_ma} >= 1e-5"

    # Float32 packing standardized round-trip error check (< 1e-5) + inference zero_target_horizon check
    batch_f32 = pack_forecast_windows(
        raw_windows,
        scaler_stats=scaler_stats,
        window_start_hours=DEFAULT_TEST_STARTS,
        scaler_mode="standard",
        dtype=np.float32,
    )
    dec_f32 = decode_forecast_horizon(batch_f32.x_cont, scaler_stats, scaler_mode="standard")
    max_std_err_f32 = float(np.max(np.abs(dec_f32 - target_phys) / std[None, None, :]))
    assert max_std_err_f32 < 1e-5, f"float32 standardized round-trip error {max_std_err_f32} >= 1e-5"

    batch_inf = pack_forecast_windows(
        raw_windows,
        scaler_stats=scaler_stats,
        window_start_hours=DEFAULT_TEST_STARTS,
        zero_target_horizon=True,
    )
    assert float(np.max(np.abs(batch_inf.x_cont[:, HISTORY_LEN:, :]))) == 0.0

    # 4D multi-sample decode check (B=7, S=4, 192, K=370) -> (7, 4, 24, 370)
    samples_4d = np.repeat(batch_std.x_cont[:, None, :, :], 4, axis=1)
    dec_4d = decode_forecast_horizon(samples_4d, scaler_stats, scaler_mode="standard")
    assert dec_4d.shape == (b, 4, PRED_LEN, k)
    assert float(np.max(np.abs(dec_4d[:, 0] - target_phys))) < 1e-5

    return {
        "pipeline_id": PIPELINE_ID,
        "x_cont_shape": list(batch_std.x_cont.shape),
        "obs_mask_shape": list(batch_std.obs_mask.shape),
        "design_D_shape": list(batch_std.design_D.shape),
        "obs_mask_history_ones": int(batch_std.obs_mask[:, :HISTORY_LEN].sum()),
        "obs_mask_forecast_ones": int(batch_std.obs_mask[:, HISTORY_LEN:].sum()),
        "strict_mask_separation": True,
        "leaked_5833_scaler_rejected": leaked_rejected,
        "round_trip_max_abs_err_standard": max_abs_err_std,
        "round_trip_max_abs_err_mean_abs": max_abs_err_ma,
        "round_trip_max_std_err_float32": max_std_err_f32,
        "decoded_4d_shape": list(dec_4d.shape),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DISB WindowAxial adapter for P04_electricity_forecast.")
    parser.add_argument("--self-test", action="store_true", help="Run round-trip, mask, calendar, and leakage checks.")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
