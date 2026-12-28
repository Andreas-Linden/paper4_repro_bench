#!/usr/bin/env python3
"""Exact DISB WindowAxial packing/decoding adapter for P07_marathonts_open12.

Packing Contract:
  - Window length: W = 168 (1 week of hourly steps)
  - Continuous channels: p = 1 (univariate physical value, unclipped affine scaled via train/core lo, hi)
  - Categorical channels: q = 0
  - Active mask: m = ones((B, 168), dtype=bool)
  - Supplied deterministic design: D = [sin(2*pi*how/168), cos(2*pi*how/168)] in R^{B x 168 x 2}
    (NEVER synthesized by the generator — prevents the 3-20% VAE calendar-synthesis distortion).
  - Supports:
      1. `PoolGenerator`: pack/decode N=300 windows of length 168 for MarathonTS's 8 open assemblers.
      2. `LongGenerator`: overlap c=84 autoregressive SMC infilling (Algorithm 11) assembling L=5,040
         with exact seam locations `[168, 252, ..., 5040]` and unclipped physical decoding.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

import numpy as np

W_WEEK = 168
OVERLAP_C = 84
TARGET_L_MIN = 5040


@dataclass(frozen=True)
class DISBMarathonBatch:
    x_cont: np.ndarray          # (B, 168, 1) scaled to [-1, 1] without hard clipping on decode
    x_cat: np.ndarray           # (B, 168, 0)
    active_mask: np.ndarray     # (B, 168) bool
    design_D: np.ndarray        # (B, 168, 2) deterministic [sin, cos] hour-of-week
    scaler_lo: float
    scaler_hi: float


def deterministic_calendar(hours: np.ndarray) -> np.ndarray:
    angle = 2.0 * np.pi * (hours % W_WEEK) / float(W_WEEK)
    return np.stack([np.sin(angle), np.cos(angle)], axis=-1).astype(np.float32)


def pack_windows(
    values: np.ndarray,
    hours: np.ndarray,
    scaler_lo: float,
    scaler_hi: float,
    stride: int = 1,
) -> DISBMarathonBatch:
    """Slice a 1D hourly split into overlapping W=168 DISB WindowAxial training windows."""
    if len(values) < W_WEEK:
        raise ValueError(f"Series length {len(values)} < W={W_WEEK}")
    span = float(scaler_hi - scaler_lo)
    if span <= 0.0:
        raise ValueError("scaler_hi must be strictly greater than scaler_lo")

    starts = list(range(0, len(values) - W_WEEK + 1, stride))
    v_win = np.stack([values[s : s + W_WEEK] for s in starts], axis=0).astype(np.float32)
    h_win = np.stack([hours[s : s + W_WEEK] for s in starts], axis=0).astype(np.int64)

    # Map [lo, hi] -> [-1, 1] linearly (no clipping on decode!)
    x_scaled = (2.0 * (v_win - scaler_lo) / span - 1.0)[..., None]
    design_D = deterministic_calendar(h_win)
    return DISBMarathonBatch(
        x_cont=x_scaled.astype(np.float32),
        x_cat=np.zeros((len(starts), W_WEEK, 0), dtype=np.int64),
        active_mask=np.ones((len(starts), W_WEEK), dtype=bool),
        design_D=design_D,
        scaler_lo=float(scaler_lo),
        scaler_hi=float(scaler_hi),
    )


def decode_unclipped(x_cont: np.ndarray, scaler_lo: float, scaler_hi: float) -> np.ndarray:
    """Invert affine scaling without artificial [0, 1] clipping (fixes Diffusion-TS builtin.py:387)."""
    span = float(scaler_hi - scaler_lo)
    return (((x_cont.astype(np.float64) + 1.0) * 0.5) * span + scaler_lo).astype(np.float32)


def stitch_overlap_windows(
    windows_phys: np.ndarray,
    target_len: int = TARGET_L_MIN,
    overlap: int = OVERLAP_C,
) -> tuple[np.ndarray, list[int]]:
    """Assemble conditionally infilled overlap windows (M, 168) -> (target_len,) + exact seam indices."""
    if windows_phys.ndim == 3 and windows_phys.shape[2] == 1:
        windows_phys = windows_phys[:, :, 0]
    if windows_phys.ndim != 2 or windows_phys.shape[1] != W_WEEK:
        raise ValueError(f"Expected (M, {W_WEEK}), got {windows_phys.shape}")
    step = W_WEEK - overlap
    chunks = [windows_phys[0]]
    seams: list[int] = []
    total = W_WEEK
    for idx in range(1, len(windows_phys)):
        if total >= target_len:
            break
        seams.append(total)
        chunks.append(windows_phys[idx, overlap:])
        total += step
    series = np.concatenate(chunks, axis=0)[:target_len]
    if len(series) < target_len:
        raise ValueError(f"Not enough windows ({len(windows_phys)}) to reach target_len={target_len}")
    return series.astype(np.float32), [s for s in seams if s < target_len]


def self_test() -> dict[str, object]:
    rng = np.random.default_rng(7)
    raw = (50.0 + 10.0 * rng.normal(size=1000)).astype(np.float32)
    hours = np.arange(1000, dtype=np.int64)
    lo, hi = float(raw.min()), float(raw.max())
    batch = pack_windows(raw, hours, lo, hi, stride=24)
    rec = decode_unclipped(batch.x_cont[:, :, 0], lo, hi)
    assert np.allclose(rec[0], raw[:W_WEEK], atol=1e-4)

    # Verify unclipped extreme preservation (> hi and < lo)
    extreme = np.array([-1.5, 1.5], dtype=np.float32)
    dec_ext = decode_unclipped(extreme, lo, hi)
    assert dec_ext[0] < lo and dec_ext[1] > hi, "Extreme values must not be clipped!"

    # Verify overlap c=84 stitching to L=5,040 requires exactly 59 windows (168 + 58*84 = 5040)
    n_win_needed = 1 + int(np.ceil((TARGET_L_MIN - W_WEEK) / (W_WEEK - OVERLAP_C)))
    dummy_wins = np.zeros((n_win_needed, W_WEEK, 1), dtype=np.float32)
    long_series, seams = stitch_overlap_windows(dummy_wins, TARGET_L_MIN, OVERLAP_C)
    assert long_series.shape == (TARGET_L_MIN,)
    assert seams[0] == 168 and seams[1] == 252 and len(seams) == 58

    return {
        "packed_shape": list(batch.x_cont.shape),
        "design_D_shape": list(batch.design_D.shape),
        "x_cat_shape": list(batch.x_cat.shape),
        "round_trip_max_err": float(np.max(np.abs(rec[0] - raw[:W_WEEK]))),
        "unclipped_extremes_preserved": True,
        "long_series_len": int(len(long_series)),
        "windows_for_5040_c84": n_win_needed,
        "n_seams": len(seams),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DISB WindowAxial adapter for P07_marathonts_open12.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
