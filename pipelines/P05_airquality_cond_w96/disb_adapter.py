#!/usr/bin/env python3
"""Exact DISB WindowAxial packer/decoder for P05_airquality_cond_w96 (Beijing Air Quality W=96).

Packing Contract:
  - Window length: W = 96 hours (4 days), stride = 24 hours within disjoint station-months
  - Target channels: q = 6 pollutants ["pm_25", "pm_10", "so_2", "no_2", "co", "o_3"]
  - Non-negative invertible codec:
      pack:   x_cont = (log1p(max(raw_x, 0)) - log1p_mean_train) / log1p_std_train
      decode: raw_x  = expm1(clip(x_cont * log1p_std_train + log1p_mean_train, 0, max_log1p)) >= 0.0
    Strictly guarantees decoded physical concentrations >= 0.0 (preventing Gaussian negative tails).
  - Explicit observation mask: obs_mask (B, 96, 6) preserved for observed-only bridge loss
  - Supplied conditional design D (B, 96, 50):
      [5 train-standardized meteo | 5 binary meteo obs flags | 6 cyclic calendar (month/day/hour) |
       12 station one-hot | 17 wind-direction one-hot | 5 year one-hot]
  - Blockwise recoupling: [[0, 1], [2, 3, 4], [5]] = {pm_25, pm_10} | {so_2, no_2, co} | {o_3}
  - Conditioning mode: direct paired conditional bridge p_theta(x_{1:96} | D_{1:96})
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

PIPELINE_ID = "P05_airquality_cond_w96"
WINDOW_LEN = 96
TARGET_CHANNELS: list[str] = ["pm_25", "pm_10", "so_2", "no_2", "co", "o_3"]
CONT_METEO_COLS: list[str] = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
YEAR_VOCAB: list[int] = [2013, 2014, 2015, 2016, 2017]
NUM_STATIONS = 12
NUM_WD = 17
NUM_YEARS = len(YEAR_VOCAB)
DESIGN_DIM_M = 5 + 5 + 6 + NUM_STATIONS + NUM_WD + NUM_YEARS  # 50
RECOUP_BLOCKS: list[list[int]] = [[0, 1], [2, 3, 4], [5]]
MAX_LOG1P_CLIP = 20.0  # expm1(20) ~ 4.85e8, safely prevents exp overflow on extreme tails


@dataclass(frozen=True)
class DISBAirQualityBatch:
    x_cont: np.ndarray                  # (B, 96, 6) standardized log1p targets
    obs_mask: np.ndarray                # (B, 96, 6) uint8 {0, 1} observed mask
    design_D: np.ndarray                # (B, 96, 50) conditional design tensor
    recoupling_blocks: list[list[int]]  # [[0, 1], [2, 3, 4], [5]]
    active_mask: np.ndarray             # (B, 96) bool all-ones on regular hourly grid
    conditioning_mode: str = "direct_paired_conditional_bridge"


def fit_train_scaler_stats(
    train_x: np.ndarray,
    train_mask: np.ndarray,
    train_meta: np.ndarray,
) -> dict[str, Any]:
    """Fit train-only observed log1p target stats & continuous meteo stats (zero val/test leakage)."""
    if train_x.ndim != 3 or train_x.shape[1:] != (WINDOW_LEN, len(TARGET_CHANNELS)):
        raise ValueError(f"Expected train_x (B, {WINDOW_LEN}, 6), got {train_x.shape}")
    if train_mask.shape != train_x.shape:
        raise ValueError(f"Expected train_mask {train_x.shape}, got {train_mask.shape}")

    targets: dict[str, dict[str, float]] = {}
    for c, name in enumerate(TARGET_CHANNELS):
        obs = train_mask[:, :, c] == 1
        vals = train_x[:, :, c][obs].astype(np.float64)
        if vals.size == 0:
            raise ValueError(f"No observed train entries for channel {name!r}")
        nonneg = np.maximum(vals, 0.0)
        lvals = np.log1p(nonneg)
        targets[name] = {
            "mean": float(np.mean(vals)),
            "std": float(max(np.std(vals), 1e-8)),
            "median": float(np.median(vals)),
            "log1p_mean": float(np.mean(lvals)),
            "log1p_std": float(max(np.std(lvals), 1e-8)),
        }

    meteo: dict[str, dict[str, float]] = {}
    has_meteo_mask = train_meta.shape[2] >= 16
    for c, name in enumerate(CONT_METEO_COLS):
        obs = (train_meta[:, :, 11 + c] > 0.5) if has_meteo_mask else np.ones(train_meta.shape[:2], dtype=bool)
        vals = train_meta[:, :, c][obs].astype(np.float64)
        if vals.size == 0:
            vals = train_meta[:, :, c].reshape(-1).astype(np.float64)
        meteo[name] = {
            "mean": float(np.mean(vals)),
            "std": float(max(np.std(vals), 1e-8)),
            "median": float(np.median(vals)),
        }

    return {
        "pipeline_id": PIPELINE_ID,
        "fit_scope": "train_observed_entries_only",
        "targets": targets,
        "meteo": meteo,
    }


def _extract_target_log_params(scaler_stats: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    means = np.array([scaler_stats["targets"][c]["log1p_mean"] for c in TARGET_CHANNELS], dtype=np.float64)
    stds = np.array([max(float(scaler_stats["targets"][c]["log1p_std"]), 1e-8) for c in TARGET_CHANNELS], dtype=np.float64)
    return means, stds


def _extract_meteo_params(scaler_stats: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    means = np.array([scaler_stats["meteo"][c]["mean"] for c in CONT_METEO_COLS], dtype=np.float64)
    stds = np.array([max(float(scaler_stats["meteo"][c]["std"]), 1e-8) for c in CONT_METEO_COLS], dtype=np.float64)
    return means, stds


def encode_design_D(
    meta: np.ndarray,
    scaler_stats: dict[str, Any],
    dtype: Any = np.float32,
) -> np.ndarray:
    """Build conditional design D of shape (B, 96, 50) from prepared metadata tensor (B, 96, 11|16)."""
    if meta.ndim != 3 or meta.shape[1] != WINDOW_LEN or meta.shape[2] < 11:
        raise ValueError(f"Expected meta (B, {WINDOW_LEN}, >=11), got {meta.shape}")
    b, w, d_in = meta.shape

    m_mean, m_std = _extract_meteo_params(scaler_stats)
    meteo_std = (meta[:, :, 0:5].astype(np.float64) - m_mean[None, None, :]) / m_std[None, None, :]

    if d_in >= 16:
        meteo_mask = (meta[:, :, 11:16] > 0.5).astype(np.float64)
    else:
        meteo_mask = np.ones((b, w, 5), dtype=np.float64)

    # Discrete attributes: cols 5=station_idx, 6=wd_idx, 7=year, 8=month, 9=day, 10=hour
    st_idx = np.clip(np.round(meta[:, :, 5]).astype(np.int64), 0, NUM_STATIONS - 1)
    wd_idx = np.clip(np.round(meta[:, :, 6]).astype(np.int64), 0, NUM_WD - 1)
    yr_raw = np.round(meta[:, :, 7]).astype(np.int64)
    yr_idx = np.clip(yr_raw - YEAR_VOCAB[0], 0, NUM_YEARS - 1)

    month = meta[:, :, 8].astype(np.float64)
    day = meta[:, :, 9].astype(np.float64)
    hour = meta[:, :, 10].astype(np.float64)

    cyc_month_sin = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)[..., None]
    cyc_month_cos = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)[..., None]
    cyc_day_sin = np.sin(2.0 * np.pi * (day - 1.0) / 31.0)[..., None]
    cyc_day_cos = np.cos(2.0 * np.pi * (day - 1.0) / 31.0)[..., None]
    cyc_hour_sin = np.sin(2.0 * np.pi * hour / 24.0)[..., None]
    cyc_hour_cos = np.cos(2.0 * np.pi * hour / 24.0)[..., None]

    st_oh = np.eye(NUM_STATIONS, dtype=np.float64)[st_idx]
    wd_oh = np.eye(NUM_WD, dtype=np.float64)[wd_idx]
    yr_oh = np.eye(NUM_YEARS, dtype=np.float64)[yr_idx]

    design = np.concatenate(
        [
            meteo_std,
            meteo_mask,
            cyc_month_sin,
            cyc_month_cos,
            cyc_day_sin,
            cyc_day_cos,
            cyc_hour_sin,
            cyc_hour_cos,
            st_oh,
            wd_oh,
            yr_oh,
        ],
        axis=2,
    )
    if design.shape != (b, w, DESIGN_DIM_M):
        raise RuntimeError(f"Internal design_D shape mismatch: {design.shape}")
    if not np.isfinite(design).all():
        raise ValueError("Encoded design_D contains non-finite entries")
    return design.astype(dtype, copy=False)


def pack_airquality(
    raw_x: np.ndarray,
    obs_mask: np.ndarray,
    meta: np.ndarray,
    scaler_stats: dict[str, Any],
    x_dtype: Any = np.float64,
    design_dtype: Any = np.float32,
) -> DISBAirQualityBatch:
    """Pack raw physical pollutant windows into DISB WindowAxial batch with log1p non-negative codec."""
    if raw_x.ndim != 3 or raw_x.shape[1:] != (WINDOW_LEN, len(TARGET_CHANNELS)):
        raise ValueError(f"Expected raw_x (B, {WINDOW_LEN}, 6), got {raw_x.shape}")
    if obs_mask.shape != raw_x.shape:
        raise ValueError(f"Expected obs_mask {raw_x.shape}, got {obs_mask.shape}")
    if meta.shape[:2] != raw_x.shape[:2]:
        raise ValueError(f"Expected meta leading dims {raw_x.shape[:2]}, got {meta.shape[:2]}")
    if not np.isfinite(raw_x).all():
        raise ValueError("raw_x contains non-finite entries; apply train-only imputation before packing.")

    log_mean, log_std = _extract_target_log_params(scaler_stats)
    nonneg_x = np.maximum(raw_x.astype(np.float64), 0.0)
    z_log = np.log1p(nonneg_x)
    x_cont = ((z_log - log_mean[None, None, :]) / log_std[None, None, :]).astype(x_dtype)

    design_D = encode_design_D(meta=meta, scaler_stats=scaler_stats, dtype=design_dtype)
    b = raw_x.shape[0]
    return DISBAirQualityBatch(
        x_cont=x_cont,
        obs_mask=(obs_mask > 0).astype(np.uint8),
        design_D=design_D,
        recoupling_blocks=[list(blk) for blk in RECOUP_BLOCKS],
        active_mask=np.ones((b, WINDOW_LEN), dtype=bool),
    )


def decode_airquality(
    x_cont: np.ndarray,
    scaler_stats: dict[str, Any],
    out_dtype: Any = np.float64,
) -> np.ndarray:
    """Invert standardized log1p space back to physical units with GUARANTEED decoded >= 0.0."""
    if x_cont.ndim not in (3, 4) or x_cont.shape[-2:] != (WINDOW_LEN, len(TARGET_CHANNELS)):
        raise ValueError(f"Expected x_cont (*, {WINDOW_LEN}, 6), got {x_cont.shape}")
    if not np.isfinite(x_cont).all():
        raise ValueError("x_cont contains NaN/Inf; cannot decode non-finite latent samples.")

    log_mean, log_std = _extract_target_log_params(scaler_stats)
    broadcast_shape = (1,) * (x_cont.ndim - 1) + (len(TARGET_CHANNELS),)
    z_log = x_cont.astype(np.float64) * log_std.reshape(broadcast_shape) + log_mean.reshape(broadcast_shape)

    # Strict non-negative domain guarantee: z_log >= 0 => expm1(z_log) >= 0.0 identically
    z_log_safe = np.clip(z_log, 0.0, MAX_LOG1P_CLIP)
    decoded = np.maximum(np.expm1(z_log_safe), 0.0)
    return decoded.astype(out_dtype, copy=False)


def self_test() -> dict[str, Any]:
    """Verify exact shapes, round-trip accuracy (< 1e-5), recoupling blocks, and decoded >= 0.0."""
    rng = np.random.default_rng(7)
    b = 16

    # Realistic non-negative pollutant concentrations including exact 0.0 boundary entries
    raw_x = np.stack(
        [
            rng.lognormal(3.8, 0.7, size=(b, WINDOW_LEN)),  # pm_25
            rng.lognormal(4.2, 0.7, size=(b, WINDOW_LEN)),  # pm_10
            rng.lognormal(2.5, 0.8, size=(b, WINDOW_LEN)),  # so_2
            rng.lognormal(3.6, 0.6, size=(b, WINDOW_LEN)),  # no_2
            rng.lognormal(6.8, 0.6, size=(b, WINDOW_LEN)),  # co
            rng.lognormal(3.5, 0.7, size=(b, WINDOW_LEN)),  # o_3
        ],
        axis=-1,
    ).astype(np.float64)
    raw_x[:, :, 1] = np.maximum(raw_x[:, :, 1], raw_x[:, :, 0] + 1.0)
    raw_x[0, 0, :] = 0.0  # exact zero boundary check

    obs_mask = (rng.random((b, WINDOW_LEN, 6)) > 0.05).astype(np.uint8)

    meta = np.zeros((b, WINDOW_LEN, 16), dtype=np.float32)
    meta[:, :, 0] = rng.normal(12.0, 10.0, size=(b, WINDOW_LEN))     # TEMP (can be negative!)
    meta[:, :, 1] = rng.normal(1014.0, 8.0, size=(b, WINDOW_LEN))    # PRES
    meta[:, :, 2] = meta[:, :, 0] - rng.uniform(1.0, 12.0, size=(b, WINDOW_LEN))  # DEWP
    meta[:, :, 3] = np.where(rng.random((b, WINDOW_LEN)) < 0.05, rng.exponential(2.0, (b, WINDOW_LEN)), 0.0)
    meta[:, :, 4] = rng.exponential(2.0, size=(b, WINDOW_LEN))       # WSPM
    meta[:, :, 5] = rng.integers(0, NUM_STATIONS, size=(b, 1))       # station_idx
    meta[:, :, 6] = rng.integers(0, NUM_WD, size=(b, WINDOW_LEN))    # wd_idx
    meta[:, :, 7] = rng.integers(2013, 2018, size=(b, 1))            # year
    meta[:, :, 8] = rng.integers(1, 13, size=(b, 1))                 # month
    meta[:, :, 9] = rng.integers(1, 29, size=(b, WINDOW_LEN))        # day
    meta[:, :, 10] = np.arange(WINDOW_LEN)[None, :] % 24             # hour
    meta[:, :, 11:16] = (rng.random((b, WINDOW_LEN, 5)) > 0.02).astype(np.float32)

    scaler_stats = fit_train_scaler_stats(raw_x, obs_mask, meta)
    batch = pack_airquality(raw_x, obs_mask, meta, scaler_stats)

    assert batch.x_cont.shape == (b, WINDOW_LEN, 6)
    assert batch.obs_mask.shape == (b, WINDOW_LEN, 6)
    assert batch.design_D.shape == (b, WINDOW_LEN, DESIGN_DIM_M)
    assert batch.recoupling_blocks == [[0, 1], [2, 3, 4], [5]]
    assert batch.active_mask.shape == (b, WINDOW_LEN) and bool(batch.active_mask.all())

    decoded = decode_airquality(batch.x_cont, scaler_stats)
    max_abs_err = float(np.max(np.abs(decoded - raw_x)))
    assert max_abs_err < 1e-5, f"Round-trip max abs error {max_abs_err} >= 1e-5"
    assert float(decoded.min()) >= 0.0, f"Decoded minimum {decoded.min()} < 0.0"

    # Stress-test extreme negative latent excursions (e.g. -15 sigma Gaussian tail)
    extreme_neg_latent = batch.x_cont - 15.0
    decoded_neg = decode_airquality(extreme_neg_latent, scaler_stats)
    assert float(decoded_neg.min()) >= 0.0, f"Extreme-negative decoded minimum {decoded_neg.min()} < 0.0"
    assert bool(np.isfinite(decoded_neg).all())

    # Verify 4D multi-draw bank (K, B, 96, 6) decoding
    bank_4d = np.stack([batch.x_cont, batch.x_cont + 0.1, extreme_neg_latent], axis=0)
    decoded_4d = decode_airquality(bank_4d, scaler_stats)
    assert decoded_4d.shape == (3, b, WINDOW_LEN, 6)
    assert float(decoded_4d.min()) >= 0.0

    return {
        "pipeline_id": PIPELINE_ID,
        "x_cont_shape": list(batch.x_cont.shape),
        "obs_mask_shape": list(batch.obs_mask.shape),
        "design_D_shape": list(batch.design_D.shape),
        "recoupling_blocks": batch.recoupling_blocks,
        "conditioning_mode": batch.conditioning_mode,
        "round_trip_max_abs_err": max_abs_err,
        "round_trip_under_1e5": max_abs_err < 1e-5,
        "decoded_min": float(decoded.min()),
        "extreme_neg_latent_decoded_min": float(decoded_neg.min()),
        "non_negative_guaranteed": float(decoded.min()) >= 0.0 and float(decoded_neg.min()) >= 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DISB WindowAxial adapter for P05_airquality_cond_w96.")
    parser.add_argument("--self-test", action="store_true", help="Run round-trip and non-negativity self-test.")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
