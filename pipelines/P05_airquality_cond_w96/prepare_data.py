#!/usr/bin/env python3
"""From-scratch STATION_MONTH_HOLDOUT data preparer for P05_airquality_cond_w96.

Implements the canonical leak-free Beijing Multi-Site Air Quality (UCI DOI 10.24432/C5RK5G)
conditional W=96, stride=24 benchmark pipeline:
  1. Loads either raw UCI PRSA CSVs (`--raw-dir`) or a deterministic 12-station x 48-month
     offline synthetic fixture (`--smoke-synthetic`) with realistic Beijing air-quality physics,
     missingness, diurnal O3 peaks, winter coal-heating smog, and meteorological coupling.
  2. Partitions all 576 `(station, year_month)` blocks deterministically into 460 train /
     58 val / 58 test (or proportional 80/10/10 when a partial set of blocks is supplied),
     strictly verifying zero `(station, year_month)` overlap across splits.
  3. Preserves explicit binary `obs_mask` (1 = observed, 0 = originally missing) BEFORE
     train-only per-channel median imputation so evaluation scores strictly on observed entries.
  4. Fits all pollutant and continuous-meteo scalers STRICTLY on observed training rows only
     (`scaler_stats.json`, zero validation/test leakage).
  5. Extracts W=96, stride=24 hourly windows strictly within each `(station, year_month)` block
     and writes hashed `.npy` arrays + `manifest.json`.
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

PIPELINE_ID = "P05_airquality_cond_w96"
WINDOW_LEN = 96
STRIDE = 24

STATIONS: list[str] = [
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong",
]

WD_VOCAB: list[str] = [
    "E", "ENE", "ESE", "N", "NE", "NNE", "NNW", "NW",
    "S", "SE", "SSE", "SSW", "SW", "W", "WNW", "WSW",
    "unknown",
]

YEAR_VOCAB: list[int] = [2013, 2014, 2015, 2016, 2017]

TARGET_CHANNELS: list[str] = ["pm_25", "pm_10", "so_2", "no_2", "co", "o_3"]
RAW_TO_CANON_TARGET: dict[str, str] = {
    "PM2.5": "pm_25",
    "PM10": "pm_10",
    "SO2": "so_2",
    "NO2": "no_2",
    "CO": "co",
    "O3": "o_3",
}

CONT_METEO_COLS: list[str] = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
DISCRETE_META_COLS: list[str] = ["station", "wd", "year", "month", "day", "hour"]

META_COLUMNS: list[str] = [
    "TEMP", "PRES", "DEWP", "RAIN", "WSPM",
    "station_idx", "wd_idx", "year", "month", "day", "hour",
    "TEMP_obs", "PRES_obs", "DEWP_obs", "RAIN_obs", "WSPM_obs",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_48_year_months() -> list[tuple[int, int]]:
    """Exact 48 calendar months of UCI Beijing PRSA: 2013-03 through 2017-02."""
    ym: list[tuple[int, int]] = []
    y, m = 2013, 3
    for _ in range(48):
        ym.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return ym


def generate_smoke_dataframe(seed: int = 42, hours_per_block: int = 120) -> pd.DataFrame:
    """Generate a deterministic 12-station x 48-month (576 blocks) Beijing air-quality fixture.

    Each block has `hours_per_block` contiguous hourly steps (default 120h = 5 days ->
    2 windows per block at W=96, stride=24 -> 920 train / 116 val / 116 test windows),
    exercising the EXACT 460/58/58 STATION_MONTH_HOLDOUT topology while running in <1s.
    """
    if hours_per_block < WINDOW_LEN:
        raise ValueError(f"hours_per_block ({hours_per_block}) must be >= {WINDOW_LEN}")

    rng = np.random.default_rng(seed)
    year_months = build_48_year_months()

    # Distinct station baseline profiles (urban traffic, industrial, northern suburban/rural)
    st_pm25_scale = np.array([1.15, 0.82, 0.68, 1.25, 1.18, 1.12, 0.74, 1.22, 0.88, 1.10, 1.20, 1.16])
    st_coarse_ratio = np.array([0.36, 0.42, 0.30, 0.34, 0.38, 0.45, 0.32, 0.35, 0.40, 0.37, 0.33, 0.39])
    st_so2_scale = np.array([1.10, 0.75, 0.60, 1.25, 1.15, 1.35, 0.65, 1.20, 0.85, 1.05, 1.00, 1.18])
    st_no2_scale = np.array([1.22, 0.78, 0.55, 1.30, 1.25, 1.10, 0.62, 1.28, 0.84, 1.15, 1.32, 1.18])
    st_co_scale = np.array([1.12, 0.80, 0.65, 1.24, 1.16, 1.18, 0.70, 1.22, 0.88, 1.10, 1.20, 1.15])
    st_o3_scale = np.array([0.92, 1.12, 1.25, 0.88, 0.90, 0.96, 1.20, 0.90, 1.08, 0.95, 0.86, 0.94])
    st_temp_offset = np.array([0.5, -1.2, -1.8, 0.8, 0.6, 0.2, -1.5, 0.7, -0.4, 0.5, 0.4, 0.6])

    n_blocks = len(STATIONS) * len(year_months)
    n_rows = n_blocks * hours_per_block

    hours_grid = np.arange(hours_per_block, dtype=np.int64)
    day_grid = (hours_grid // 24) + 1
    hour_grid = hours_grid % 24
    diurnal_temp = -4.5 * np.cos(2.0 * np.pi * (hour_grid - 3.0) / 24.0)
    diurnal_o3 = np.maximum(0.0, np.sin(2.0 * np.pi * (hour_grid - 8.0) / 24.0))
    diurnal_rush = 0.5 * (
        np.exp(-0.5 * ((hour_grid - 8.0) / 2.2) ** 2)
        + np.exp(-0.5 * ((hour_grid - 20.0) / 2.5) ** 2)
    )

    chunks: list[pd.DataFrame] = []
    # Shared regional synoptic anomaly per calendar month (mimics Beijing regional weather)
    month_synoptic = rng.normal(0.0, 1.0, size=(len(year_months), hours_per_block))
    for m_idx in range(len(year_months)):
        # Smooth synoptic AR(1)
        x = month_synoptic[m_idx]
        for t in range(1, hours_per_block):
            x[t] = 0.92 * x[t - 1] + np.sqrt(1.0 - 0.92 ** 2) * x[t]
        month_synoptic[m_idx] = x

    for s_idx, station in enumerate(STATIONS):
        for m_idx, (year, month) in enumerate(year_months):
            # Seasonal phase: coldest in Jan (month=1), warmest in Jul (month=7)
            season_rad = 2.0 * np.pi * (month - 1) / 12.0
            is_winter = 1.0 if month in (11, 12, 1, 2) else 0.0
            syn = month_synoptic[m_idx]

            # Local smooth AR(1) innovation
            eps = rng.normal(0.0, 1.0, size=hours_per_block)
            ar_local = np.zeros(hours_per_block, dtype=np.float64)
            ar_local[0] = eps[0]
            for t in range(1, hours_per_block):
                ar_local[t] = 0.88 * ar_local[t - 1] + np.sqrt(1.0 - 0.88 ** 2) * eps[t]

            # Meteorological covariates
            temp_mean = 12.5 - 15.0 * np.cos(season_rad) + st_temp_offset[s_idx]
            temp = temp_mean + diurnal_temp + 2.2 * syn + 0.8 * ar_local + rng.normal(0.0, 0.5, hours_per_block)
            pres = 1014.0 + 11.0 * np.cos(season_rad) - 2.5 * syn + rng.normal(0.0, 1.2, hours_per_block)
            dewp = temp - np.maximum(1.0, 7.5 + 3.0 * np.cos(season_rad) + rng.normal(0.0, 1.5, hours_per_block))

            rain_prob = 0.015 if is_winter > 0.5 else 0.075
            rain_events = rng.random(hours_per_block) < rain_prob
            rain = np.where(rain_events, rng.exponential(scale=2.2, size=hours_per_block), 0.0)

            wspm = np.clip(
                1.8 + 0.5 * is_winter + 0.45 * np.maximum(0.0, -syn) + rng.exponential(0.7, hours_per_block),
                0.0,
                14.0,
            )

            # Wind direction correlated with synoptic state and season
            wd_base = (int(6 + 4 * is_winter) + np.round(2.5 * syn).astype(np.int64)) % 16
            wd_noise = rng.integers(-1, 2, size=hours_per_block)
            wd_ids = (wd_base + wd_noise) % 16
            wd_arr = np.array([WD_VOCAB[int(k)] for k in wd_ids], dtype=object)

            # Physical stagnation factor (high under low wind, positive synoptic, no rain)
            washout = np.exp(-0.22 * rain)
            dispersion = np.exp(-0.18 * (wspm - 1.5))
            stagnation = np.exp(0.42 * syn + 0.28 * ar_local) * washout * dispersion

            # Pollutants: strictly non-negative, pm_25 <= pm_10 always
            winter_boost = 1.0 + 0.85 * is_winter
            year_trend = 1.0 - 0.03 * (year - 2013)

            pm25_base = 52.0 * st_pm25_scale[s_idx] * winter_boost * year_trend * (1.0 + 0.18 * diurnal_rush)
            pm25 = np.maximum(2.0, pm25_base * stagnation + rng.normal(0.0, 4.0, hours_per_block))
            # Coarse particulate matter PM10 - PM2.5 >= 0 (dust increases in spring/windy dry periods)
            spring_dust = 1.35 if month in (3, 4, 5) else 1.0
            coarse_pm = np.maximum(
                1.0,
                pm25 * st_coarse_ratio[s_idx] * spring_dust * np.exp(rng.normal(0.0, 0.20, hours_per_block)),
            )
            pm10 = pm25 + coarse_pm

            so2_winter = 1.0 + 1.80 * is_winter
            so2 = np.maximum(
                1.0,
                11.0 * st_so2_scale[s_idx] * so2_winter * year_trend * (0.65 + 0.35 * stagnation)
                * np.exp(rng.normal(0.0, 0.16, hours_per_block)),
            )
            no2 = np.maximum(
                2.0,
                38.0 * st_no2_scale[s_idx] * (1.0 + 0.45 * is_winter) * (0.75 + 0.55 * diurnal_rush)
                * (0.55 + 0.45 * stagnation) * np.exp(rng.normal(0.0, 0.14, hours_per_block)),
            )
            co = np.maximum(
                100.0,
                920.0 * st_co_scale[s_idx] * (1.0 + 0.75 * is_winter) * (0.75 + 0.35 * diurnal_rush)
                * (0.50 + 0.50 * stagnation) * np.exp(rng.normal(0.0, 0.15, hours_per_block)),
            )
            # Photochemical ozone peaks in warm summer afternoons, titrated by high NO2 at night
            o3_season = np.maximum(0.25, 1.0 - 0.65 * np.cos(season_rad))
            o3_temp = np.exp(0.025 * np.clip(temp - 10.0, -20.0, 30.0))
            o3 = np.maximum(
                2.0,
                42.0 * st_o3_scale[s_idx] * o3_season * o3_temp * (0.35 + 1.55 * diurnal_o3)
                * np.exp(-0.004 * (no2 - 35.0) + rng.normal(0.0, 0.12, hours_per_block)),
            )

            block_df = pd.DataFrame(
                {
                    "station": station,
                    "year": np.full(hours_per_block, year, dtype=np.int64),
                    "month": np.full(hours_per_block, month, dtype=np.int64),
                    "day": day_grid,
                    "hour": hour_grid,
                    "pm_25": pm25,
                    "pm_10": pm10,
                    "so_2": so2,
                    "no_2": no2,
                    "co": co,
                    "o_3": o3,
                    "TEMP": temp,
                    "PRES": pres,
                    "DEWP": dewp,
                    "RAIN": np.round(rain, 1),
                    "WSPM": np.round(wspm, 1),
                    "wd": wd_arr,
                }
            )
            chunks.append(block_df)

    df = pd.concat(chunks, axis=0, ignore_index=True)
    assert len(df) == n_rows

    # Inject realistic natural missingness BEFORE any split/imputation/scaling
    for col in TARGET_CHANNELS:
        miss = rng.random(n_rows) < 0.035
        # Short contiguous sensor dropouts (~1% additional)
        starts = np.where(rng.random(n_rows) < 0.002)[0]
        for st in starts:
            miss[st : min(n_rows, st + 5)] = True
        df.loc[miss, col] = np.nan

    for col in CONT_METEO_COLS:
        miss = rng.random(n_rows) < 0.015
        df.loc[miss, col] = np.nan

    wd_miss = rng.random(n_rows) < 0.015
    df.loc[wd_miss, "wd"] = np.nan

    return df


def load_raw_uci_dir(raw_dir: Path) -> pd.DataFrame:
    """Load raw UCI Beijing Multi-Site Air-Quality CSV files (`PRSA_Data_*.csv`)."""
    csv_files = sorted(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under raw directory: {raw_dir}")

    frames: list[pd.DataFrame] = []
    for fpath in csv_files:
        sub = pd.read_csv(fpath, na_values=["NA", "NaN", "", "null", "None"])
        rename_map = {k: v for k, v in RAW_TO_CANON_TARGET.items() if k in sub.columns}
        if rename_map:
            sub = sub.rename(columns=rename_map)

        required = set(TARGET_CHANNELS + CONT_METEO_COLS + ["year", "month", "day", "hour"])
        missing_cols = required - set(sub.columns)
        if missing_cols:
            # Skip non-PRSA auxiliary CSVs if any exist in the directory
            continue

        if "station" not in sub.columns:
            # Infer from PRSA_Data_<Station>_*.csv filename
            stem_parts = fpath.stem.split("_")
            inferred = stem_parts[2] if len(stem_parts) >= 3 else fpath.stem
            sub["station"] = inferred
        if "wd" not in sub.columns:
            sub["wd"] = "unknown"

        keep_cols = ["station", "year", "month", "day", "hour", "wd"] + TARGET_CHANNELS + CONT_METEO_COLS
        frames.append(sub[keep_cols])

    if not frames:
        raise ValueError(f"Found {len(csv_files)} CSV(s) under {raw_dir}, but none matched UCI PRSA schema.")

    df = pd.concat(frames, axis=0, ignore_index=True)
    for col in TARGET_CHANNELS + CONT_METEO_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["year", "month", "day", "hour"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(np.int64)

    # Strictly chronological sort per station & deduplicate exact timestamps
    df = (
        df.sort_values(["station", "year", "month", "day", "hour"], kind="mergesort")
        .drop_duplicates(subset=["station", "year", "day", "month", "hour"], keep="first")
        .reset_index(drop=True)
    )
    return df


def split_station_month_blocks(
    blocks: list[str], seed: int = 42
) -> tuple[set[str], set[str], set[str]]:
    """Deterministic 460/58/58 split on 576 blocks (or proportional 80/10/10 otherwise)."""
    sorted_blocks = sorted(set(blocks))
    n = len(sorted_blocks)
    if n < 3:
        raise ValueError(f"Need at least 3 station-month blocks to form train/val/test, got {n}")

    rng = np.random.default_rng(seed)
    perm = [sorted_blocks[i] for i in rng.permutation(n)]

    if n == 576:
        n_train, n_val, n_test = 460, 58, 58
    else:
        n_val = max(1, int(round(n * 0.10)))
        n_test = max(1, int(round(n * 0.10)))
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError(f"Insufficient blocks ({n}) for 80/10/10 split")

    train_set = set(perm[:n_train])
    val_set = set(perm[n_train : n_train + n_val])
    test_set = set(perm[n_train + n_val : n_train + n_val + n_test])

    # Strict disjointness verification (zero overlap across splits)
    if not (train_set.isdisjoint(val_set) and train_set.isdisjoint(test_set) and val_set.isdisjoint(test_set)):
        raise RuntimeError("STATION_MONTH_HOLDOUT disjointness assertion failed!")
    if len(train_set) + len(val_set) + len(test_set) != n:
        raise RuntimeError("STATION_MONTH_HOLDOUT partition coverage assertion failed!")

    return train_set, val_set, test_set


def fit_train_only_scalers(
    train_df: pd.DataFrame,
    train_target_mask: np.ndarray,
    train_meteo_mask: np.ndarray,
    n_train_blocks: int,
) -> dict[str, Any]:
    """Fit pollutant and meteo statistics STRICTLY on observed training entries only."""
    target_stats: dict[str, dict[str, float]] = {}
    for j, col in enumerate(TARGET_CHANNELS):
        raw_col = train_df[col].to_numpy(dtype=np.float64)
        obs = train_target_mask[:, j] == 1
        vals = raw_col[obs]
        if vals.size == 0:
            raise ValueError(f"Zero observed training entries for target channel {col!r}")
        nonneg_vals = np.maximum(vals, 0.0)
        log_vals = np.log1p(nonneg_vals)
        q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        q01, q99 = np.percentile(vals, [1.0, 99.0])
        target_stats[col] = {
            "n_observed": int(vals.size),
            "n_total": int(raw_col.size),
            "missing_rate": float(1.0 - np.mean(obs)),
            "mean": float(np.mean(vals)),
            "std": float(max(np.std(vals), 1e-8)),
            "median": float(q50),
            "iqr": float(max(q75 - q25, 1e-8)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "q01": float(q01),
            "q99": float(q99),
            "log1p_mean": float(np.mean(log_vals)),
            "log1p_std": float(max(np.std(log_vals), 1e-8)),
        }

    meteo_stats: dict[str, dict[str, float]] = {}
    for j, col in enumerate(CONT_METEO_COLS):
        raw_col = train_df[col].to_numpy(dtype=np.float64)
        obs = train_meteo_mask[:, j] == 1
        vals = raw_col[obs]
        if vals.size == 0:
            raise ValueError(f"Zero observed training entries for meteo column {col!r}")
        meteo_stats[col] = {
            "n_observed": int(vals.size),
            "n_total": int(raw_col.size),
            "missing_rate": float(1.0 - np.mean(obs)),
            "mean": float(np.mean(vals)),
            "std": float(max(np.std(vals), 1e-8)),
            "median": float(np.median(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    return {
        "pipeline_id": PIPELINE_ID,
        "fit_scope": "train_observed_entries_only",
        "train_blocks_count": int(n_train_blocks),
        "imputation_statistic": "train_observed_median",
        "target_channels": TARGET_CHANNELS,
        "continuous_meteo": CONT_METEO_COLS,
        "targets": target_stats,
        "meteo": meteo_stats,
    }


def build_split_windows(
    df: pd.DataFrame,
    target_obs_mask: np.ndarray,
    meteo_obs_mask: np.ndarray,
    block_keys: set[str],
    station_to_idx: dict[str, int],
    wd_to_idx: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice W=96, stride=24 windows strictly within each `(station, year_month)` block."""
    xs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    metas: list[np.ndarray] = []
    station_ids: list[int] = []
    month_ids: list[int] = []

    sub_idx = np.where(df["_block_key"].isin(block_keys).to_numpy())[0]
    sub_df = df.iloc[sub_idx].copy()
    sub_df["_orig_pos"] = sub_idx

    for bkey in sorted(block_keys):
        grp = sub_df[sub_df["_block_key"] == bkey]
        if len(grp) < WINDOW_LEN:
            continue
        grp = grp.sort_values(["year", "month", "day", "hour"], kind="mergesort")
        pos = grp["_orig_pos"].to_numpy(dtype=np.int64)

        x_blk = grp[TARGET_CHANNELS].to_numpy(dtype=np.float32)
        m_blk = target_obs_mask[pos].astype(np.uint8)
        meteo_blk = grp[CONT_METEO_COLS].to_numpy(dtype=np.float32)
        meteo_m_blk = meteo_obs_mask[pos].astype(np.float32)

        st_code = station_to_idx[str(grp["station"].iloc[0])]
        st_col = np.full((len(grp), 1), float(st_code), dtype=np.float32)
        wd_col = np.array([float(wd_to_idx.get(str(w), wd_to_idx["unknown"])) for w in grp["wd"]], dtype=np.float32)[:, None]
        yr_col = grp["year"].to_numpy(dtype=np.float32)[:, None]
        mo_col = grp["month"].to_numpy(dtype=np.float32)[:, None]
        dy_col = grp["day"].to_numpy(dtype=np.float32)[:, None]
        hr_col = grp["hour"].to_numpy(dtype=np.float32)[:, None]

        # 16-col metadata tensor matching META_COLUMNS
        meta_blk = np.concatenate(
            [meteo_blk, st_col, wd_col, yr_col, mo_col, dy_col, hr_col, meteo_m_blk],
            axis=1,
        ).astype(np.float32)

        mo_val = int(grp["month"].iloc[0])
        for start in range(0, len(grp) - WINDOW_LEN + 1, STRIDE):
            end = start + WINDOW_LEN
            xs.append(x_blk[start:end])
            masks.append(m_blk[start:end])
            metas.append(meta_blk[start:end])
            station_ids.append(st_code)
            month_ids.append(mo_val)

    if not xs:
        raise RuntimeError("No W=96 windows extracted for split; verify input block lengths >= 96.")

    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.stack(masks, axis=0).astype(np.uint8),
        np.stack(metas, axis=0).astype(np.float32),
        np.asarray(station_ids, dtype=np.int64),
        np.asarray(month_ids, dtype=np.int64),
    )


def prepare_pipeline(
    df: pd.DataFrame,
    out_dir: Path,
    seed: int,
    mode: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["station"] = df["station"].astype(str)
    df["wd"] = df["wd"].fillna("unknown").astype(str)
    df.loc[~df["wd"].isin(WD_VOCAB), "wd"] = "unknown"

    df["_block_key"] = (
        df["station"] + "__" + df["year"].map(lambda v: f"{int(v):04d}") + "-" + df["month"].map(lambda v: f"{int(v):02d}")
    )

    # Record binary observation masks strictly BEFORE any imputation
    target_obs_mask = df[TARGET_CHANNELS].notna().to_numpy(dtype=np.uint8)
    meteo_obs_mask = df[CONT_METEO_COLS].notna().to_numpy(dtype=np.uint8)

    # Deterministic disjoint STATION_MONTH_HOLDOUT split
    all_blocks = sorted(df["_block_key"].unique().tolist())
    train_blocks, val_blocks, test_blocks = split_station_month_blocks(all_blocks, seed=seed)

    # Fit scalers & imputation medians STRICTLY on observed training rows only
    train_row_selector = df["_block_key"].isin(train_blocks).to_numpy()
    scaler_stats = fit_train_only_scalers(
        train_df=df.loc[train_row_selector],
        train_target_mask=target_obs_mask[train_row_selector],
        train_meteo_mask=meteo_obs_mask[train_row_selector],
        n_train_blocks=len(train_blocks),
    )

    # Apply train-only observed median fill AFTER obs_mask has been saved
    for col in TARGET_CHANNELS:
        fill_val = scaler_stats["targets"][col]["median"]
        df[col] = df[col].fillna(fill_val)
    for col in CONT_METEO_COLS:
        fill_val = scaler_stats["meteo"][col]["median"]
        df[col] = df[col].fillna(fill_val)

    # Station vocab: preserve canonical 12-station ordering, appending any unexpected station sorted
    present_stations = sorted(df["station"].unique().tolist())
    station_vocab = [s for s in STATIONS if s in present_stations] + [s for s in present_stations if s not in STATIONS]
    if set(present_stations) == set(STATIONS):
        station_vocab = list(STATIONS)
    station_to_idx = {s: i for i, s in enumerate(station_vocab)}
    wd_to_idx = {w: i for i, w in enumerate(WD_VOCAB)}

    # Build windows strictly inside each station-month block (zero cross-block overlap)
    splits_blocks = {
        "train": train_blocks,
        "val": val_blocks,
        "test": test_blocks,
    }
    exported_files: dict[str, dict[str, Any]] = {}
    window_counts: dict[str, int] = {}
    observed_rates: dict[str, dict[str, float]] = {}

    for split_name, bset in splits_blocks.items():
        x_arr, m_arr, meta_arr, st_ids, mo_ids = build_split_windows(
            df=df,
            target_obs_mask=target_obs_mask,
            meteo_obs_mask=meteo_obs_mask,
            block_keys=bset,
            station_to_idx=station_to_idx,
            wd_to_idx=wd_to_idx,
        )
        if not np.isfinite(x_arr).all() or not np.isfinite(meta_arr).all():
            raise RuntimeError(f"Non-finite value encountered after train-only imputation in split {split_name!r}")

        window_counts[split_name] = int(x_arr.shape[0])
        observed_rates[split_name] = {
            "target_obs_rate": float(np.mean(m_arr)),
            "meteo_obs_rate": float(np.mean(meta_arr[:, :, 11:16])),
        }

        arrays_to_save = {
            f"{split_name}_x.npy": x_arr,
            f"{split_name}_mask.npy": m_arr,
            f"{split_name}_meta.npy": meta_arr,
            f"{split_name}_station_ids.npy": st_ids,
            f"{split_name}_month_ids.npy": mo_ids,
        }
        for fname, arr in arrays_to_save.items():
            fpath = out_dir / fname
            np.save(fpath, arr)
            exported_files[fname] = {
                "sha256": sha256_file(fpath),
                "bytes": int(fpath.stat().st_size),
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }

    scaler_path = out_dir / "scaler_stats.json"
    scaler_path.write_text(json.dumps(scaler_stats, indent=2) + "\n", encoding="utf-8")
    exported_files["scaler_stats.json"] = {
        "sha256": sha256_file(scaler_path),
        "bytes": int(scaler_path.stat().st_size),
    }

    # Final explicit disjoint verification before writing manifest
    disjoint_ok = (
        train_blocks.isdisjoint(val_blocks)
        and train_blocks.isdisjoint(test_blocks)
        and val_blocks.isdisjoint(test_blocks)
    )
    assert disjoint_ok, "Disjoint station-month verification failed!"

    manifest: dict[str, Any] = {
        "pipeline_id": PIPELINE_ID,
        "dataset": "beijing_air_quality",
        "uci_doi": "10.24432/C5RK5G",
        "mode": mode,
        "seed": int(seed),
        "split_topology": "STATION_MONTH_HOLDOUT",
        "window_length_W": WINDOW_LEN,
        "stride": STRIDE,
        "disjoint_station_month_verified": bool(disjoint_ok),
        "scaler_fit_scope": "train_observed_entries_only",
        "block_counts": {
            "total": len(all_blocks),
            "train": len(train_blocks),
            "val": len(val_blocks),
            "test": len(test_blocks),
        },
        "window_counts": window_counts,
        "observed_rates": observed_rates,
        "schema": {
            "target_channels": TARGET_CHANNELS,
            "continuous_meteo": CONT_METEO_COLS,
            "discrete_metadata": DISCRETE_META_COLS,
            "meta_columns": META_COLUMNS,
            "station_vocab": station_vocab,
            "wd_vocab": WD_VOCAB,
            "year_vocab": YEAR_VOCAB,
        },
        "split_blocks": {
            "train": sorted(train_blocks),
            "val": sorted(val_blocks),
            "test": sorted(test_blocks),
        },
        "files": exported_files,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare leak-free STATION_MONTH_HOLDOUT splits for P05_airquality_cond_w96."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for prepared arrays and manifest.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Directory containing raw UCI PRSA_Data_*.csv files.")
    parser.add_argument(
        "--smoke-synthetic",
        action="store_true",
        help="Generate deterministic 12-station x 48-month (460/58/58) offline fixture.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    args = parser.parse_args()

    if args.smoke_synthetic and args.raw_dir is not None:
        raise ValueError("Specify either --smoke-synthetic or --raw-dir, not both.")

    if args.smoke_synthetic:
        df = generate_smoke_dataframe(seed=args.seed)
        mode = "smoke_synthetic"
    elif args.raw_dir is not None:
        df = load_raw_uci_dir(args.raw_dir)
        mode = "raw_uci_csv"
    else:
        raise ValueError("Provide either --raw-dir DIR (UCI PRSA CSVs) or --smoke-synthetic.")

    manifest = prepare_pipeline(df=df, out_dir=args.out_dir, seed=args.seed, mode=mode)
    # Print compact summary (omit full 576-block lists from stdout while preserving them in manifest.json)
    summary = {k: v for k, v in manifest.items() if k != "split_blocks"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
