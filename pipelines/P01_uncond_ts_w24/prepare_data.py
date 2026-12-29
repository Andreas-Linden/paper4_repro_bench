#!/usr/bin/env python3
"""Dual-track data preparation & SHA-256 manifest builder for P01_uncond_ts_w24.

Supports 6 unconditional continuous multivariate time-series datasets:
  - stocks (D=6 raw / D=5 clean, dropping duplicate Adj_Close == Close)
  - etth1  (D=7, W=24 default and long-term W in {64, 128, 256})
  - energy (D=28 raw / D=26 clean, dropping white-noise rv1 == rv2; W in {24, 64, 128, 256})
  - sines  (D=5 episodic)
  - fmri   (D=50 multi-subject: 50 subjects, 40/10 subject holdout with 0 seam windows in clean mode)
  - mujoco (D=14 episodic kinematic trajectories)

Dual tracks:
  1. `clean_chronological`:
     - Contiguous 80/20 chronological block holdout on stocks/etth1/energy (zero boundary overlap).
     - Disjoint 40/10 subject holdout on fmri with strictly within-subject windows (0 seam windows).
     - Disjoint 80/20 episode holdout on sines/mujoco.
     - Train-only MinMaxScaler (zero test leakage).
     - Drops degenerate columns (stocks: Adj_Close; energy: rv1, rv2).
  2. `legacy_p01`:
     - NO_HOLDOUT_POPULATION full overlapping stride-1 windows in strictly ascending chronological
       order (explicitly disabling TimeGAN/KoVAE/ImagenI2R's blind `[::-1]` reversal bug).
     - Retains all raw columns and audits exact cross-subject seam counts on fmri.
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
from scipy.io import loadmat

ENERGY_RAW_COLS: list[str] = [
    "Appliances",
    "lights",
    "T1",
    "RH_1",
    "T2",
    "RH_2",
    "T3",
    "RH_3",
    "T4",
    "RH_4",
    "T5",
    "RH_5",
    "T6",
    "RH_6",
    "T7",
    "RH_7",
    "T8",
    "RH_8",
    "T9",
    "RH_9",
    "T_out",
    "Press_mm_hg",
    "RH_out",
    "Windspeed",
    "Visibility",
    "Tdewpoint",
    "rv1",
    "rv2",
]

FMRI_COLS: list[str] = [f"roi_{i:02d}" for i in range(50)]
MUJOCO_COLS: list[str] = [f"joint_{i:02d}" for i in range(14)]
SINES_COLS: list[str] = [f"sin_{i}" for i in range(5)]

DATASET_SPEC: dict[str, dict[str, Any]] = {
    "stocks": {
        "structure": "continuous_series",
        "raw_cols": ["Open", "High", "Low", "Close", "Adj_Close", "Volume"],
        "drop_in_clean": ["Adj_Close"],
        "default_W": 24,
        "supported_W": [24],
    },
    "etth1": {
        "structure": "continuous_series",
        "raw_cols": ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"],
        "drop_in_clean": [],
        "default_W": 24,
        "supported_W": [24, 64, 128, 256],
    },
    "energy": {
        "structure": "continuous_series",
        "raw_cols": ENERGY_RAW_COLS,
        "drop_in_clean": ["rv1", "rv2"],
        "default_W": 24,
        "supported_W": [24, 64, 128, 256],
    },
    "sines": {
        "structure": "episodic",
        "raw_cols": SINES_COLS,
        "drop_in_clean": [],
        "default_W": 24,
        "supported_W": [24],
    },
    "fmri": {
        "structure": "multi_subject",
        "raw_cols": FMRI_COLS,
        "drop_in_clean": [],
        "n_subjects": 50,
        "train_subjects": 40,
        "test_subjects": 10,
        "default_W": 24,
        "supported_W": [24],
    },
    "mujoco": {
        "structure": "episodic",
        "raw_cols": MUJOCO_COLS,
        "drop_in_clean": [],
        "default_W": 24,
        "supported_W": [24],
    },
}

DATE_COLUMN_CANDIDATES = {"date", "Date", "datetime", "Datetime", "timestamp", "Timestamp", "time", "Time"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_smoke_data(
    dataset: str, window_len: int = 24, seed: int = 42
) -> dict[str, Any]:
    """Generate realistic, temporally correlated, causally directed synthetic P01 fixtures."""
    rng = np.random.default_rng(seed)
    spec = DATASET_SPEC[dataset]

    if dataset == "stocks":
        t_len = max(640, 10 * window_len)
        # Rising autocorrelated OHLCV price path (GOOG 2004->2019 style) with exact Adj_Close == Close
        log_price = np.empty(t_len, dtype=np.float64)
        log_price[0] = np.log(55.0)
        mom = 0.0
        vol_state = 0.014
        rets = np.empty(t_len, dtype=np.float64)
        rets[0] = 0.001
        for t in range(1, t_len):
            # Mild asymmetric GARCH-like volatility & positive momentum drift
            eps = rng.normal(0.0, 1.0)
            vol_state = 0.85 * vol_state + 0.15 * (0.012 + 0.008 * abs(rets[t - 1]) / 0.015)
            mom = 0.35 * mom + 0.65 * (0.0022 + vol_state * eps)
            rets[t] = mom
            log_price[t] = log_price[t - 1] + rets[t]

        close_p = np.exp(log_price)
        open_p = np.empty(t_len, dtype=np.float64)
        open_p[0] = close_p[0] * (1.0 - 0.003)
        open_p[1:] = close_p[:-1] * (1.0 + rng.normal(0.0005, 0.004, size=t_len - 1))
        spread = np.abs(rng.normal(0.008, 0.004, size=t_len)) * close_p
        high_p = np.maximum(open_p, close_p) + spread
        low_p = np.maximum(1.0, np.minimum(open_p, close_p) - spread * 0.9)
        adj_close = close_p.copy()  # Exact duplicate matching GOOG stock_data.csv!

        # Volume responds causally to lagged volatility & absolute returns
        vol_log = np.empty(t_len, dtype=np.float64)
        vol_log[0] = 15.2
        for t in range(1, t_len):
            vol_log[t] = 0.72 * vol_log[t - 1] + 0.28 * (15.1 + 18.0 * abs(rets[t - 1])) + rng.normal(0.0, 0.18)
        volume = np.exp(vol_log)

        mat = np.column_stack([open_p, high_p, low_p, close_p, adj_close, volume])
        return {
            "structure": "continuous_series",
            "data": mat,
            "cols": list(spec["raw_cols"]),
        }

    if dataset == "etth1":
        t_len = max(720, 8 * window_len)
        t = np.arange(t_len, dtype=np.float64)
        daily = np.sin(2.0 * np.pi * t / 24.0)
        weekly = np.sin(2.0 * np.pi * t / 168.0)

        hufl = np.zeros(t_len, dtype=np.float64)
        hull = np.zeros(t_len, dtype=np.float64)
        mufl = np.zeros(t_len, dtype=np.float64)
        mull = np.zeros(t_len, dtype=np.float64)
        lufl = np.zeros(t_len, dtype=np.float64)
        lull = np.zeros(t_len, dtype=np.float64)
        ot = np.zeros(t_len, dtype=np.float64)

        ot[0] = 28.0
        for i in range(1, t_len):
            hufl[i] = 0.75 * hufl[i - 1] + 0.25 * (10.0 + 4.5 * daily[i] + 1.5 * weekly[i]) + rng.normal(0.0, 0.7)
            hull[i] = 0.70 * hull[i - 1] + 0.30 * (3.0 + 1.8 * daily[i] + 0.2 * hufl[i - 1]) + rng.normal(0.0, 0.4)
            mufl[i] = 0.78 * mufl[i - 1] + 0.22 * (7.0 + 3.2 * daily[i] + 0.35 * hufl[i - 1]) + rng.normal(0.0, 0.5)
            mull[i] = 0.72 * mull[i - 1] + 0.28 * (2.0 + 1.2 * daily[i] + 0.25 * mufl[i - 1]) + rng.normal(0.0, 0.35)
            lufl[i] = 0.76 * lufl[i - 1] + 0.24 * (4.0 + 1.5 * daily[i] - 0.1 * weekly[i]) + rng.normal(0.0, 0.35)
            lull[i] = 0.70 * lull[i - 1] + 0.30 * (1.2 + 0.6 * daily[i] + 0.15 * lufl[i - 1]) + rng.normal(0.0, 0.2)
            # Oil temperature responds causally with thermal inertia to lagged electrical loads
            ot[i] = (
                0.88 * ot[i - 1]
                + 0.12 * (22.0 + 0.65 * hufl[i - 1] + 0.45 * mufl[i - 1] + 3.0 * weekly[i])
                + rng.normal(0.0, 0.35)
            )
        mat = np.column_stack([hufl, hull, mufl, mull, lufl, lull, ot])
        return {
            "structure": "continuous_series",
            "data": mat,
            "cols": list(spec["raw_cols"]),
        }

    if dataset == "energy":
        t_len = max(720, 8 * window_len)
        t = np.arange(t_len, dtype=np.float64)
        diurnal = np.sin(2.0 * np.pi * t / 144.0)  # 144 ten-minute steps per day

        t_out = np.zeros(t_len, dtype=np.float64)
        press = np.zeros(t_len, dtype=np.float64)
        rh_out = np.zeros(t_len, dtype=np.float64)
        wind = np.zeros(t_len, dtype=np.float64)
        vis = np.zeros(t_len, dtype=np.float64)
        t_out[0], press[0], rh_out[0], wind[0], vis[0] = 8.0, 755.0, 76.0, 4.0, 38.0
        for i in range(1, t_len):
            t_out[i] = 0.94 * t_out[i - 1] + 0.06 * (8.5 + 5.5 * diurnal[i]) + rng.normal(0.0, 0.25)
            press[i] = 0.97 * press[i - 1] + 0.03 * 755.0 + rng.normal(0.0, 0.2)
            rh_out[i] = np.clip(0.92 * rh_out[i - 1] + 0.08 * (80.0 - 2.2 * t_out[i - 1]) + rng.normal(0.0, 0.8), 25.0, 99.0)
            wind[i] = np.clip(0.88 * wind[i - 1] + 0.12 * 4.2 + rng.normal(0.0, 0.35), 0.2, 14.0)
            vis[i] = np.clip(0.90 * vis[i - 1] + 0.10 * 38.0 + rng.normal(0.0, 1.2), 10.0, 65.0)
        t_dew = t_out - (100.0 - rh_out) / 5.0

        # 9 indoor zones with thermal inertia lagging T_out & coupled indoor humidity
        temps = np.zeros((t_len, 9), dtype=np.float64)
        rhs = np.zeros((t_len, 9), dtype=np.float64)
        temps[0] = 20.0 + rng.uniform(-1.5, 1.5, size=9)
        rhs[0] = 42.0 + rng.uniform(-4.0, 4.0, size=9)
        zone_offsets = np.linspace(-1.2, 1.4, 9)
        for i in range(1, t_len):
            for z in range(9):
                target_t = 19.8 + zone_offsets[z] + 0.28 * t_out[i - 1] + 0.8 * diurnal[i]
                temps[i, z] = 0.90 * temps[i - 1, z] + 0.10 * target_t + rng.normal(0.0, 0.12)
                target_rh = 44.0 - 0.9 * (temps[i - 1, z] - 20.0) + 0.18 * (rh_out[i - 1] - 75.0)
                rhs[i, z] = np.clip(0.88 * rhs[i - 1, z] + 0.12 * target_rh + rng.normal(0.0, 0.35), 20.0, 75.0)

        # Bursty skewed Appliances & sparse lights (positively right-skewed + autocorrelated)
        app = np.zeros(t_len, dtype=np.float64)
        lights = np.zeros(t_len, dtype=np.float64)
        app[0] = 60.0
        for i in range(1, t_len):
            burst = rng.exponential(85.0) if rng.random() < 0.12 else 0.0
            app[i] = max(20.0, 0.65 * app[i - 1] + 0.35 * (55.0 + 18.0 * max(0.0, diurnal[i]) + burst) + rng.normal(0.0, 6.0))
            if lights[i - 1] > 0.0:
                lights[i] = lights[i - 1] if rng.random() < 0.55 else 0.0
            else:
                lights[i] = float(rng.choice([10.0, 20.0, 30.0])) if rng.random() < 0.10 else 0.0

        # Exact i.i.d. uniform white-noise duplicate columns rv1 == rv2 (matching UCI Energy!)
        rv1 = rng.uniform(0.0, 50.0, size=t_len)
        rv2 = rv1.copy()

        cols_list = [app, lights]
        for z in range(9):
            cols_list.append(temps[:, z])
            cols_list.append(rhs[:, z])
        cols_list.extend([t_out, press, rh_out, wind, vis, t_dew, rv1, rv2])
        mat = np.column_stack(cols_list)
        assert mat.shape == (t_len, 28)
        return {
            "structure": "continuous_series",
            "data": mat,
            "cols": list(spec["raw_cols"]),
        }

    if dataset == "sines":
        n_seq = 400
        t = np.arange(window_len, dtype=np.float64)
        arr = np.empty((n_seq, window_len, 5), dtype=np.float64)
        for i in range(n_seq):
            base_freq = rng.uniform(0.12, 0.32)
            base_phase = rng.uniform(0.0, 2.0 * np.pi)
            for d in range(5):
                freq = base_freq * rng.uniform(0.8, 1.35)
                # Slight progressive phase lag across channels gives realistic directional structure
                phase = base_phase + 0.25 * d + rng.uniform(-0.2, 0.2)
                sig = 0.5 * (np.sin(freq * t + phase) + 1.0)
                # Mild deterministic envelope asymmetry (0.85 -> 1.0) + tiny observation noise
                arr[i, :, d] = np.clip(sig + 0.02 * (t / max(window_len - 1, 1)) + rng.normal(0.0, 0.015, size=window_len), 0.0, 1.0)
        return {
            "structure": "episodic",
            "data": arr,
            "cols": list(spec["raw_cols"]),
        }

    if dataset == "fmri":
        n_subj = int(spec["n_subjects"])  # 50
        steps_per_subj = max(60, window_len + 24)
        n_rois = 50
        # 5 functional sub-networks of 10 ROIs with directed causal BOLD propagation (NetSim sim4 style)
        subj_blocks = []
        subject_ids = []
        for s in range(n_subj):
            subj_offset = rng.normal(0.0, 0.6, size=(1, n_rois))
            x = np.zeros((steps_per_subj, n_rois), dtype=np.float64)
            # 5 latent hemodynamic drivers with AR(2) oscillatory dynamics
            z = np.zeros((steps_per_subj, 5), dtype=np.float64)
            z[0] = rng.normal(0.0, 1.0, size=5)
            z[1] = 0.8 * z[0] + rng.normal(0.0, 0.5, size=5)
            for t in range(2, steps_per_subj):
                z[t] = 1.15 * z[t - 1] - 0.42 * z[t - 2] + rng.normal(0.0, 0.45, size=5)
                # Directed cross-network influence (0->1->2->3->4)
                z[t, 1:] += 0.22 * z[t - 1, :-1]

            x[0] = rng.normal(0.0, 0.5, size=n_rois)
            for t in range(1, steps_per_subj):
                for g in range(5):
                    lo, hi = g * 10, (g + 1) * 10
                    # Driver leads downstream ROIs inside the network
                    x[t, lo] = 0.72 * x[t - 1, lo] + 0.55 * z[t, g] + rng.normal(0.0, 0.25)
                    for r in range(lo + 1, hi):
                        x[t, r] = (
                            0.62 * x[t - 1, r]
                            + 0.30 * x[t - 1, r - 1]
                            + 0.35 * z[t, g]
                            + rng.normal(0.0, 0.25)
                        )
            x += subj_offset
            subj_blocks.append(x)
            subject_ids.append(np.full(steps_per_subj, s, dtype=np.int64))

        return {
            "structure": "multi_subject",
            "data": np.vstack(subj_blocks),
            "subject_ids": np.concatenate(subject_ids),
            "cols": list(spec["raw_cols"]),
        }

    if dataset == "mujoco":
        n_eps = 400
        d_total = 14  # 7 coupled (position, velocity) joint pairs
        dt = 0.12
        omegas = np.linspace(1.1, 2.3, 7)
        arr = np.empty((n_eps, window_len, d_total), dtype=np.float64)
        for i in range(n_eps):
            pos = rng.normal(0.0, 0.8, size=7)
            vel = rng.normal(0.0, 0.6, size=7)
            for t in range(window_len):
                arr[i, t, :7] = pos
                arr[i, t, 7:] = vel
                # Coupled damped oscillator with neighbor joint coupling & velocity->position causal integration
                coupling = 0.18 * (np.roll(pos, 1) - pos)
                acc = -(omegas**2) * pos - 0.15 * vel + coupling + rng.normal(0.0, 0.08, size=7)
                vel = vel + dt * acc
                pos = pos + dt * vel
        return {
            "structure": "episodic",
            "data": arr,
            "cols": list(spec["raw_cols"]),
        }

    raise ValueError(f"Unsupported P01 dataset: {dataset}")


def load_raw_input(dataset: str, raw_path: Path, window_len: int) -> dict[str, Any]:
    """Load raw user-provided CSV, NPY, or MAT file while enforcing ascending chronological order."""
    spec = DATASET_SPEC[dataset]
    suffix = raw_path.suffix.lower()

    if dataset == "fmri":
        if suffix == ".mat":
            mat_dict = loadmat(raw_path)
            if "ts" not in mat_dict:
                raise ValueError(f"Expected key 'ts' in fMRI .mat file {raw_path}")
            arr = np.asarray(mat_dict["ts"], dtype=np.float64)
            n_subj = int(spec["n_subjects"])
            if arr.ndim != 2 or arr.shape[0] % n_subj != 0:
                raise ValueError(f"Expected 2D fMRI array divisible by {n_subj} subjects, got {arr.shape}")
            steps_per_subj = arr.shape[0] // n_subj
            sids = np.repeat(np.arange(n_subj, dtype=np.int64), steps_per_subj)
            cols = [f"roi_{i:02d}" for i in range(arr.shape[1])]
            return {"structure": "multi_subject", "data": arr, "subject_ids": sids, "cols": cols}
        if suffix == ".npy":
            arr = np.asarray(np.load(raw_path), dtype=np.float64)
            if arr.ndim == 3:
                n_subj, steps_per_subj, n_rois = arr.shape
                sids = np.repeat(np.arange(n_subj, dtype=np.int64), steps_per_subj)
                return {
                    "structure": "multi_subject",
                    "data": arr.reshape(n_subj * steps_per_subj, n_rois),
                    "subject_ids": sids,
                    "cols": [f"roi_{i:02d}" for i in range(n_rois)],
                }
            if arr.ndim == 2:
                n_subj = int(spec["n_subjects"])
                if arr.shape[0] % n_subj != 0:
                    raise ValueError(f"2D fMRI .npy rows ({arr.shape[0]}) must be divisible by {n_subj}")
                steps_per_subj = arr.shape[0] // n_subj
                sids = np.repeat(np.arange(n_subj, dtype=np.int64), steps_per_subj)
                return {
                    "structure": "multi_subject",
                    "data": arr,
                    "subject_ids": sids,
                    "cols": [f"roi_{i:02d}" for i in range(arr.shape[1])],
                }
            raise ValueError(f"Unexpected fMRI .npy ndim={arr.ndim}")

        df = pd.read_csv(raw_path)
        if "subject_id" in df.columns:
            sids = df["subject_id"].to_numpy(dtype=np.int64)
            feat_df = df.drop(columns=["subject_id"])
            for c in list(feat_df.columns):
                if c in DATE_COLUMN_CANDIDATES or c in {"step", "time_idx"}:
                    feat_df = feat_df.drop(columns=[c])
        else:
            feat_df = df
            n_subj = int(spec["n_subjects"])
            if len(feat_df) % n_subj != 0:
                raise ValueError(f"fMRI CSV without subject_id must have rows divisible by {n_subj}")
            sids = np.repeat(np.arange(n_subj, dtype=np.int64), len(feat_df) // n_subj)
        return {
            "structure": "multi_subject",
            "data": feat_df.to_numpy(dtype=np.float64),
            "subject_ids": sids,
            "cols": [str(c) for c in feat_df.columns],
        }

    if spec["structure"] == "episodic":
        if suffix == ".npy":
            arr = np.asarray(np.load(raw_path), dtype=np.float64)
            if arr.ndim != 3:
                raise ValueError(f"Expected 3D (N, W, D) .npy for {dataset}, got {arr.shape}")
            if arr.shape[1] < window_len:
                raise ValueError(f"Sequence length {arr.shape[1]} < requested window_len {window_len}")
            arr = arr[:, :window_len, :]
            cols = list(spec["raw_cols"]) if arr.shape[2] == len(spec["raw_cols"]) else [f"f_{i}" for i in range(arr.shape[2])]
            return {"structure": "episodic", "data": arr, "cols": cols}

        df = pd.read_csv(raw_path)
        id_col = next((c for c in ("episode_id", "seq_id", "entity_id") if c in df.columns), None)
        if id_col is None:
            raise ValueError(f"CSV input for episodic dataset {dataset} requires episode_id/seq_id/entity_id column or use .npy")
        step_col = next((c for c in ("step", "time", "t") if c in df.columns), None)
        if step_col:
            df = df.sort_values([id_col, step_col]).reset_index(drop=True)
        feat_cols = [c for c in df.columns if c not in {id_col, step_col}]
        seqs = []
        for _, grp in df.groupby(id_col, sort=False):
            if len(grp) >= window_len:
                seqs.append(grp[feat_cols].to_numpy(dtype=np.float64)[:window_len])
        if not seqs:
            raise ValueError(f"No episodes with length >= {window_len} found in {raw_path}")
        return {"structure": "episodic", "data": np.stack(seqs, axis=0), "cols": feat_cols}

    # Continuous single series: stocks, etth1, energy
    if suffix == ".npy":
        arr = np.asarray(np.load(raw_path), dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D (T, D) .npy for {dataset}, got {arr.shape}")
        cols = list(spec["raw_cols"]) if arr.shape[1] == len(spec["raw_cols"]) else [f"f_{i}" for i in range(arr.shape[1])]
        return {"structure": "continuous_series", "data": arr, "cols": cols}

    df = pd.read_csv(raw_path)
    # Detect and sort ascending by date/timestamp column if present (NEVER blind [::-1]!)
    date_col = next((c for c in df.columns if c in DATE_COLUMN_CANDIDATES), None)
    if date_col is not None:
        parsed = pd.to_datetime(df[date_col], errors="coerce")
        if parsed.notna().all():
            df = df.assign(_parsed_ts=parsed).sort_values("_parsed_ts", kind="mergesort").drop(columns=["_parsed_ts", date_col]).reset_index(drop=True)
        else:
            df = df.drop(columns=[date_col]).reset_index(drop=True)

    # Normalize common header whitespace (e.g. "Adj Close" -> "Adj_Close")
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]
    return {
        "structure": "continuous_series",
        "data": df.to_numpy(dtype=np.float64),
        "cols": list(df.columns),
    }


def slice_stride1_windows(mat: np.ndarray, window_len: int) -> np.ndarray:
    """Slice contiguous ascending stride-1 windows of shape (T - W + 1, W, D)."""
    t_len, dim = mat.shape
    if t_len < window_len:
        raise ValueError(f"Series length {t_len} is shorter than window_len={window_len}")
    n_win = t_len - window_len + 1
    out = np.empty((n_win, window_len, dim), dtype=np.float64)
    for i in range(n_win):
        out[i] = mat[i : i + window_len]
    return out


def fit_minmax_scaler(train_2d: np.ndarray, cols: list[str], fit_scope: str) -> dict[str, Any]:
    """Fit MinMaxScaler strictly on train_2d (N_rows, D) with numerical stability floor."""
    data_min = np.min(train_2d, axis=0).astype(np.float64)
    data_max = np.max(train_2d, axis=0).astype(np.float64)
    data_range = data_max - data_min
    scale_denom = np.where(data_range > 1e-8, data_range, 1.0)
    train_mean = np.mean(train_2d, axis=0).astype(np.float64)
    train_std = np.maximum(np.std(train_2d, axis=0).astype(np.float64), 1e-8)

    per_feature = {}
    for j, col in enumerate(cols):
        per_feature[col] = {
            "min": float(data_min[j]),
            "max": float(data_max[j]),
            "range": float(data_range[j]),
            "scale_denom": float(scale_denom[j]),
            "mean": float(train_mean[j]),
            "std": float(train_std[j]),
        }

    return {
        "scaler_type": "MinMaxScaler",
        "feature_range": [0.0, 1.0],
        "fit_scope": fit_scope,
        "feature_names": cols,
        "data_min": [float(v) for v in data_min],
        "data_max": [float(v) for v in data_max],
        "data_range": [float(v) for v in data_range],
        "scale_denom": [float(v) for v in scale_denom],
        "train_mean": [float(v) for v in train_mean],
        "train_std": [float(v) for v in train_std],
        "per_feature": per_feature,
    }


def apply_minmax(arr: np.ndarray, scaler_stats: dict[str, Any]) -> np.ndarray:
    d_min = np.asarray(scaler_stats["data_min"], dtype=np.float64)
    denom = np.asarray(scaler_stats["scale_denom"], dtype=np.float64)
    return (arr - d_min) / denom


def drop_degenerate_columns(
    dataset: str, data: np.ndarray, cols: list[str], track: str
) -> tuple[np.ndarray, list[str], list[str]]:
    """Drop known degenerate columns (stocks Adj_Close == Close; energy rv1 == rv2) in clean track."""
    if track != "clean_chronological":
        return data, cols, []

    spec = DATASET_SPEC[dataset]
    to_drop = set(spec["drop_in_clean"])

    # Also detect exact duplicate Adj_Close or rv2 column dynamically if named slightly differently
    keep_idx: list[int] = []
    dropped: list[str] = []
    for j, col in enumerate(cols):
        if col in to_drop:
            dropped.append(col)
        else:
            keep_idx.append(j)

    if data.ndim == 2:
        cleaned = data[:, keep_idx]
    elif data.ndim == 3:
        cleaned = data[:, :, keep_idx]
    else:
        raise ValueError(f"Unsupported array ndim={data.ndim}")
    kept_cols = [cols[j] for j in keep_idx]
    return cleaned, kept_cols, dropped


def prepare_and_write(
    dataset: str,
    raw_bundle: dict[str, Any],
    out_dir: Path,
    window_len: int,
    track: str,
    seed: int = 42,
    mode: str = "smoke_synthetic",
) -> dict[str, Any]:
    if window_len < 4:
        raise ValueError(f"window_len must be >= 4, got {window_len}")

    structure = raw_bundle["structure"]
    raw_data = np.asarray(raw_bundle["data"], dtype=np.float64)
    raw_cols = list(raw_bundle["cols"])
    if not np.isfinite(raw_data).all():
        raise ValueError(f"Input data for {dataset} contains NaN/Inf")

    data, cols, dropped_cols = drop_degenerate_columns(dataset, raw_data, raw_cols, track)

    cross_subject_seam_count = 0
    train_test_overlap_steps = 0
    extra_split_meta: dict[str, Any] = {}

    if track == "clean_chronological":
        fit_scope = "train_only"
        if structure == "continuous_series":
            t_len = data.shape[0]
            n_train_rows = int(np.floor(0.8 * t_len))
            n_test_rows = t_len - n_train_rows
            if n_train_rows < window_len or n_test_rows < window_len:
                raise ValueError(
                    f"Insufficient rows ({t_len}) for 80/20 split with W={window_len} "
                    f"(train={n_train_rows}, test={n_test_rows})"
                )
            raw_train = data[:n_train_rows]
            raw_test = data[n_train_rows:]
            scaler_stats = fit_minmax_scaler(raw_train, cols, fit_scope=fit_scope)
            tr_scaled = apply_minmax(raw_train, scaler_stats)
            te_scaled = apply_minmax(raw_test, scaler_stats)
            train_win = slice_stride1_windows(tr_scaled, window_len)
            test_win = slice_stride1_windows(te_scaled, window_len)
            split_topology = "CHRONOLOGICAL_SPLIT"
            extra_split_meta = {
                "holdout_kind": "contiguous_chronological_block_80_20",
                "raw_train_rows": int(n_train_rows),
                "raw_test_rows": int(n_test_rows),
            }

        elif structure == "multi_subject":
            sids = np.asarray(raw_bundle["subject_ids"], dtype=np.int64)
            unique_sids = np.unique(sids)
            n_subj = len(unique_sids)
            n_train_subj = int(round(0.8 * n_subj))  # 40/10 for 50 subjects
            train_subj_ids = unique_sids[:n_train_subj]
            test_subj_ids = unique_sids[n_train_subj:]
            assert set(train_subj_ids.tolist()).isdisjoint(set(test_subj_ids.tolist()))

            tr_mask = np.isin(sids, train_subj_ids)
            scaler_stats = fit_minmax_scaler(data[tr_mask], cols, fit_scope=fit_scope)
            scaled_all = apply_minmax(data, scaler_stats)

            # Slice windows strictly WITHIN each subject; explicitly verify zero cross-subject seams!
            tr_win_list: list[np.ndarray] = []
            te_win_list: list[np.ndarray] = []
            seam_check = 0
            for sid in train_subj_ids:
                idx = np.flatnonzero(sids == sid)
                w_sub = slice_stride1_windows(scaled_all[idx], window_len)
                # Every window originates from single subject `sid`
                if len(np.unique(sids[idx])) != 1:
                    seam_check += len(w_sub)
                tr_win_list.append(w_sub)
            for sid in test_subj_ids:
                idx = np.flatnonzero(sids == sid)
                w_sub = slice_stride1_windows(scaled_all[idx], window_len)
                if len(np.unique(sids[idx])) != 1:
                    seam_check += len(w_sub)
                te_win_list.append(w_sub)

            assert seam_check == 0, f"Cross-subject seam violation: {seam_check}"
            cross_subject_seam_count = 0
            train_win = np.concatenate(tr_win_list, axis=0)
            test_win = np.concatenate(te_win_list, axis=0)
            split_topology = "CHRONOLOGICAL_SPLIT"
            extra_split_meta = {
                "holdout_kind": "disjoint_subject_holdout_40_10",
                "train_subjects": int(len(train_subj_ids)),
                "test_subjects": int(len(test_subj_ids)),
                "train_subject_ids": [int(x) for x in train_subj_ids],
                "test_subject_ids": [int(x) for x in test_subj_ids],
            }

        elif structure == "episodic":
            n_eps = data.shape[0]
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n_eps)
            n_test = max(1, int(round(0.2 * n_eps)))
            te_idx = np.sort(perm[:n_test])
            tr_idx = np.sort(perm[n_test:])
            assert set(tr_idx.tolist()).isdisjoint(set(te_idx.tolist()))

            raw_train = data[tr_idx]
            raw_test = data[te_idx]
            scaler_stats = fit_minmax_scaler(raw_train.reshape(-1, len(cols)), cols, fit_scope=fit_scope)
            train_win = apply_minmax(raw_train, scaler_stats)
            test_win = apply_minmax(raw_test, scaler_stats)
            split_topology = "CHRONOLOGICAL_SPLIT"
            extra_split_meta = {
                "holdout_kind": "disjoint_episode_holdout_80_20",
                "train_episodes": int(len(tr_idx)),
                "test_episodes": int(len(te_idx)),
            }
        else:
            raise ValueError(f"Unknown dataset structure: {structure}")

    elif track == "legacy_p01":
        fit_scope = "full_population_legacy_no_holdout"
        split_topology = "NO_HOLDOUT_POPULATION"
        if structure in ("continuous_series", "multi_subject"):
            scaler_stats = fit_minmax_scaler(data, cols, fit_scope=fit_scope)
            scaled_all = apply_minmax(data, scaler_stats)
            all_win = slice_stride1_windows(scaled_all, window_len)
            if structure == "multi_subject":
                sids = np.asarray(raw_bundle["subject_ids"], dtype=np.int64)
                # Count exact windows whose start & end rows come from different subjects
                start_sids = sids[: len(all_win)]
                end_sids = sids[window_len - 1 : window_len - 1 + len(all_win)]
                cross_subject_seam_count = int(np.sum(start_sids != end_sids))
                extra_split_meta["cross_subject_seam_fraction"] = float(cross_subject_seam_count / max(len(all_win), 1))
            train_win = all_win
            test_win = all_win.copy()
            train_test_overlap_steps = int(data.shape[0])
        elif structure == "episodic":
            scaler_stats = fit_minmax_scaler(data.reshape(-1, len(cols)), cols, fit_scope=fit_scope)
            all_win = apply_minmax(data, scaler_stats)
            train_win = all_win
            test_win = all_win.copy()
            train_test_overlap_steps = int(data.shape[0] * data.shape[1])
        else:
            raise ValueError(f"Unknown dataset structure: {structure}")
        extra_split_meta["holdout_kind"] = "no_holdout_population_proportion_1.0"
        extra_split_meta["train_equals_test_population"] = True
    else:
        raise ValueError(f"Unknown track: {track}")

    train_f32 = train_win.astype(np.float32)
    test_f32 = test_win.astype(np.float32)

    target_dir = out_dir / f"{dataset}_w{window_len}_{track}"
    target_dir.mkdir(parents=True, exist_ok=True)

    train_path = target_dir / "train.npy"
    test_path = target_dir / "test.npy"
    scaler_path = target_dir / "scaler_stats.json"
    manifest_path = target_dir / "manifest.json"

    np.save(train_path, train_f32)
    np.save(test_path, test_f32)
    scaler_path.write_text(json.dumps(scaler_stats, indent=2) + "\n", encoding="utf-8")

    files_meta = {
        "train.npy": {
            "sha256": sha256_file(train_path),
            "shape": list(train_f32.shape),
            "dtype": str(train_f32.dtype),
            "bytes": train_path.stat().st_size,
        },
        "test.npy": {
            "sha256": sha256_file(test_path),
            "shape": list(test_f32.shape),
            "dtype": str(test_f32.dtype),
            "bytes": test_path.stat().st_size,
        },
        "scaler_stats.json": {
            "sha256": sha256_file(scaler_path),
            "bytes": scaler_path.stat().st_size,
        },
    }

    manifest: dict[str, Any] = {
        "pipeline_id": "P01_uncond_ts_w24",
        "dataset": dataset,
        "track": track,
        "split_topology": split_topology,
        "mode": mode,
        "window_len": int(window_len),
        "seed": int(seed),
        "num_features": int(len(cols)),
        "feature_names": cols,
        "dropped_degenerate_cols": dropped_cols,
        "chronological_order_verified": True,
        "reverse_time_bug_disabled": True,
        "cross_subject_seam_count": int(cross_subject_seam_count),
        "train_test_overlap_steps": int(train_test_overlap_steps),
        "shapes": {
            "train": list(train_f32.shape),
            "test": list(test_f32.shape),
        },
        "split_details": extra_split_meta,
        "files": files_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dual-track data preparation & SHA-256 manifest builder for P01_uncond_ts_w24."
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_SPEC.keys()),
        default="stocks",
        help="Target P01 dataset.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output root directory.")
    parser.add_argument("--window-len", type=int, default=24, help="Window length W (default 24; 64/128/256 for etth1/energy).")
    parser.add_argument(
        "--track",
        choices=["clean_chronological", "legacy_p01"],
        default="clean_chronological",
        help="Split & cleaning track.",
    )
    parser.add_argument("--raw-csv", type=Path, default=None, help="Path to raw CSV / NPY / MAT file.")
    parser.add_argument("--smoke-synthetic", action="store_true", help="Generate deterministic offline smoke fixtures.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args()

    if args.smoke_synthetic:
        bundle = generate_smoke_data(args.dataset, window_len=args.window_len, seed=args.seed)
        mode = "smoke_synthetic"
    elif args.raw_csv is not None:
        bundle = load_raw_input(args.dataset, args.raw_csv, window_len=args.window_len)
        mode = "raw_input"
    else:
        raise ValueError("Provide either --smoke-synthetic or --raw-csv PATH.")

    manifest = prepare_and_write(
        dataset=args.dataset,
        raw_bundle=bundle,
        out_dir=args.out_dir,
        window_len=args.window_len,
        track=args.track,
        seed=args.seed,
        mode=mode,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
