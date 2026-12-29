#!/usr/bin/env python3
"""Canonical probabilistic & physical-integrity evaluator for P04_electricity_forecast.

Evaluates raw physical-scale predictive sample tensors of shape (N_test_windows, N_samples, 24, K)
(e.g., (7, 100, 24, 370)) against `test_windows.npy[:, 168:192, :]`, computing:
  - crps_19tick:       CSDI exact 19 quantiles (0.05..0.95) normalized pinball loss
  - crps_9decile:      GluonTS / TSDiff exact 9 deciles (0.1..0.9) normalized pinball loss
  - crps_sum_19tick:   Aggregate-sum CRPS (19 quantiles) summing across K customers BEFORE quantiles
  - crps_sum_9decile:  Aggregate-sum CRPS (9 deciles) summing across K customers BEFORE quantiles
  - median_mae:        MAE of CSDI lower median (order statistic index (S-1)//2)
  - median_rmse:       RMSE of CSDI lower median
  - mean_rmse:         RMSE of sample mean
  - physical_integrity: negative_load_count, negative_load_fraction, min_predicted_load,
                        clamped_median_mae (and clamped comparison metrics for clip(min=0))

Also supports `--run-persistence-baselines` to compute exact `Persistence_24h` (daily seasonal naive)
and `Persistence_168h` (weekly seasonal naive) directly from `test_windows.npy`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PIPELINE_ID = "P04_electricity_forecast"
HISTORY_LEN = 168
PRED_LEN = 24
WINDOW_LEN = HISTORY_LEN + PRED_LEN

QUANTILES_19TICK = np.round(np.arange(0.05, 1.0, 0.05), 2)  # 19 ticks: 0.05 .. 0.95
QUANTILES_9DECILE = np.round(np.arange(0.1, 1.0, 0.1), 1)   # 9 deciles: 0.1 .. 0.9


def quantiles_from_sorted(sorted_samples: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Exact linear-interpolation quantiles along axis=1 from an already-sorted array.

    Matches `np.quantile(samples, quantiles, axis=1)` and `torch.quantile(..., dim=1)` exactly
    while avoiding repeated sorting across 19-tick, 9-decile, and lower-median computations.
    """
    n_samples = sorted_samples.shape[1]
    out_shape = (len(quantiles),) + sorted_samples.shape[:1] + sorted_samples.shape[2:]
    out = np.empty(out_shape, dtype=np.float64)
    if n_samples == 1:
        out[:] = sorted_samples[:, 0, ...]
        return out

    max_idx = n_samples - 1
    for i, q in enumerate(quantiles):
        pos = float(q) * max_idx
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        if lo == hi:
            out[i] = sorted_samples[:, lo, ...]
        else:
            w = pos - lo
            out[i] = (1.0 - w) * sorted_samples[:, lo, ...] + w * sorted_samples[:, hi, ...]
    return out


def normalized_pinball_crps(
    sorted_samples: np.ndarray,
    target: np.ndarray,
    quantiles: np.ndarray,
) -> float:
    """Compute CSDI / GluonTS normalized average quantile loss over given quantile grid.

    For each quantile q:
        2 * sum(max(q * (y - y_q), (q - 1) * (y - y_q))) / sum(|y|)
    averaged uniformly across all q in `quantiles`.
    """
    denom = float(np.sum(np.abs(target)))
    if denom <= 0.0:
        raise ValueError(f"Non-positive target magnitude denominator: {denom}")

    q_preds = quantiles_from_sorted(sorted_samples, quantiles)  # (Q, ...)
    total_q_loss = 0.0
    for i, q in enumerate(quantiles):
        qf = float(q)
        diff = target - q_preds[i]
        # Equivalent to abs((y_q - y) * ((y <= y_q) - q)) in CSDI utils.py:77-80
        pinball = np.where(diff >= 0.0, qf * diff, (qf - 1.0) * diff)
        total_q_loss += 2.0 * float(np.sum(pinball)) / denom
    return float(total_q_loss / len(quantiles))


def evaluate_predictions(test_windows: np.ndarray, pred_samples: np.ndarray) -> dict[str, Any]:
    """Evaluate raw physical predictions (N, S, 24, K) against test_windows (N, 192, K)."""
    if test_windows.ndim != 3 or test_windows.shape[1] != WINDOW_LEN:
        raise ValueError(f"Expected test_windows (N, {WINDOW_LEN}, K), got {test_windows.shape}")
    if pred_samples.ndim != 4:
        raise ValueError(
            f"Expected pred_samples 4D (N_test_windows, N_samples, {PRED_LEN}, K), got {pred_samples.shape}"
        )

    n_win, _, n_customers = test_windows.shape
    if pred_samples.shape[0] != n_win or pred_samples.shape[2] != PRED_LEN or pred_samples.shape[3] != n_customers:
        raise ValueError(
            f"Shape mismatch: test_windows={test_windows.shape} expects pred_samples=({n_win}, S, {PRED_LEN}, {n_customers}), "
            f"got {pred_samples.shape}"
        )
    if pred_samples.shape[1] < 1:
        raise ValueError("pred_samples must have N_samples >= 1")
    if not np.isfinite(test_windows).all():
        raise ValueError("test_windows contains NaN/Inf")
    if not np.isfinite(pred_samples).all():
        raise ValueError("pred_samples contains NaN/Inf (explicit failure; never silently clamped)")

    target = test_windows[:, HISTORY_LEN:, :].astype(np.float64, copy=False)  # (N, 24, K)
    samples = pred_samples.astype(np.float64, copy=False)                     # (N, S, 24, K)
    n_samples = int(samples.shape[1])

    # Sort once along sample axis for exact 19-tick CRPS, 9-decile CRPS, and CSDI lower median
    sorted_samples = np.sort(samples, axis=1)
    lower_median_idx = (n_samples - 1) // 2  # Exact PyTorch torch.median(dim=1) lower order statistic
    lower_median = sorted_samples[:, lower_median_idx, :, :]
    mean_pred = np.mean(samples, axis=1)

    # Marginal normalized CRPS (CSDI 19-tick & GluonTS/TSDiff 9-decile)
    crps_19tick = normalized_pinball_crps(sorted_samples, target, QUANTILES_19TICK)
    crps_9decile = normalized_pinball_crps(sorted_samples, target, QUANTILES_9DECILE)

    # Aggregate-sum CRPS: sum across all K customers BEFORE taking quantiles (tests cross-customer covariance!)
    samples_sum = np.sum(samples, axis=-1)  # (N, S, 24)
    target_sum = np.sum(target, axis=-1)    # (N, 24)
    sorted_samples_sum = np.sort(samples_sum, axis=1)
    crps_sum_19tick = normalized_pinball_crps(sorted_samples_sum, target_sum, QUANTILES_19TICK)
    crps_sum_9decile = normalized_pinball_crps(sorted_samples_sum, target_sum, QUANTILES_9DECILE)

    # Point error metrics (CSDI lower median for MAE/RMSE + sample mean for RMSE)
    median_mae = float(np.mean(np.abs(lower_median - target)))
    median_mse = float(np.mean((lower_median - target) ** 2))
    median_rmse = float(np.sqrt(median_mse))
    mean_mse = float(np.mean((mean_pred - target) ** 2))
    mean_rmse = float(np.sqrt(mean_mse))

    denom_abs = float(np.sum(np.abs(target)))
    nd_median = float(np.sum(np.abs(lower_median - target)) / denom_abs)
    nrmse_mean = float(mean_rmse / float(np.mean(np.abs(target))))

    # Physical integrity audit: strictly non-negative electricity loads (>= 0)
    neg_mask = samples < 0.0
    negative_load_count = int(np.sum(neg_mask))
    negative_load_fraction = float(negative_load_count / samples.size)
    min_predicted_load = float(np.min(samples))

    # Compare unclamped vs clip(min=0)
    clamped_median = np.clip(lower_median, 0.0, None)  # monotone clip preserves lower order statistic
    clamped_median_mae = float(np.mean(np.abs(clamped_median - target)))
    clamped_median_rmse = float(np.sqrt(np.mean((clamped_median - target) ** 2)))

    if negative_load_count > 0:
        clamped_sorted = np.clip(sorted_samples, 0.0, None)
        clamped_crps_19tick = normalized_pinball_crps(clamped_sorted, target, QUANTILES_19TICK)
        clamped_sum_sorted = np.sort(np.sum(np.clip(samples, 0.0, None), axis=-1), axis=1)
        clamped_crps_sum_19tick = normalized_pinball_crps(clamped_sum_sorted, target_sum, QUANTILES_19TICK)
    else:
        clamped_crps_19tick = crps_19tick
        clamped_crps_sum_19tick = crps_sum_19tick

    return {
        "n_test_windows": int(n_win),
        "n_samples": n_samples,
        "pred_length": PRED_LEN,
        "n_customers": int(n_customers),
        "crps_19tick": crps_19tick,
        "crps_9decile": crps_9decile,
        "crps_sum_19tick": crps_sum_19tick,
        "crps_sum_9decile": crps_sum_9decile,
        "median_mae": median_mae,
        "median_rmse": median_rmse,
        "mean_rmse": mean_rmse,
        "median_mse": median_mse,
        "mean_mse": mean_mse,
        "nd_median": nd_median,
        "nrmse_mean": nrmse_mean,
        "physical_integrity": {
            "negative_load_count": negative_load_count,
            "negative_load_fraction": negative_load_fraction,
            "min_predicted_load": min_predicted_load,
            "median_negative_count": int(np.sum(lower_median < 0.0)),
            "clamped_median_mae": clamped_median_mae,
            "clamped_median_rmse": clamped_median_rmse,
            "median_mae_delta_clamped_minus_raw": float(clamped_median_mae - median_mae),
            "clamped_crps_19tick": clamped_crps_19tick,
            "clamped_crps_sum_19tick": clamped_crps_sum_19tick,
        },
    }


def build_persistence_baselines(test_windows: np.ndarray) -> dict[str, np.ndarray]:
    """Construct exact Persistence_24h (daily naive) and Persistence_168h (weekly naive) predictions.

    For each test window `win` of shape (192, K) with history `win[:168]` and target `win[168:192]`:
      - Persistence_24h  repeats the preceding 24h: `win[144:168]` (lag = 24h)
      - Persistence_168h repeats the same day 1 week prior: `win[0:24]` (lag = 168h)
    """
    if test_windows.ndim != 3 or test_windows.shape[1] != WINDOW_LEN:
        raise ValueError(f"Expected test_windows (N, {WINDOW_LEN}, K), got {test_windows.shape}")
    p24 = test_windows[:, HISTORY_LEN - PRED_LEN : HISTORY_LEN, :][:, None, :, :]   # (N, 1, 24, K)
    p168 = test_windows[:, 0:PRED_LEN, :][:, None, :, :]                           # (N, 1, 24, K)
    return {
        "Persistence_24h": p24,
        "Persistence_168h": p168,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Canonical evaluator for P04_electricity_forecast (raw physical load scale)."
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        required=True,
        help="Prepared directory produced by prepare_data.py (containing test_windows.npy).",
    )
    parser.add_argument(
        "--pred-samples",
        type=Path,
        default=None,
        help="Path to raw physical predictions .npy of shape (N_test_windows, N_samples, 24, K).",
    )
    parser.add_argument(
        "--run-persistence-baselines",
        action="store_true",
        help="Compute exact Persistence_24h and Persistence_168h reference scores from test_windows.npy.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path to write JSON evaluation receipt.",
    )
    args = parser.parse_args()

    if args.pred_samples is None and not args.run_persistence_baselines:
        raise ValueError("Specify --pred-samples PATH and/or --run-persistence-baselines.")

    test_windows_path = args.prepared_dir / "test_windows.npy"
    if not test_windows_path.exists():
        raise FileNotFoundError(f"Missing test_windows.npy in {args.prepared_dir}")
    test_windows = np.load(test_windows_path)

    manifest_path = args.prepared_dir / "manifest.json"
    scaler_fit_slice = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        scaler_fit_slice = manifest.get("scaler_fit_slice")

    receipt: dict[str, Any] = {
        "pipeline_id": PIPELINE_ID,
        "prepared_dir": str(args.prepared_dir),
        "scaler_fit_slice": scaler_fit_slice,
    }

    if args.pred_samples is not None:
        pred_samples = np.load(args.pred_samples)
        metrics = evaluate_predictions(test_windows, pred_samples)
        receipt["pred_samples_path"] = str(args.pred_samples)
        receipt.update(metrics)

    if args.run_persistence_baselines:
        baselines = build_persistence_baselines(test_windows)
        receipt["persistence_baselines"] = {
            name: evaluate_predictions(test_windows, preds)
            for name, preds in baselines.items()
        }

    text = json.dumps(receipt, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
