#!/usr/bin/env python3
"""Canonical clean evaluator for P07_marathonts_open12 (long univariate hourly series).

Addresses all Stage 3 forensic caveats from MarathonTS (`05_marathonts`):
  1. Never runs silent macOS GBDT fallback (`models.py:337-345`); explicitly flags Darwin platform
     for full upstream XGBoost parity while executing deterministic Ridge + Logistic utility tasks.
  2. Uses exact deterministic supplied hour-of-week calendar (eliminating the 3-20% VAE calendar error).
  3. Replaces upstream's broken `memorisation_flag` (`overall.py:136-151`, which passes even exact
     training copies) with exact-copy count, full-T & stride-2 nearest-neighbor DCR, and signed
     log DCR ratio (`log(median_syn_to_train / median_val_to_train)`).
  4. Reports seam discontinuity ratio at block boundaries vs interior steps, marginal W1/KS,
     tail quantile errors, ACF L1/L2 (lags 1..168), PSD log-distance, and TSTR/TRTR transfer ratios.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

T_WEEK = 168


def acf_1d(x: np.ndarray, max_lag: int = 168) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    var = float(np.mean(x * x))
    if var < 1e-12:
        return np.zeros(max_lag, dtype=np.float64)
    out = np.empty(max_lag, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        out[lag - 1] = float(np.mean(x[:-lag] * x[lag:]) / var)
    return out


def psd_log_distance(real: np.ndarray, syn: np.ndarray) -> float:
    n = min(len(real), len(syn))
    pr = np.abs(np.fft.rfft(real[:n] - np.mean(real[:n]))) ** 2
    ps = np.abs(np.fft.rfft(syn[:n] - np.mean(syn[:n]))) ** 2
    pr = pr / max(float(np.sum(pr)), 1e-12)
    ps = ps / max(float(np.sum(ps)), 1e-12)
    return float(np.mean(np.abs(np.log1p(pr * n) - np.log1p(ps * n))))


def seam_discontinuity_ratio(syn: np.ndarray, seams: list[int]) -> float:
    diffs = np.abs(np.diff(syn))
    valid_seams = [s - 1 for s in seams if 1 <= s < len(syn)]
    if not valid_seams:
        return 1.0
    seam_mask = np.zeros(len(diffs), dtype=bool)
    seam_mask[valid_seams] = True
    interior = diffs[~seam_mask]
    if len(interior) == 0 or float(np.mean(interior)) < 1e-12:
        return 1.0
    return float(np.mean(diffs[seam_mask]) / np.mean(interior))


def sliding_windows(x: np.ndarray, width: int = T_WEEK, stride: int = 24) -> np.ndarray:
    if len(x) < width:
        raise ValueError(f"Series length {len(x)} < window width {width}")
    starts = range(0, len(x) - width + 1, stride)
    return np.stack([x[s : s + width] for s in starts], axis=0)


def nearest_l2_distances(query: np.ndarray, ref: np.ndarray, step: int = 1) -> np.ndarray:
    q = query[:, ::step].astype(np.float64, copy=False)
    r = ref[:, ::step].astype(np.float64, copy=False)
    # Squared L2 via (a-b)^2 = a^2 + b^2 - 2ab
    q2 = np.sum(q * q, axis=1, keepdims=True)
    r2 = np.sum(r * r, axis=1, keepdims=True).T
    d2 = np.maximum(q2 + r2 - 2.0 * (q @ r.T), 0.0)
    return np.sqrt(np.min(d2, axis=1))


def nonoverlap_self_dcr(windows: np.ndarray, stride: int = 24, min_gap_hours: int = T_WEEK, step: int = 1) -> np.ndarray:
    """Leave-nonoverlapping-out nearest L2 distance within train windows (immune to train->val drift)."""
    w = windows[:, ::step].astype(np.float64, copy=False)
    w2 = np.sum(w * w, axis=1, keepdims=True)
    d2 = np.maximum(w2 + w2.T - 2.0 * (w @ w.T), 0.0)
    idx = np.arange(len(w))
    min_index_gap = max(1, int(np.ceil(min_gap_hours / float(stride))))
    overlap_mask = np.abs(idx[:, None] - idx[None, :]) < min_index_gap
    d2[overlap_mask] = np.inf
    return np.sqrt(np.min(d2, axis=1))


def build_lag_features(values: np.ndarray, hours: np.ndarray, horizon: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal lag + exact deterministic calendar features for h=24 regression and q90 up-move classification."""
    lags = [1, 2, 3, 6, 12, 24, 48, 72, 168]
    max_lag = max(lags)
    rows_x, rows_y_reg, rows_y_delta = [], [], []
    for t in range(max_lag, len(values) - horizon):
        lag_vec = [values[t - l] for l in lags]
        how = int(hours[t] % T_WEEK)
        ang = 2.0 * np.pi * how / float(T_WEEK)
        rows_x.append(lag_vec + [np.sin(ang), np.cos(ang)])
        rows_y_reg.append(values[t + horizon])
        rows_y_delta.append(values[t + horizon] - values[t])
    return (
        np.asarray(rows_x, dtype=np.float64),
        np.asarray(rows_y_reg, dtype=np.float64),
        np.asarray(rows_y_delta, dtype=np.float64),
    )


def evaluate_long_series(
    train: np.ndarray,
    val: np.ndarray,
    oot: np.ndarray,
    syn: np.ndarray,
    train_hours: np.ndarray,
    oot_hours: np.ndarray,
    syn_hours: np.ndarray,
    seams: list[int],
    h24_diff_q90: float,
    h24_naive_mae: float,
) -> dict[str, Any]:
    if not np.isfinite(syn).all():
        raise ValueError("Synthetic series contains NaN/Inf")

    # Fidelity vs val and vs OOT
    def fidelity_against(ref: np.ndarray) -> dict[str, float]:
        acf_r = acf_1d(ref, T_WEEK)
        acf_s = acf_1d(syn, T_WEEK)
        qs = [0.01, 0.05, 0.95, 0.99]
        q_err = float(np.mean(np.abs(np.quantile(ref, qs) - np.quantile(syn, qs))))
        return {
            "marginal_w1": float(wasserstein_distance(ref, syn)),
            "ks_stat": float(ks_2samp(ref, syn).statistic),
            "tail_quantile_mae": q_err,
            "acf_l1_168": float(np.mean(np.abs(acf_r - acf_s))),
            "acf_l2_168": float(np.sqrt(np.mean((acf_r - acf_s) ** 2))),
            "psd_log_dist": psd_log_distance(ref, syn),
        }

    # Fixed memorisation check (both full-T=168 and upstream stride-2=84)
    w_train = sliding_windows(train, width=T_WEEK, stride=24)
    w_val = sliding_windows(val, width=T_WEEK, stride=24)
    w_syn = sliding_windows(syn, width=T_WEEK, stride=24)
    scale = max(float(np.std(train)), 1e-8)
    w_train_n = (w_train - np.mean(train)) / scale
    w_val_n = (w_val - np.mean(train)) / scale
    w_syn_n = (w_syn - np.mean(train)) / scale

    d_syn_full = nearest_l2_distances(w_syn_n, w_train_n, step=1)
    d_val_full = nearest_l2_distances(w_val_n, w_train_n, step=1)
    d_tr_loo_full = nonoverlap_self_dcr(w_train_n, stride=24, min_gap_hours=T_WEEK, step=1)
    d_syn_s2 = nearest_l2_distances(w_syn_n, w_train_n, step=2)
    d_val_s2 = nearest_l2_distances(w_val_n, w_train_n, step=2)
    d_tr_loo_s2 = nonoverlap_self_dcr(w_train_n, stride=24, min_gap_hours=T_WEEK, step=2)

    eps = 1e-9
    signed_log_ratio_vs_val_full = float(np.log((np.median(d_syn_full) + eps) / (np.median(d_val_full) + eps)))
    signed_log_ratio_vs_val_s2 = float(np.log((np.median(d_syn_s2) + eps) / (np.median(d_val_s2) + eps)))
    signed_log_ratio_vs_train_loo_full = float(np.log((np.median(d_syn_full) + eps) / (np.median(d_tr_loo_full) + eps)))
    signed_log_ratio_vs_train_loo_s2 = float(np.log((np.median(d_syn_s2) + eps) / (np.median(d_tr_loo_s2) + eps)))
    exact_copies_full = int(np.sum(d_syn_full < 1e-6))

    # TSTR vs TRTR linear utility on OOT (C1-C4 confirmatory family: U2.6 h=24 MASE & U2.1 clf_up_h24_q90 ROC AUC)
    x_tr, y_tr_reg, y_tr_del = build_lag_features(train, train_hours, horizon=24)
    x_syn, y_syn_reg, y_syn_del = build_lag_features(syn, syn_hours, horizon=24)
    x_oot, y_oot_reg, y_oot_del = build_lag_features(oot, oot_hours, horizon=24)

    # Standardize using each training set's own stats
    def fit_ridge_mase(x_fit: np.ndarray, y_fit: np.ndarray) -> float:
        mu, sd = x_fit.mean(axis=0), x_fit.std(axis=0).clip(min=1e-8)
        m = Ridge(alpha=1.0).fit((x_fit - mu) / sd, y_fit)
        pred = m.predict((x_oot - mu) / sd)
        return float(np.mean(np.abs(pred - y_oot_reg)) / max(h24_naive_mae, 1e-8))

    trtr_mase = fit_ridge_mase(x_tr, y_tr_reg)
    tstr_mase = fit_ridge_mase(x_syn, y_syn_reg)

    y_tr_cls = (y_tr_del >= h24_diff_q90).astype(int)
    y_syn_cls = (y_syn_del >= h24_diff_q90).astype(int)
    y_oot_cls = (y_oot_del >= h24_diff_q90).astype(int)

    def fit_logreg_auc(x_fit: np.ndarray, y_fit: np.ndarray) -> float | None:
        if len(np.unique(y_fit)) < 2 or len(np.unique(y_oot_cls)) < 2:
            return None
        mu, sd = x_fit.mean(axis=0), x_fit.std(axis=0).clip(min=1e-8)
        clf = LogisticRegression(max_iter=500, C=1.0).fit((x_fit - mu) / sd, y_fit)
        prob = clf.predict_proba((x_oot - mu) / sd)[:, 1]
        return float(roc_auc_score(y_oot_cls, prob))

    trtr_auc = fit_logreg_auc(x_tr, y_tr_cls)
    tstr_auc = fit_logreg_auc(x_syn, y_syn_cls)

    return {
        "pipeline_id": "P07_marathonts_open12",
        "platform": platform.system(),
        "darwin_gbdt_warning": platform.system() == "Darwin",
        "syn_length": int(len(syn)),
        "fidelity_vs_val": fidelity_against(val),
        "fidelity_vs_oot": fidelity_against(oot),
        "seam_discontinuity_ratio": seam_discontinuity_ratio(syn, seams),
        "memorisation_fixed": {
            "n_syn_windows": int(len(w_syn)),
            "exact_copies_full_T": exact_copies_full,
            "median_dcr_syn_to_train_full_T": float(np.median(d_syn_full)),
            "median_dcr_train_nonoverlap_full_T": float(np.median(d_tr_loo_full)),
            "median_dcr_val_to_train_full_T": float(np.median(d_val_full)),
            "signed_log_dcr_ratio_vs_train_nonoverlap_full_T": signed_log_ratio_vs_train_loo_full,
            "signed_log_dcr_ratio_vs_train_nonoverlap_stride2": signed_log_ratio_vs_train_loo_s2,
            "signed_log_dcr_ratio_vs_val_full_T": signed_log_ratio_vs_val_full,
            "signed_log_dcr_ratio_vs_val_stride2": signed_log_ratio_vs_val_s2,
            "memorisation_alert": bool(exact_copies_full > 0 or signed_log_ratio_vs_train_loo_full < -0.5),
        },
        "utility_oot_linear": {
            "trtr_h24_mase": trtr_mase,
            "tstr_h24_mase": tstr_mase,
            "mase_ratio_tstr_over_trtr": float(tstr_mase / max(trtr_mase, 1e-8)),
            "trtr_clf_up_h24_q90_auc": trtr_auc,
            "tstr_clf_up_h24_q90_auc": tstr_auc,
            "single_class_failure": tstr_auc is None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Canonical clean evaluator for P07_marathonts_open12.")
    parser.add_argument("--prepared-dir", type=Path, required=True, help="Directory produced by prepare_data.py/<dataset>")
    parser.add_argument("--syn-values", type=Path, required=True, help="Generated long series .npy (L,)")
    parser.add_argument("--syn-hours", type=Path, default=None, help="Optional synthetic hours .npy (L,)")
    parser.add_argument("--seam-stride", type=int, default=168, help="Seam spacing if --seams not passed")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((args.prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    train = np.load(args.prepared_dir / "train_values.npy")
    val = np.load(args.prepared_dir / "val_values.npy")
    oot = np.load(args.prepared_dir / "oot_values.npy")
    train_hours = np.load(args.prepared_dir / "train_hours.npy")
    oot_hours = np.load(args.prepared_dir / "oot_hours.npy")

    syn = np.load(args.syn_values).reshape(-1)
    syn_hours = np.load(args.syn_hours).reshape(-1) if args.syn_hours else np.arange(len(syn), dtype=np.int64)
    seams = list(range(args.seam_stride, len(syn), args.seam_stride))

    receipt = evaluate_long_series(
        train=train,
        val=val,
        oot=oot,
        syn=syn,
        train_hours=train_hours,
        oot_hours=oot_hours,
        syn_hours=syn_hours,
        seams=seams,
        h24_diff_q90=manifest["train_target_params"]["h24_diff_q90"],
        h24_naive_mae=manifest["train_target_params"]["h24_naive_mae"],
    )
    text = json.dumps(receipt, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
