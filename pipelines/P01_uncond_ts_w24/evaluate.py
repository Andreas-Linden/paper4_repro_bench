#!/usr/bin/env python3
"""Canonical pure NumPy/SciPy/scikit-learn evaluator for P01_uncond_ts_w24.

Repairs all major upstream evaluator defects documented in Category C audits:
  1. `discriminative`: 5-fold StratifiedKFold order-sensitive window discriminator
     (lag-1 ACF, first-diff mean/std, spectral low/high ratio, cross-channel correlation,
     asymmetry, zero-variance channel fraction), reporting TRUE sample SD (ddof=1) across
     folds instead of Diffusion-TS/PaD-TS/FlowTS's mislabeled 95% Student-t CI half-width.
  2. `predictive_all_features`: Causal next-step Ridge regressor trained on synthetic (TSTR)
     vs real train (TRTR), evaluated on held-out real test across ALL continuous channels
     (fixing TimeGAN's last-col-only rv2 white-noise target and ImagenI2R's iterations=2 bug),
     while separately reporting `last_col_mae` for legacy traceability.
  3. `correlational_unbiased`: Strictly off-diagonal Pearson correlation MAE normalized by
     D*(D-1)/2 (fixing Diffusion-TS/FlowTS/PaD-TS's hardcoded `/ 10.` divisor and diagonal
     inclusion), plus explicit `zero_variance_channel_count`.
  4. `distributional`: Deterministic full-sample `marginal_w1_norm`, `first_diff_w1_norm`,
     `acf1_mae`, and `spectral_l1_err` (replacing PaD-TS's circular RBF-MMD VDS/FDDS and
     unseeded subsampling).
  5. `integrity_guards`: `shape_match`, `finite_all`, `chronological_order_flag`,
     `reverse_time_alert` (odd-parity drift + lag-1 diff skewness + antisymmetric lead-lag
     cross-correlation alignment), and `constant_collapse_alert`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def _per_window_acf1(arr: np.ndarray) -> np.ndarray:
    """Compute per-window lag-1 autocorrelation of shape (N, D); 0.0 when window variance <= 1e-12."""
    xc = arr - np.mean(arr, axis=1, keepdims=True)
    var = np.mean(xc * xc, axis=1)  # (N, D)
    cov1 = np.mean(xc[:, :-1, :] * xc[:, 1:, :], axis=1)  # (N, D)
    acf1 = np.zeros_like(var, dtype=np.float64)
    valid = var > 1e-12
    acf1[valid] = np.clip(cov1[valid] / var[valid], -1.0, 1.0)
    return acf1


def _spectral_low_high_log_ratio(arr: np.ndarray) -> np.ndarray:
    """Log-ratio of low-frequency to high-frequency power spectrum per window & channel (N, D)."""
    xc = arr - np.mean(arr, axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(xc, axis=1)) ** 2  # (N, F, D)
    ac_power = power[:, 1:, :]  # exclude DC bin
    n_bins = ac_power.shape[1]
    if n_bins < 2:
        return np.zeros((arr.shape[0], arr.shape[2]), dtype=np.float64)
    mid = max(1, n_bins // 2)
    low_p = np.sum(ac_power[:, :mid, :], axis=1)
    high_p = np.sum(ac_power[:, mid:, :], axis=1)
    return np.log1p(low_p / (high_p + 1e-12))


def _window_offdiag_corr_features(arr: np.ndarray, max_explicit_pairs: int = 45) -> np.ndarray:
    """Extract per-window cross-channel lag-0 correlation features (N, K)."""
    n_win, _, dim = arr.shape
    if dim < 2:
        return np.zeros((n_win, 1), dtype=np.float64)

    tri_i, tri_j = np.triu_indices(dim, k=1)
    n_pairs = len(tri_i)
    if n_pairs <= max_explicit_pairs:
        pair_sel = np.arange(n_pairs)
    else:
        pair_sel = np.linspace(0, n_pairs - 1, max_explicit_pairs, dtype=int)

    # Summary stats (7) + selected explicit off-diagonal pair correlations
    n_summary = 7
    feats = np.zeros((n_win, n_summary + len(pair_sel)), dtype=np.float64)

    for idx in range(n_win):
        x = arr[idx]  # (W, D)
        xc = x - np.mean(x, axis=0, keepdims=True)
        sd = np.std(xc, axis=0)
        valid = sd > 1e-12
        corr = np.zeros((dim, dim), dtype=np.float64)
        if np.sum(valid) >= 2:
            xn = xc[:, valid] / sd[valid][None, :]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                sub = np.clip((xn.T @ xn) / max(x.shape[0], 1), -1.0, 1.0)
            v_idx = np.flatnonzero(valid)
            corr[np.ix_(v_idx, v_idx)] = sub
        off = corr[tri_i, tri_j]
        feats[idx, 0] = float(np.mean(off))
        feats[idx, 1] = float(np.std(off))
        feats[idx, 2] = float(np.mean(np.abs(off)))
        feats[idx, 3] = float(np.quantile(off, 0.10))
        feats[idx, 4] = float(np.quantile(off, 0.50))
        feats[idx, 5] = float(np.quantile(off, 0.90))
        feats[idx, 6] = float(np.max(np.abs(off)))
        feats[idx, n_summary:] = off[pair_sel]
    return feats


def extract_order_sensitive_window_features(arr: np.ndarray) -> np.ndarray:
    """Build strictly order-sensitive window feature matrix (N, F) catching shuffle & collapse."""
    x = np.asarray(arr, dtype=np.float64)
    n_win, _, dim = x.shape

    ch_mean = np.mean(x, axis=1)  # (N, D)
    ch_std = np.std(x, axis=1)  # (N, D)

    dx = np.diff(x, axis=1)  # (N, W-1, D)
    dx_mean = np.mean(dx, axis=1)
    dx_std = np.std(dx, axis=1)
    dx_abs_mean = np.mean(np.abs(dx), axis=1)

    # Signed third-order difference asymmetry (captures time direction & nonlinear bursts)
    dx_norm = dx / (dx_std[:, None, :] + 1e-8)
    dx_skew = np.clip(np.mean(dx_norm**3, axis=1), -10.0, 10.0)

    acf1 = _per_window_acf1(x)
    spec_ratio = _spectral_low_high_log_ratio(x)

    # Window-level constant-collapse indicator
    zero_var_frac = np.mean(ch_std < 1e-8, axis=1, keepdims=True)
    cross_corr_feats = _window_offdiag_corr_features(x)

    mat = np.concatenate(
        [
            ch_mean,
            ch_std,
            dx_mean,
            dx_std,
            dx_abs_mean,
            dx_skew,
            acf1,
            spec_ratio,
            zero_var_frac,
            cross_corr_feats,
        ],
        axis=1,
    )
    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)


def compute_discriminative(
    real_test: np.ndarray, syn: np.ndarray, seed: int = 42
) -> dict[str, Any]:
    """5-fold StratifiedKFold order-sensitive discriminator reporting TRUE sample SD (ddof=1)."""
    rng = np.random.default_rng(seed)
    n_pair = min(len(real_test), len(syn))
    if n_pair < 10:
        raise ValueError(f"Need at least 10 windows per class for 5-fold discriminative eval, got {n_pair}")

    r_idx = rng.choice(len(real_test), size=n_pair, replace=False) if len(real_test) > n_pair else np.arange(n_pair)
    s_idx = rng.choice(len(syn), size=n_pair, replace=False) if len(syn) > n_pair else np.arange(n_pair)

    f_real = extract_order_sensitive_window_features(real_test[r_idx])
    f_syn = extract_order_sensitive_window_features(syn[s_idx])

    x_all = np.vstack([f_real, f_syn])
    y_all = np.concatenate([np.zeros(n_pair, dtype=int), np.ones(n_pair, dtype=int)])

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs: list[float] = []
    accs: list[float] = []
    abs_devs: list[float] = []

    max_features = "sqrt" if x_all.shape[1] > 80 else None
    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(x_all, y_all)):
        scaler = StandardScaler().fit(x_all[tr_idx])
        x_tr = scaler.transform(x_all[tr_idx])
        x_te = scaler.transform(x_all[te_idx])
        clf = GradientBoostingClassifier(
            n_estimators=80,
            max_depth=3,
            max_features=max_features,
            random_state=seed + fold_i,
        )
        clf.fit(x_tr, y_all[tr_idx])
        prob = clf.predict_proba(x_te)[:, 1]
        auc = float(roc_auc_score(y_all[te_idx], prob))
        acc = float(np.mean((prob >= 0.5).astype(int) == y_all[te_idx]))
        aucs.append(auc)
        accs.append(acc)
        abs_devs.append(abs(acc - 0.5))

    return {
        "n_folds": n_splits,
        "n_real_used": int(n_pair),
        "n_syn_used": int(n_pair),
        "feature_dim": int(x_all.shape[1]),
        "roc_auc": float(np.mean(aucs)),
        "roc_auc_sd": float(np.std(aucs, ddof=1)),
        "accuracy": float(np.mean(accs)),
        "accuracy_sd": float(np.std(accs, ddof=1)),
        "abs_acc_minus_50": float(np.mean(abs_devs)),
        "abs_acc_minus_50_sd": float(np.std(abs_devs, ddof=1)),
        "fold_roc_aucs": [round(v, 6) for v in aucs],
        "fold_accuracies": [round(v, 6) for v in accs],
        "uncertainty_definition": "sample_sd_ddof1_across_5_stratified_folds (NOT 95% Student-t CI)",
        "student_t_ci_bug_disabled": True,
    }


def _build_causal_xy(
    arr: np.ndarray, lag_k: int, max_rows: int = 12000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Construct causal next-step pairs X=(M, lag_k*D) -> Y=(M, D) across all steps t >= lag_k."""
    n_win, w_len, dim = arr.shape
    n_steps = w_len - lag_k
    total_rows = n_win * n_steps

    # Vectorized construction via sliding view along time axis
    x_blocks = [arr[:, t : t + lag_k, :].reshape(n_win, lag_k * dim) for t in range(n_steps)]
    y_blocks = [arr[:, t + lag_k, :] for t in range(n_steps)]
    x_mat = np.concatenate(x_blocks, axis=0).astype(np.float64)
    y_mat = np.concatenate(y_blocks, axis=0).astype(np.float64)

    if total_rows > max_rows:
        rng = np.random.default_rng(seed)
        sel = rng.choice(total_rows, size=max_rows, replace=False)
        x_mat = x_mat[sel]
        y_mat = y_mat[sel]
    return x_mat, y_mat


def compute_predictive_all_features(
    real_train: np.ndarray,
    real_test: np.ndarray,
    syn: np.ndarray,
    feature_names: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Causal next-step Ridge regressor across ALL continuous channels (TSTR vs TRTR on real_test)."""
    w_len = real_test.shape[1]
    lag_k = min(5, max(1, w_len - 1))

    x_tr, y_tr = _build_causal_xy(real_train, lag_k=lag_k, seed=seed)
    x_sy, y_sy = _build_causal_xy(syn, lag_k=lag_k, seed=seed + 1)
    x_te, y_te = _build_causal_xy(real_test, lag_k=lag_k, seed=seed + 2)

    # Fit TRTR strictly on real_train (suppress Apple Accelerate spurious matmul FP flags; verify finiteness below)
    sc_tr = StandardScaler().fit(x_tr)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        reg_tr = Ridge(alpha=1.0).fit(sc_tr.transform(x_tr), y_tr)
        pred_tr = reg_tr.predict(sc_tr.transform(x_te))

    # Fit TSTR strictly on synthetic
    sc_sy = StandardScaler().fit(x_sy)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        reg_sy = Ridge(alpha=1.0).fit(sc_sy.transform(x_sy), y_sy)
        pred_sy = reg_sy.predict(sc_sy.transform(x_te))

    if not (np.isfinite(pred_tr).all() and np.isfinite(pred_sy).all()):
        raise ValueError("Non-finite predictions encountered in predictive_all_features")

    trtr_per_ch = np.mean(np.abs(y_te - pred_tr), axis=0)
    tstr_per_ch = np.mean(np.abs(y_te - pred_sy), axis=0)

    trtr_mae = float(np.mean(trtr_per_ch))
    tstr_mae = float(np.mean(tstr_per_ch))
    last_col_name = feature_names[-1] if feature_names else f"col_{real_test.shape[2] - 1}"

    return {
        "regressor": f"Ridge(alpha=1.0, causal_lag_k={lag_k})",
        "causal_lag_k": int(lag_k),
        "n_eval_transitions": int(len(y_te)),
        "tstr_mae": tstr_mae,
        "trtr_mae": trtr_mae,
        "tstr_over_trtr": float(tstr_mae / max(trtr_mae, 1e-8)),
        "tstr_minus_trtr": float(tstr_mae - trtr_mae),
        "last_col_name": last_col_name,
        "last_col_mae": float(tstr_per_ch[-1]),
        "last_col_trtr_mae": float(trtr_per_ch[-1]),
        "per_channel_tstr_mae_median": float(np.median(tstr_per_ch)),
        "per_channel_trtr_mae_median": float(np.median(trtr_per_ch)),
    }


def _pooled_pearson_corr(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pooled (D, D) Pearson correlation matrix and boolean zero-variance mask."""
    flat = arr.reshape(-1, arr.shape[2]).astype(np.float64)
    xc = flat - np.mean(flat, axis=0, keepdims=True)
    sd = np.std(xc, axis=0)
    zero_var = sd < 1e-12
    dim = flat.shape[1]
    corr = np.full((dim, dim), np.nan, dtype=np.float64)
    valid = ~zero_var
    if np.sum(valid) >= 1:
        xn = xc[:, valid] / sd[valid][None, :]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            sub = np.clip((xn.T @ xn) / max(flat.shape[0], 1), -1.0, 1.0)
        v_idx = np.flatnonzero(valid)
        corr[np.ix_(v_idx, v_idx)] = sub
    return corr, zero_var


def compute_correlational_unbiased(
    real_test: np.ndarray, syn: np.ndarray
) -> dict[str, Any]:
    """Strictly off-diagonal Pearson correlation MAE normalized by D*(D-1)/2 (NOT / 10.)."""
    dim = real_test.shape[2]
    r_corr, r_zv = _pooled_pearson_corr(real_test)
    s_corr, s_zv = _pooled_pearson_corr(syn)

    if dim < 2:
        return {
            "off_diag_mae": 0.0,
            "normalization_divisor": 1,
            "zero_variance_channel_count": int(np.sum(s_zv)),
            "real_zero_variance_channel_count": int(np.sum(r_zv)),
            "hardcoded_div10_bug_disabled": True,
        }

    tri_i, tri_j = np.triu_indices(dim, k=1)
    n_pairs = len(tri_i)  # D * (D - 1) / 2
    r_off = r_corr[tri_i, tri_j]
    s_off = s_corr[tri_i, tri_j]

    diffs = np.empty(n_pairs, dtype=np.float64)
    undefined_syn_pairs = 0
    for k in range(n_pairs):
        r_ok = np.isfinite(r_off[k])
        s_ok = np.isfinite(s_off[k])
        if r_ok and s_ok:
            diffs[k] = abs(r_off[k] - s_off[k])
        elif r_ok and not s_ok:
            # Penalize collapsed zero-variance synthetic channel instead of imputing 0.0!
            diffs[k] = max(1.0, abs(r_off[k]))
            undefined_syn_pairs += 1
        elif not r_ok and not s_ok:
            diffs[k] = 0.0
        else:
            diffs[k] = abs(s_off[k])

    return {
        "off_diag_mae": float(np.sum(diffs) / n_pairs),
        "normalization_divisor": int(n_pairs),
        "zero_variance_channel_count": int(np.sum(s_zv)),
        "real_zero_variance_channel_count": int(np.sum(r_zv)),
        "collapsed_undefined_pair_count": int(undefined_syn_pairs),
        "hardcoded_div10_bug_disabled": True,
    }


def _normalized_mean_psd(arr: np.ndarray) -> np.ndarray:
    """Normalized average non-DC power spectral density per channel, shape (F, D)."""
    xc = arr.astype(np.float64) - np.mean(arr.astype(np.float64), axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(xc, axis=1)) ** 2  # (N, F_all, D)
    ac_mean = np.mean(power[:, 1:, :], axis=0)  # (F, D)
    totals = np.sum(ac_mean, axis=0, keepdims=True)
    psd = np.zeros_like(ac_mean)
    valid = totals[0] > 1e-12
    psd[:, valid] = ac_mean[:, valid] / totals[:, valid]
    return psd


def compute_distributional(
    real_test: np.ndarray, syn: np.ndarray
) -> dict[str, float]:
    """Deterministic full-sample marginal W1, first-diff W1, ACF-1 MAE, and spectral L1 error."""
    r = real_test.astype(np.float64)
    s = syn.astype(np.float64)
    dim = r.shape[2]

    r_dx = np.diff(r, axis=1)
    s_dx = np.diff(s, axis=1)

    marg_w1 = []
    diff_w1 = []
    for d in range(dim):
        rv = r[:, :, d].ravel()
        sv = s[:, :, d].ravel()
        sd_v = max(float(np.std(rv)), 1e-8)
        marg_w1.append(float(wasserstein_distance(rv / sd_v, sv / sd_v)))

        rd = r_dx[:, :, d].ravel()
        sd = s_dx[:, :, d].ravel()
        sd_d = max(float(np.std(rd)), 1e-8)
        diff_w1.append(float(wasserstein_distance(rd / sd_d, sd / sd_d)))

    r_acf1 = np.mean(_per_window_acf1(r), axis=0)
    s_acf1 = np.mean(_per_window_acf1(s), axis=0)
    acf1_mae = float(np.mean(np.abs(r_acf1 - s_acf1)))

    r_psd = _normalized_mean_psd(r)
    s_psd = _normalized_mean_psd(s)
    spectral_l1_err = float(np.mean(np.sum(np.abs(r_psd - s_psd), axis=0)))

    return {
        "marginal_w1_norm": float(np.mean(marg_w1)),
        "first_diff_w1_norm": float(np.mean(diff_w1)),
        "acf1_mae": acf1_mae,
        "spectral_l1_err": spectral_l1_err,
    }


def _time_odd_asymmetry_signature(arr: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute strictly odd-under-time-reversal signature vector u(X) such that u(X[:, ::-1, :]) == -u(X).

    Combines:
      1. Normalized signed drift: mean(dx) / (std(dx) + 1e-8)
      2. Third-order lag-1 difference skewness: mean((dx / (std(dx) + 1e-8))^3)
      3. Antisymmetric lag-1 lead-lag cross-correlation matrix: A[i,j] = C1[i,j] - C1[j,i] (i < j)
    """
    x = arr.astype(np.float64)
    dim = x.shape[2]
    dx = np.diff(x, axis=1).reshape(-1, dim)
    dx_sd = np.std(dx, axis=0)
    dx_valid = dx_sd > 1e-12

    v_drift = np.zeros(dim, dtype=np.float64)
    v_skew = np.zeros(dim, dtype=np.float64)
    if np.any(dx_valid):
        dn = dx[:, dx_valid] / dx_sd[dx_valid][None, :]
        v_drift[dx_valid] = np.mean(dn, axis=0)
        # Signed third moment compressed gently via tanh to prevent single outlier domination while staying odd
        v_skew[dx_valid] = np.tanh(0.25 * np.mean(dn**3, axis=0))

    # Antisymmetric lag-1 cross-correlation A[i,j] = corr(x_{t}, x_{t+1}) - corr(x_{t+1}, x_{t})
    if dim >= 2:
        x0 = x[:, :-1, :].reshape(-1, dim)
        x1 = x[:, 1:, :].reshape(-1, dim)
        x0c = x0 - np.mean(x0, axis=0, keepdims=True)
        x1c = x1 - np.mean(x1, axis=0, keepdims=True)
        sd0 = np.std(x0c, axis=0)
        sd1 = np.std(x1c, axis=0)
        valid = (sd0 > 1e-12) & (sd1 > 1e-12)
        c1 = np.zeros((dim, dim), dtype=np.float64)
        if np.sum(valid) >= 2:
            n0 = x0c[:, valid] / sd0[valid][None, :]
            n1 = x1c[:, valid] / sd1[valid][None, :]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                sub = np.clip((n0.T @ n1) / max(len(x0), 1), -1.0, 1.0)
            v_idx = np.flatnonzero(valid)
            c1[np.ix_(v_idx, v_idx)] = sub
        asym = c1 - c1.T
        tri_i, tri_j = np.triu_indices(dim, k=1)
        v_leadlag = asym[tri_i, tri_j]
    else:
        v_leadlag = np.zeros(1, dtype=np.float64)

    # Weight blocks evenly by dimension so drift, skewness, and lead-lag all contribute cleanly
    u = np.concatenate(
        [
            v_drift / np.sqrt(max(dim, 1)),
            v_skew / np.sqrt(max(dim, 1)),
            2.0 * v_leadlag / np.sqrt(max(len(v_leadlag), 1)),
        ]
    )
    return u, {"drift": v_drift, "skew": v_skew, "leadlag": v_leadlag}


def compute_integrity_guards(
    real_test: np.ndarray,
    syn: np.ndarray,
    manifest: dict[str, Any],
    correlational: dict[str, Any],
) -> dict[str, Any]:
    """Integrity checks including time-reversal detection via odd-parity lag-1 asymmetry."""
    shape_match = bool(syn.ndim == 3 and syn.shape[1:] == real_test.shape[1:])
    finite_all = bool(np.isfinite(real_test).all() and np.isfinite(syn).all())
    chrono_flag = bool(manifest.get("chronological_order_verified", False))

    u_real, _ = _time_odd_asymmetry_signature(real_test)
    u_syn, _ = _time_odd_asymmetry_signature(syn)
    r_norm = float(np.linalg.norm(u_real))
    s_norm = float(np.linalg.norm(u_syn))

    if r_norm > 1e-8 and s_norm > 1e-8:
        cos_sim = float(np.dot(u_real, u_syn) / (r_norm * s_norm))
    else:
        cos_sim = 0.0

    # Alert when real and synthetic both carry comparable-magnitude temporal asymmetry with inverted sign
    reverse_time_alert = bool(
        r_norm > 0.02 and s_norm > max(0.02, 0.35 * r_norm) and cos_sim < -0.50
    )
    constant_collapse_alert = bool(
        correlational["zero_variance_channel_count"] > correlational["real_zero_variance_channel_count"]
    )

    return {
        "shape_match": shape_match,
        "real_test_shape": list(real_test.shape),
        "syn_shape": list(syn.shape),
        "finite_all": finite_all,
        "chronological_order_flag": chrono_flag,
        "cross_subject_seam_count": int(manifest.get("cross_subject_seam_count", -1)),
        "reverse_time_alert": reverse_time_alert,
        "reverse_time_direction_cosine": round(cos_sim, 6),
        "reverse_time_real_asym_norm": round(r_norm, 6),
        "reverse_time_syn_asym_norm": round(s_norm, 6),
        "constant_collapse_alert": constant_collapse_alert,
    }


def evaluate_synthetic(
    prepared_dir: Path, syn_npy: Path, seed: int = 42
) -> dict[str, Any]:
    manifest = json.loads((prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    real_train = np.asarray(np.load(prepared_dir / "train.npy"), dtype=np.float64)
    real_test = np.asarray(np.load(prepared_dir / "test.npy"), dtype=np.float64)
    syn_raw = np.asarray(np.load(syn_npy), dtype=np.float64)

    shape_match = bool(syn_raw.ndim == 3 and syn_raw.shape[1:] == real_test.shape[1:])
    if not shape_match:
        return {
            "pipeline_id": "P01_uncond_ts_w24",
            "dataset": manifest["dataset"],
            "track": manifest["track"],
            "window_len": int(manifest["window_len"]),
            "integrity_guards": {
                "shape_match": False,
                "real_test_shape": list(real_test.shape),
                "syn_shape": list(syn_raw.shape),
                "finite_all": bool(np.isfinite(syn_raw).all() and np.isfinite(real_test).all()),
                "chronological_order_flag": bool(manifest.get("chronological_order_verified", False)),
                "reverse_time_alert": False,
            },
            "error": f"Shape mismatch: expected (*, {real_test.shape[1]}, {real_test.shape[2]}), got {syn_raw.shape}",
        }

    finite_all = bool(np.isfinite(syn_raw).all() and np.isfinite(real_test).all())
    syn = np.nan_to_num(syn_raw, nan=0.0, posinf=0.0, neginf=0.0)
    feature_names = list(manifest.get("feature_names", [f"f_{i}" for i in range(real_test.shape[2])]))

    disc = compute_discriminative(real_test, syn, seed=seed)
    pred = compute_predictive_all_features(real_train, real_test, syn, feature_names, seed=seed)
    corr = compute_correlational_unbiased(real_test, syn)
    dist = compute_distributional(real_test, syn)
    guards = compute_integrity_guards(real_test, syn_raw if finite_all else syn, manifest, corr)
    guards["finite_all"] = finite_all

    return {
        "pipeline_id": "P01_uncond_ts_w24",
        "dataset": manifest["dataset"],
        "track": manifest["track"],
        "split_topology": manifest["split_topology"],
        "window_len": int(manifest["window_len"]),
        "num_features": int(real_test.shape[2]),
        "seed": int(seed),
        "discriminative": disc,
        "predictive_all_features": pred,
        "correlational_unbiased": corr,
        "distributional": dist,
        "integrity_guards": guards,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Canonical evaluator for P01_uncond_ts_w24.")
    parser.add_argument("--prepared-dir", type=Path, required=True, help="Prepared dataset directory containing train.npy, test.npy, manifest.json.")
    parser.add_argument("--syn-npy", type=Path, required=True, help="Path to synthetic windows .npy of shape (B, W, D).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic evaluation seed.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON evaluation receipt.")
    args = parser.parse_args()

    receipt = evaluate_synthetic(args.prepared_dir, args.syn_npy, seed=args.seed)
    text = json.dumps(receipt, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if receipt["integrity_guards"]["shape_match"] else 1


if __name__ == "__main__":
    sys.exit(main())
