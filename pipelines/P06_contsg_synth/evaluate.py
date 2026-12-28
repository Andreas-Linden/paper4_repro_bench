#!/usr/bin/env python3
"""Canonical dual-mode evaluator for P06_contsg_synth (ConTSG-Bench Synth-U & Synth-M).

Computes BOTH:
  1. `clean_canonical`: Fixes upstream ConTSG-Bench evaluation bugs discovered in Stage 2-3:
     - Evaluates distributional metrics (ACD, SD, KD, MDD) on ALL K individual samples rather
       than collapsing to the pointwise median (`contsg/eval/evaluator.py:43,736`).
     - Uses test-set reference statistics consistently (not train-set for SD/KD/MDD vs test for ACD).
     - Computes true best-of-K Euclidean & DTW distance (`min_k d(y_i, y_hat_{i,k})`) as written
       in Paper Eq. 17 rather than DTW on the pointwise median (`contsg/eval/metrics/basic.py:92`).
     - Computes exact empirical CRPS across K draws.
     - Computes L2-normalized cosine similarity when CTTP embeddings are supplied (fixing the
       unnormalized dot-product bug in `contsg/eval/metrics/specialized.py:65`).
  2. `upstream_matched_median_collapse`: Reproduces ConTSG-Bench's pointwise-median aggregation
     (`median(dim=0)`, L1 ACD over lags 0..50, unnormalized CTTP dot product) for apples-to-apples
     auditing against published Tables 22-23.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kurtosis, skew


def dtw_distance_1d_or_nd(a: np.ndarray, b: np.ndarray) -> float:
    """Exact multivariate Euclidean DTW between (L, F) sequences (pure numpy, no external deps)."""
    la, lb = a.shape[0], b.shape[0]
    # Pairwise Euclidean step cost matrix (la, lb)
    diff = a[:, None, :] - b[None, :, :]
    cost = np.sqrt(np.sum(diff * diff, axis=-1))
    dp = np.full((la + 1, lb + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, la + 1):
        c_row = cost[i - 1]
        for j in range(1, lb + 1):
            dp[i, j] = c_row[j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[la, lb])


def acf_batch(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute per-channel average autocorrelation for lags 0..max_lag on (N, L, F)."""
    n, seq_len, channels = x.shape
    max_lag = min(max_lag, seq_len - 1)
    xc = x - x.mean(axis=1, keepdims=True)
    var = np.mean(xc * xc, axis=1, keepdims=True).clip(min=1e-12)
    acfs = np.zeros((max_lag + 1, channels), dtype=np.float64)
    for lag in range(max_lag + 1):
        if lag == 0:
            acfs[lag] = 1.0
        else:
            cov = np.mean(xc[:, :-lag, :] * xc[:, lag:, :], axis=1)
            acfs[lag] = np.mean(cov / var[:, 0, :], axis=0)
    return acfs


def mdd_metric(real: np.ndarray, gen: np.ndarray, n_bins: int = 20) -> float:
    """Marginal Distribution Difference (L1 histogram difference per time step & channel)."""
    _, seq_len, channels = real.shape
    diffs = []
    for c in range(channels):
        lo = float(np.min(real[:, :, c]))
        hi = float(np.max(real[:, :, c]))
        if hi <= lo:
            continue
        edges = np.linspace(lo, hi, n_bins + 1)
        for t in range(seq_len):
            hr, _ = np.histogram(real[:, t, c], bins=edges, density=False)
            hg, _ = np.histogram(gen[:, t, c], bins=edges, density=False)
            pr = hr / max(hr.sum(), 1)
            pg = hg / max(hg.sum(), 1)
            diffs.append(float(np.mean(np.abs(pr - pg))))
    return float(np.mean(diffs)) if diffs else 0.0


def sd_kd_metrics(real: np.ndarray, gen: np.ndarray) -> tuple[float, float]:
    """Skewness Difference (SD) and Kurtosis Difference (KD) averaged over channels."""
    channels = real.shape[2]
    sd_vals, kd_vals = [], []
    for c in range(channels):
        r_flat = real[:, :, c].reshape(-1)
        g_flat = gen[:, :, c].reshape(-1)
        sd_vals.append(abs(float(skew(r_flat)) - float(skew(g_flat))))
        kd_vals.append(abs(float(kurtosis(r_flat, fisher=True)) - float(kurtosis(g_flat, fisher=True))))
    return float(np.mean(sd_vals)), float(np.mean(kd_vals))


def empirical_crps(real: np.ndarray, samples: np.ndarray) -> float:
    """Exact empirical CRPS for samples shaped (K, N, L, F) vs real (N, L, F)."""
    # CRPS(F_hat, y) = E|X - y| - 0.5 * E|X - X'|
    k = samples.shape[0]
    term1 = np.mean(np.abs(samples - real[None, ...]), axis=0)
    # Pairwise spread across K draws
    pairwise = np.abs(samples[:, None, ...] - samples[None, :, ...])
    term2 = 0.5 * np.mean(pairwise, axis=(0, 1)) if k > 1 else np.zeros_like(term1)
    return float(np.mean(term1 - term2))


def evaluate_bank(
    real_test: np.ndarray,
    gen_samples: np.ndarray,
    max_dtw_samples: int = 64,
    ts_gen_emb: np.ndarray | None = None,
    cap_emb: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate generated bank (K, N, L, F) against real_test (N, L, F)."""
    if real_test.ndim != 3:
        raise ValueError(f"real_test must be (N, L, F), got {real_test.shape}")
    if gen_samples.ndim == 3:
        gen_samples = gen_samples[None, ...]
    if gen_samples.ndim != 4 or gen_samples.shape[1:] != real_test.shape:
        raise ValueError(f"gen_samples must be (K, N, L, F) matching {real_test.shape}, got {gen_samples.shape}")
    if not np.isfinite(gen_samples).all():
        raise ValueError("gen_samples contains NaN/Inf (explicit failure; never silently clamped)")

    k_draws, n_samples, seq_len, channels = gen_samples.shape

    # --- 1. Clean canonical metrics (per-sample pooled across all K draws, test-set ref) ---
    gen_pooled = gen_samples.reshape(k_draws * n_samples, seq_len, channels)
    acf_real = acf_batch(real_test, max_lag=50)
    acf_pooled = acf_batch(gen_pooled, max_lag=50)
    clean_acd_l2 = float(np.sqrt(np.mean((acf_real[1:] - acf_pooled[1:]) ** 2)))
    clean_sd, clean_kd = sd_kd_metrics(real_test, gen_pooled)
    clean_mdd = mdd_metric(real_test, gen_pooled)
    clean_crps = empirical_crps(real_test, gen_samples)

    # Best-of-K ED and best-of-K DTW (Paper Eq. 17)
    ed_all = np.sqrt(np.sum((gen_samples - real_test[None, ...]) ** 2, axis=(2, 3)))  # (K, N)
    clean_best_of_k_ed = float(np.mean(np.min(ed_all, axis=0)))

    n_dtw = min(n_samples, max_dtw_samples)
    best_dtws = []
    for i in range(n_dtw):
        best_dtws.append(min(dtw_distance_1d_or_nd(real_test[i], gen_samples[k, i]) for k in range(k_draws)))
    clean_best_of_k_dtw = float(np.mean(best_dtws))

    # --- 2. Upstream-matched median-collapse diagnostics (contsg/eval/evaluator.py:43,736) ---
    gen_median = np.median(gen_samples, axis=0)  # (N, L, F)
    acf_med = acf_batch(gen_median, max_lag=50)
    upstream_acd_l1 = float(np.mean(np.abs(acf_real - acf_med)))
    upstream_sd, upstream_kd = sd_kd_metrics(real_test, gen_median)
    upstream_mdd = mdd_metric(real_test, gen_median)
    upstream_ed = float(np.mean(np.sqrt(np.sum((gen_median - real_test) ** 2, axis=(1, 2)))))
    denom = float(np.sum(np.abs(real_test)))
    upstream_wape = float(np.sum(np.abs(gen_median - real_test)) / max(denom, 1e-12))
    upstream_dtw = float(np.mean([dtw_distance_1d_or_nd(real_test[i], gen_median[i]) for i in range(n_dtw)]))

    result: dict[str, Any] = {
        "pipeline_id": "P06_contsg_synth",
        "shapes": {
            "real_test": list(real_test.shape),
            "gen_samples": list(gen_samples.shape),
            "dtw_evaluated_samples": n_dtw,
        },
        "clean_canonical": {
            "acd_l2_lags_1_50": clean_acd_l2,
            "sd": clean_sd,
            "kd": clean_kd,
            "mdd_test_ref": clean_mdd,
            "empirical_crps": clean_crps,
            "best_of_k_ed": clean_best_of_k_ed,
            "best_of_k_dtw": clean_best_of_k_dtw,
        },
        "upstream_matched_median_collapse": {
            "acd_l1_lags_0_50": upstream_acd_l1,
            "sd": upstream_sd,
            "kd": upstream_kd,
            "mdd": upstream_mdd,
            "ed": upstream_ed,
            "wape": upstream_wape,
            "dtw_on_median": upstream_dtw,
        },
    }

    if ts_gen_emb is not None and cap_emb is not None:
        if ts_gen_emb.shape != cap_emb.shape:
            raise ValueError(f"Embedding shape mismatch: {ts_gen_emb.shape} vs {cap_emb.shape}")
        # Upstream unnormalized inner product (specialized.py:65)
        raw_dot = float(np.mean(np.sum(ts_gen_emb * cap_emb, axis=1)))
        # Clean L2-normalized cosine similarity (Paper Eq. 13)
        ts_norm = ts_gen_emb / np.linalg.norm(ts_gen_emb, axis=1, keepdims=True).clip(min=1e-12)
        cap_norm = cap_emb / np.linalg.norm(cap_emb, axis=1, keepdims=True).clip(min=1e-12)
        cos_sim = float(np.mean(np.sum(ts_norm * cap_norm, axis=1)))
        result["clean_canonical"]["cttp_l2_cosine"] = cos_sim
        result["upstream_matched_median_collapse"]["cttp_unnormalized_dot"] = raw_dot

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Canonical dual-mode evaluator for P06_contsg_synth.")
    parser.add_argument("--real-test", type=Path, required=True, help="Path to test_ts.npy (N, L, F)")
    parser.add_argument("--gen-samples", type=Path, required=True, help="Path to generated samples .npy (K, N, L, F) or (N, L, F)")
    parser.add_argument("--ts-gen-emb", type=Path, default=None, help="Optional CTTP generated TS embeddings (N, d)")
    parser.add_argument("--cap-emb", type=Path, default=None, help="Optional CTTP caption/condition embeddings (N, d)")
    parser.add_argument("--max-dtw-samples", type=int, default=64)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    real_test = np.load(args.real_test)
    gen_samples = np.load(args.gen_samples)
    ts_emb = np.load(args.ts_gen_emb) if args.ts_gen_emb else None
    cap_emb = np.load(args.cap_emb) if args.cap_emb else None

    receipt = evaluate_bank(
        real_test=real_test,
        gen_samples=gen_samples,
        max_dtw_samples=args.max_dtw_samples,
        ts_gen_emb=ts_emb,
        cap_emb=cap_emb,
    )
    text = json.dumps(receipt, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
