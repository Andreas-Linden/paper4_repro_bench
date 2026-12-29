#!/usr/bin/env python3
"""Repaired canonical evaluator for P02_entity_mixed_holdout (Rossmann / Airbnb / Berka).

Explicitly fixes all upstream bugs found in TabDiT (`06_tabdit`) & Seq2Synth (`01_seq2synth`):
  1. `MLD-TS`: Explicit entity-ID alignment (eliminates TabDiT's lexicographic tsfresh label
     scrambling) + order-sensitive temporal features (lag-1 ACF, first-diff mean/std, linear
     trend slope, sign-change rate) replacing order-blind MinimalFCParameters().
  2. `LD-SR`: Entity-grouped 3-fold GroupKFold (zero same-entity leakage across folds), strictly
     in-fold preprocessing, reporting BOTH LogisticRegression AND RandomForest separately.
  3. `MLE-TS`: Single shared encoder fitted on real train, evaluating all synthetic entities
     (zero 20% synthetic discard), TSTR vs TRTR ROC AUC on test entities.
  4. Dynamic F/T/A/1-D1 metrics computed strictly on time-varying child columns (never static
     parent columns), plus timestamp monotonicity, key-uniqueness, and Rossmann Sunday persistence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler


def extract_order_sensitive_entity_features(
    child_df: pd.DataFrame, cont_cols: list[str], cat_cols: list[str], time_col: str
) -> pd.DataFrame:
    """Per-entity order-sensitive summary features (strictly indexed by entity_id)."""
    records = []
    for eid, grp in child_df.groupby("entity_id", sort=False):
        # Preserve row order as emitted by the generator to catch temporal order errors!
        rec: dict[str, Any] = {"entity_id": eid, "seq_len": float(len(grp))}
        steps = grp[time_col].to_numpy(dtype=np.float64)
        if len(steps) > 1:
            diffs_t = np.diff(steps)
            rec["time_mono_frac"] = float(np.mean(diffs_t >= 0))
            rec["time_step_std"] = float(np.std(diffs_t))
        else:
            rec["time_mono_frac"] = 1.0
            rec["time_step_std"] = 0.0

        for col in cont_cols:
            x = grp[col].to_numpy(dtype=np.float64)
            rec[f"{col}__mean"] = float(np.mean(x))
            rec[f"{col}__std"] = float(np.std(x))
            if len(x) > 1:
                dx = np.diff(x)
                rec[f"{col}__diff_mean"] = float(np.mean(dx))
                rec[f"{col}__diff_abs_mean"] = float(np.mean(np.abs(dx)))
                rec[f"{col}__diff_std"] = float(np.std(dx))
                # Lag-1 autocorrelation (strictly order-sensitive!)
                xc = x - np.mean(x)
                var = float(np.mean(xc * xc))
                rec[f"{col}__acf1"] = float(np.mean(xc[:-1] * xc[1:]) / var) if var > 1e-12 else 0.0
                # Linear trend slope
                t_idx = np.arange(len(x), dtype=np.float64)
                t_idx -= t_idx.mean()
                denom = float(np.sum(t_idx * t_idx))
                rec[f"{col}__slope"] = float(np.sum(t_idx * xc) / denom) if denom > 0 else 0.0
            else:
                rec[f"{col}__diff_mean"] = 0.0
                rec[f"{col}__diff_abs_mean"] = 0.0
                rec[f"{col}__diff_std"] = 0.0
                rec[f"{col}__acf1"] = 0.0
                rec[f"{col}__slope"] = 0.0

        for col in cat_cols:
            c = grp[col].to_numpy(dtype=np.float64)
            rec[f"{col}__mean"] = float(np.mean(c))
            rec[f"{col}__change_rate"] = float(np.mean(c[1:] != c[:-1])) if len(c) > 1 else 0.0
        records.append(rec)
    return pd.DataFrame(records).set_index("entity_id")


def compute_mld_ts(
    real_child: pd.DataFrame,
    syn_child: pd.DataFrame,
    cont_cols: list[str],
    cat_cols: list[str],
    time_col: str,
    seed: int = 42,
) -> dict[str, float]:
    """Repaired MLD-TS: explicit entity alignment (zero label scrambling) + order-sensitive features."""
    f_real = extract_order_sensitive_entity_features(real_child, cont_cols, cat_cols, time_col)
    f_syn = extract_order_sensitive_entity_features(syn_child, cont_cols, cat_cols, time_col)

    # Disambiguate entity IDs cleanly while aligning y explicitly to X rows
    x_df = pd.concat([f_real.reset_index(drop=True), f_syn.reset_index(drop=True)], axis=0, ignore_index=True)
    y = np.concatenate([np.zeros(len(f_real), dtype=int), np.ones(len(f_syn), dtype=int)])
    x_mat = np.nan_to_num(x_df.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    n_splits = min(5, int(np.min(np.bincount(y))))
    skf = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=seed)
    aucs, accs = [], []
    for tr_idx, te_idx in skf.split(x_mat, y):
        clf = GradientBoostingClassifier(random_state=seed, max_depth=3, n_estimators=80)
        clf.fit(x_mat[tr_idx], y[tr_idx])
        prob = clf.predict_proba(x_mat[te_idx])[:, 1]
        aucs.append(float(roc_auc_score(y[te_idx], prob)))
        accs.append(float(np.mean((prob >= 0.5).astype(int) == y[te_idx])))
    return {
        "mld_ts_roc_auc": float(np.mean(aucs)),
        "mld_ts_accuracy": float(np.mean(accs)),
        "mld_ts_abs_acc_minus_50": float(abs(np.mean(accs) - 0.5)),
    }


def compute_grouped_ld_sr(
    real_child: pd.DataFrame,
    syn_child: pd.DataFrame,
    cont_cols: list[str],
    cat_cols: list[str],
    seed: int = 42,
) -> dict[str, float]:
    """Repaired 3-fold entity-grouped LD-SR reporting LogisticRegression & RandomForest separately."""
    feat_cols = cont_cols + cat_cols
    r_sub = real_child[["entity_id"] + feat_cols].copy()
    s_sub = syn_child[["entity_id"] + feat_cols].copy()
    r_sub["_group"] = "R_" + r_sub["entity_id"].astype(str)
    s_sub["_group"] = "S_" + s_sub["entity_id"].astype(str)
    r_sub["_y"] = 0
    s_sub["_y"] = 1

    comb = pd.concat([r_sub, s_sub], axis=0, ignore_index=True)
    x_raw = np.nan_to_num(comb[feat_cols].to_numpy(dtype=np.float64), nan=0.0)
    y = comb["_y"].to_numpy(dtype=int)
    groups = comb["_group"].to_numpy()

    gkf = GroupKFold(n_splits=3)
    lr_aucs, rf_aucs = [], []
    for tr_idx, te_idx in gkf.split(x_raw, y, groups):
        if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[te_idx])) < 2:
            continue
        scaler = StandardScaler().fit(x_raw[tr_idx])
        x_tr = scaler.transform(x_raw[tr_idx])
        x_te = scaler.transform(x_raw[te_idx])

        lr = LogisticRegression(max_iter=500, random_state=seed).fit(x_tr, y[tr_idx])
        lr_aucs.append(float(roc_auc_score(y[te_idx], lr.predict_proba(x_te)[:, 1])))

        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed).fit(x_raw[tr_idx], y[tr_idx])
        rf_aucs.append(float(roc_auc_score(y[te_idx], rf.predict_proba(x_raw[te_idx])[:, 1])))

    def sdv_ld(auc_val: float) -> float:
        return float(1.0 - (2.0 * max(0.5, auc_val) - 1.0))

    mean_lr = float(np.mean(lr_aucs)) if lr_aucs else 0.5
    mean_rf = float(np.mean(rf_aucs)) if rf_aucs else 0.5
    return {
        "ld_sr_lr_auc": mean_lr,
        "ld_sr_lr_score": sdv_ld(mean_lr),
        "ld_sr_rf_auc": mean_rf,
        "ld_sr_rf_score": sdv_ld(mean_rf),
    }


def compute_dynamic_metrics(
    real_child: pd.DataFrame,
    syn_child: pd.DataFrame,
    cont_cols: list[str],
    time_col: str,
    dataset: str,
) -> dict[str, Any]:
    """Order-sensitive dynamic F/T/A/1-D1 strictly on time-varying child columns (zero static parent cols)."""
    f_r = extract_order_sensitive_entity_features(real_child, cont_cols, [], time_col)
    f_s = extract_order_sensitive_entity_features(syn_child, cont_cols, [], time_col)

    first_diff_w1 = []
    acf1_mae = []
    marginal_w1 = []
    for col in cont_cols:
        # Scale by real std so metrics are dimensionless across columns
        r_vals = real_child[col].to_numpy(dtype=np.float64)
        s_vals = syn_child[col].to_numpy(dtype=np.float64)
        sd = max(float(np.std(r_vals)), 1e-8)
        marginal_w1.append(float(wasserstein_distance(r_vals / sd, s_vals / sd)))
        first_diff_w1.append(
            float(wasserstein_distance(f_r[f"{col}__diff_abs_mean"] / sd, f_s[f"{col}__diff_abs_mean"] / sd))
        )
        acf1_mae.append(float(abs(f_r[f"{col}__acf1"].mean() - f_s[f"{col}__acf1"].mean())))

    # Timestamp monotonicity & uniqueness rate per entity
    def ts_integrity(df: pd.DataFrame) -> tuple[float, float]:
        mono_ok, uniq_ok = [], []
        for _, grp in df.groupby("entity_id", sort=False):
            t = grp[time_col].to_numpy(dtype=np.float64)
            mono_ok.append(1.0 if len(t) <= 1 or np.all(np.diff(t) >= 0) else 0.0)
            uniq_ok.append(1.0 if len(t) == len(np.unique(t)) else 0.0)
        return float(np.mean(mono_ok)), float(np.mean(uniq_ok))

    syn_mono, syn_uniq = ts_integrity(syn_child)
    out: dict[str, Any] = {
        "child_marginal_w1_norm": float(np.mean(marginal_w1)),
        "child_first_diff_w1_norm": float(np.mean(first_diff_w1)),
        "child_acf1_mae": float(np.mean(acf1_mae)),
        "seq_len_w1": float(wasserstein_distance(f_r["seq_len"], f_s["seq_len"])),
        "syn_timestamp_monotonicity_rate": syn_mono,
        "syn_timestamp_uniqueness_rate": syn_uniq,
    }
    if dataset == "rossmann" and "DayOfWeek" in syn_child.columns and "Open" in syn_child.columns:
        r_sun = float(real_child.loc[real_child["DayOfWeek"] == 7, "Open"].mean())
        s_sun = float(syn_child.loc[syn_child["DayOfWeek"] == 7, "Open"].mean())
        out["rossmann_sunday_open_rate_abs_err"] = abs(r_sun - s_sun)
    return out


def compute_mle_ts(
    train_parent: pd.DataFrame,
    train_child: pd.DataFrame,
    test_parent: pd.DataFrame,
    test_child: pd.DataFrame,
    syn_parent: pd.DataFrame,
    syn_child: pd.DataFrame,
    cont_cols: list[str],
    cat_cols: list[str],
    time_col: str,
    target_col: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Repaired MLE-TS: single shared feature matrix, zero 20% synthetic discard, TRTR vs TSTR AUC."""
    if target_col not in test_parent.columns or target_col not in syn_parent.columns:
        return {"skipped": True, "reason": f"target_col {target_col!r} absent"}

    def build_xy(p_df: pd.DataFrame, c_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        feats = extract_order_sensitive_entity_features(c_df, cont_cols, cat_cols, time_col)
        merged = p_df[["entity_id", target_col]].merge(feats, left_on="entity_id", right_index=True, how="inner")
        x = np.nan_to_num(merged.drop(columns=["entity_id", target_col]).to_numpy(dtype=np.float64), nan=0.0)
        y = merged[target_col].to_numpy(dtype=int)
        return x, y

    x_tr, y_tr = build_xy(train_parent, train_child)
    x_te, y_te = build_xy(test_parent, test_child)
    x_sy, y_sy = build_xy(syn_parent, syn_child)

    if len(np.unique(y_te)) < 2 or len(np.unique(y_tr)) < 2 or len(np.unique(y_sy)) < 2:
        return {"skipped": True, "reason": "single-class target"}

    clf_tr = GradientBoostingClassifier(random_state=seed, max_depth=3, n_estimators=80).fit(x_tr, y_tr)
    clf_sy = GradientBoostingClassifier(random_state=seed, max_depth=3, n_estimators=80).fit(x_sy, y_sy)
    trtr = float(roc_auc_score(y_te, clf_tr.predict_proba(x_te)[:, 1]))
    tstr = float(roc_auc_score(y_te, clf_sy.predict_proba(x_te)[:, 1]))
    return {
        "target_col": target_col,
        "trtr_roc_auc": trtr,
        "tstr_roc_auc": tstr,
        "tstr_over_trtr": float(tstr / max(trtr, 1e-8)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Repaired canonical evaluator for P02_entity_mixed_holdout.")
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--syn-parent", type=Path, required=True)
    parser.add_argument("--syn-child", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((args.prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    spec = manifest["schema"]
    tr_p = pd.read_csv(args.prepared_dir / "train_parent.csv")
    tr_c = pd.read_csv(args.prepared_dir / "train_child.csv")
    te_p = pd.read_csv(args.prepared_dir / "test_parent.csv")
    te_c = pd.read_csv(args.prepared_dir / "test_child.csv")
    sy_p = pd.read_csv(args.syn_parent)
    sy_c = pd.read_csv(args.syn_child)

    receipt = {
        "pipeline_id": "P02_entity_mixed_holdout",
        "dataset": manifest["dataset"],
        "split_topology": "ENTITY_HOLDOUT",
        "mld_ts_repaired": compute_mld_ts(te_c, sy_c, spec["cont_cols"], spec["cat_cols"], spec["time_col"], args.seed),
        "ld_sr_grouped": compute_grouped_ld_sr(te_c, sy_c, spec["cont_cols"], spec["cat_cols"], args.seed),
        "dynamic_child_only": compute_dynamic_metrics(te_c, sy_c, spec["cont_cols"], spec["time_col"], manifest["dataset"]),
        "mle_ts_repaired": compute_mle_ts(
            tr_p, tr_c, te_p, te_c, sy_p, sy_c, spec["cont_cols"], spec["cat_cols"], spec["time_col"], spec["target_col"], args.seed
        ),
    }
    text = json.dumps(receipt, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
