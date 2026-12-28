#!/usr/bin/env python3
"""
src/phase_a/03_importance_and_pruning.py

Phase A - Step 3: Unbiased OOF Feature Importance & Cluster-Aware Iterative Pruning
1. Out-of-Fold Permutation Importance (10-Fold Stratified CV):
   - Evaluated directly on raw validation folds (X_val_raw, y_val) wrapped around
     the fitted preprocessing + model Pipeline so categorical `industry` is scored
     as a single cohesive feature.
   - Scores both `roc_auc` and `f1_macro` (n_repeats=10) for RandomForest and XGBoost.
2. Out-of-Fold TreeSHAP (Diagnostic Verification):
   - Uses XGBoost native C++ Exact TreeSHAP (`pred_contribs=True`) on every validation
     fold (all 40,381 OOF rows) when standalone `shap` package is absent, or `shap.TreeExplainer`
     if installed. Aggregates OHE dummies back to `industry`.
3. Plots:
   - reports/figures/phase_a/shap_summary_beeswarm.png
   - reports/figures/phase_a/permutation_vs_mdi_comparison.png
4. Permutation-Guided, Cluster-Aware Iterative Pruning (38 -> 10 features):
   - Evaluates 10-Fold Stratified CV + Temporal Holdouts (2011->2012, 2012->2013)
   - Logs delta_cv_auc & delta_cv_f1 at every step; guards correlated clusters so
     high-value features (e.g. maint_compat_ipc alongside compat_diff/compat_ratio)
     are not blindly dropped if an alternative correlated drop preserves more signal.
   - Saves data/processed/phase_a/phase_a_pruning_results.csv and
     reports/figures/phase_a/phase_a_pruning_curve.png.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-phase-a")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


PHASE_A_CLEAN_FEATURES: List[str] = [
    # Lin 2015 (21 non-duplicate cols; originality_index_ipc & cited_half_life deduplicated)
    "maint_compat_ipc", "abandon_compat_ipc",
    "patent_scope_ipc", "patent_scope_uspc",
    "family_size_countries", "family_size_applications", "major_market_index",
    "num_backward_citations", "num_backward_citations_us", "science_linkage_index",
    "num_forward_citations_5y", "num_claims", "num_independent_claims", "approval_time",
    "generality_index_ipc", "maint_backward_citations", "cross_state_cooperation",
    "internal_seq_innovation", "forward_self_citation_rate_5y", "backward_self_citation_rate",
    "industry",
    # Lai 2026 (11 non-legacy cols; lai_log_duration replaced by lai_log_duration_clean)
    "lai_spnp", "lai_cd", "lai_readability_smog", "lai_readability_clindex",
    "lai_abstractness_economic", "lai_abstractness_idea", "lai_claim_length",
    "lai_originality_cpc", "lai_generality_cpc", "lai_tech_cycle_time", "lai_forward_citations",
    # Phase A clean & orthogonal features (6 cols)
    "lai_log_duration_clean", "compat_diff", "compat_ratio",
    "post_grant_log_duration_clean", "avg_words_per_claim", "num_backward_citations_foreign",
]


def setup_logger() -> logging.Logger:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logger = logging.getLogger("03_importance_and_pruning")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def balanced_undersample_indices(
    y_arr: np.ndarray, sampling_strategy: float = 1.0, random_state: int = 42
) -> np.ndarray:
    rng = np.random.RandomState(random_state)
    idx_0 = np.where(y_arr == 0)[0]
    idx_1 = np.where(y_arr == 1)[0]
    n_0, n_1 = len(idx_0), len(idx_1)
    if n_0 <= n_1:
        n_maj_keep = int(n_0 / sampling_strategy)
        idx_1_sub = rng.choice(idx_1, size=min(n_1, n_maj_keep), replace=False)
        return np.sort(np.concatenate([idx_0, idx_1_sub]))
    n_maj_keep = int(n_1 / sampling_strategy)
    idx_0_sub = rng.choice(idx_0, size=min(n_0, n_maj_keep), replace=False)
    return np.sort(np.concatenate([idx_0_sub, idx_1]))


def build_preprocessor(features: List[str]) -> Tuple[ColumnTransformer, List[str], List[str]]:
    cat_cols = [c for c in features if c == "industry"]
    num_cols = [c for c in features if c != "industry"]
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop"), num_cols, cat_cols


def compute_oof_permutation_and_shap(
    df_eval: pd.DataFrame,
    features: List[str],
    out_dir: Path,
    fig_dir: Path,
    mdi_path: Path,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=" * 75)
    logger.info(f"STEP 3A: 10-Fold OOF Permutation Importance & Exact TreeSHAP ({len(features)} features)")
    logger.info("=" * 75)

    X_raw = df_eval[features].copy()
    y_all = df_eval["label_year12"].astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    rf_auc_folds = []
    rf_f1_folds = []
    xgb_auc_folds = []
    xgb_f1_folds = []

    shap_oof_rows = []
    shap_oof_vals = []
    shap_feat_names = features  # aggregated back to raw feature level

    t0 = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_raw, y_all), start=1):
        X_tr_raw = X_raw.iloc[tr_idx]
        y_tr = y_all[tr_idx]
        X_va_raw = X_raw.iloc[va_idx]
        y_va = y_all[va_idx]

        rus_idx = balanced_undersample_indices(y_tr, 1.0, 42)
        X_tr_bal = X_tr_raw.iloc[rus_idx].reset_index(drop=True)
        y_tr_bal = y_tr[rus_idx]

        # 1. RandomForest Pipeline + OOF Permutation Importance
        pre_rf, num_cols, cat_cols = build_preprocessor(features)
        rf_pipe = Pipeline([
            ("prep", pre_rf),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ])
        rf_pipe.fit(X_tr_bal, y_tr_bal)
        rf_pipe.named_steps["clf"].n_jobs = 1
        perm_rf = permutation_importance(
            rf_pipe,
            X_va_raw,
            y_va,
            scoring={"roc_auc": "roc_auc", "f1_macro": "f1_macro"},
            n_repeats=10,
            random_state=42,
            n_jobs=-1,
        )
        rf_auc_folds.append(perm_rf["roc_auc"].importances_mean)
        rf_f1_folds.append(perm_rf["f1_macro"].importances_mean)

        # 2. XGBoost Pipeline + OOF Permutation Importance + Exact TreeSHAP
        pre_xgb, num_cols_x, cat_cols_x = build_preprocessor(features)
        xgb_pipe = Pipeline([
            ("prep", pre_xgb),
            ("clf", XGBClassifier(
                n_estimators=200, learning_rate=0.05, eval_metric="logloss",
                random_state=42, n_jobs=-1
            )),
        ])
        xgb_pipe.fit(X_tr_bal, y_tr_bal)
        xgb_pipe.named_steps["clf"].set_params(n_jobs=1)
        perm_xgb = permutation_importance(
            xgb_pipe,
            X_va_raw,
            y_va,
            scoring={"roc_auc": "roc_auc", "f1_macro": "f1_macro"},
            n_repeats=10,
            random_state=42,
            n_jobs=-1,
        )
        xgb_auc_folds.append(perm_xgb["roc_auc"].importances_mean)
        xgb_f1_folds.append(perm_xgb["f1_macro"].importances_mean)

        # Exact TreeSHAP on validation fold via XGBoost native C++ pred_contribs=True
        prep_fitted = xgb_pipe.named_steps["prep"]
        clf_fitted = xgb_pipe.named_steps["clf"]
        X_va_enc = prep_fitted.transform(X_va_raw)
        contribs = clf_fitted.get_booster().predict(xgb.DMatrix(X_va_enc), pred_contribs=True)
        # Last column is bias term
        shap_enc = contribs[:, :-1]

        # Collapse OHE dummies back to `industry` (sum signed SHAP across dummies)
        n_num = len(num_cols_x)
        shap_raw_fold = np.zeros((len(X_va_raw), len(features)), dtype=np.float64)
        col_to_idx = {f: i for i, f in enumerate(features)}
        for j, nc in enumerate(num_cols_x):
            shap_raw_fold[:, col_to_idx[nc]] = shap_enc[:, j]
        if cat_cols_x:
            shap_raw_fold[:, col_to_idx["industry"]] = shap_enc[:, n_num:].sum(axis=1)

        shap_oof_rows.append(X_va_raw)
        shap_oof_vals.append(shap_raw_fold)

        logger.info(f"Fold {fold:2d}/10 complete ({time.time() - t0:.1f}s elapsed)")

    # Aggregate Permutation Importance
    rf_auc_mat = np.vstack(rf_auc_folds)
    rf_f1_mat = np.vstack(rf_f1_folds)
    xgb_auc_mat = np.vstack(xgb_auc_folds)
    xgb_f1_mat = np.vstack(xgb_f1_folds)

    perm_df = pd.DataFrame({
        "feature": features,
        "rf_perm_auc_mean": rf_auc_mat.mean(axis=0),
        "rf_perm_auc_std": rf_auc_mat.std(axis=0),
        "rf_perm_f1_mean": rf_f1_mat.mean(axis=0),
        "rf_perm_f1_std": rf_f1_mat.std(axis=0),
        "xgb_perm_auc_mean": xgb_auc_mat.mean(axis=0),
        "xgb_perm_auc_std": xgb_auc_mat.std(axis=0),
        "xgb_perm_f1_mean": xgb_f1_mat.mean(axis=0),
        "xgb_perm_f1_std": xgb_f1_mat.std(axis=0),
    }).sort_values("rf_perm_auc_mean", ascending=False).reset_index(drop=True)
    perm_df["rf_perm_auc_rank"] = np.arange(1, len(perm_df) + 1)
    perm_df["xgb_perm_auc_rank"] = perm_df["xgb_perm_auc_mean"].rank(ascending=False, method="min").astype(int)
    perm_df.to_csv(out_dir / "permutation_importance_oof.csv", index=False)
    logger.info(f"Saved OOF Permutation Importance to {out_dir / 'permutation_importance_oof.csv'}")

    # Aggregate TreeSHAP
    shap_all = np.vstack(shap_oof_vals)
    X_oof_all = pd.concat(shap_oof_rows, axis=0).reset_index(drop=True)
    mean_abs_shap = np.abs(shap_all).mean(axis=0)
    std_abs_shap = np.abs(shap_all).std(axis=0)
    shap_df = pd.DataFrame({
        "feature": shap_feat_names,
        "mean_abs_shap": mean_abs_shap,
        "std_abs_shap": std_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df["shap_rank"] = np.arange(1, len(shap_df) + 1)
    shap_df.to_csv(out_dir / "shap_importance_oof.csv", index=False)
    logger.info(
        f"Saved OOF Exact TreeSHAP ({len(shap_all):,} OOF rows, XGBoost C++ pred_contribs=True) "
        f"to {out_dir / 'shap_importance_oof.csv'}"
    )

    # Beeswarm plot for Top 20 SHAP features (subsample 4,000 OOF rows for crisp plotting)
    rng = np.random.RandomState(42)
    sub_idx = rng.choice(len(shap_all), size=min(4000, len(shap_all)), replace=False)
    top20 = shap_df.head(20)["feature"].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(10, 7.5))
    col_to_idx = {f: i for i, f in enumerate(shap_feat_names)}
    for y_pos, feat in enumerate(top20):
        j = col_to_idx[feat]
        s_vals = shap_all[sub_idx, j]
        if feat == "industry":
            # Color categorical by frequency rank
            codes = pd.Categorical(X_oof_all.iloc[sub_idx][feat]).codes.astype(float)
            norm_vals = (codes - codes.min()) / max(1e-9, codes.max() - codes.min())
        else:
            f_vals = pd.to_numeric(X_oof_all.iloc[sub_idx][feat], errors="coerce").fillna(0.0).to_numpy()
            lo, hi = np.percentile(f_vals, [2, 98])
            norm_vals = np.clip((f_vals - lo) / max(1e-9, hi - lo), 0.0, 1.0)
        jitter = rng.uniform(-0.24, 0.24, size=len(sub_idx))
        ax.scatter(
            s_vals, np.full_like(s_vals, y_pos) + jitter,
            c=norm_vals, cmap="coolwarm", s=6, alpha=0.55, edgecolors="none"
        )
    ax.axvline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20, fontsize=9)
    ax.set_xlabel("SHAP Value (Impact on Log-Odds of Y3 Maintenance)", fontsize=10)
    ax.set_title("OOF Exact TreeSHAP Beeswarm (Top 20 Phase A Features, XGBoost 10-Fold OOF)", fontsize=11, fontweight="bold")
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Feature Value (Low -> High)", fontsize=9)
    plt.tight_layout()
    fig.savefig(fig_dir / "shap_summary_beeswarm.png", dpi=180)
    plt.close(fig)

    # Permutation vs MDI Rank Comparison Plot
    if mdi_path.exists():
        mdi_df = pd.read_csv(mdi_path)[["feature", "rank", "mean_importance"]].rename(
            columns={"rank": "mdi_rank", "mean_importance": "mdi_importance"}
        )
        comp = perm_df.merge(shap_df[["feature", "shap_rank", "mean_abs_shap"]], on="feature", how="left").merge(
            mdi_df, on="feature", how="left"
        )
        comp_common = comp[comp["mdi_rank"].notna()].copy()
        highlight = {
            "internal_seq_innovation", "family_size_applications",
            "lai_abstractness_economic", "lai_abstractness_idea",
            "lai_readability_smog", "lai_readability_clindex",
            "maint_compat_ipc", "abandon_compat_ipc", "industry",
        }
        fig, ax = plt.subplots(figsize=(9.5, 7))
        for _, r in comp_common.iterrows():
            is_hi = r["feature"] in highlight
            color = "#d62728" if r["feature"] in {"internal_seq_innovation", "family_size_applications"} else (
                "#1f77b4" if r["feature"].startswith("lai_abstractness") or r["feature"].startswith("lai_readability") else "#7f7f7f"
            )
            alpha = 0.95 if is_hi else 0.55
            size = 75 if is_hi else 35
            ax.scatter(r["mdi_rank"], r["rf_perm_auc_rank"], c=color, s=size, alpha=alpha, edgecolors="black" if is_hi else "none", linewidth=0.6)
            if is_hi:
                ax.annotate(
                    f"{r['feature']} ({int(r['mdi_rank'])}->{int(r['rf_perm_auc_rank'])})",
                    (r["mdi_rank"], r["rf_perm_auc_rank"]),
                    xytext=(5, 3), textcoords="offset points", fontsize=8, fontweight="bold", color=color,
                )
        lim = max(comp_common["mdi_rank"].max(), comp_common["rf_perm_auc_rank"].max()) + 2
        ax.plot([1, lim], [1, lim], "k--", alpha=0.5, label="No Rank Change")
        ax.set_xlabel("Old MDI (Gini) Rank (Lower = More Important)", fontsize=10)
        ax.set_ylabel("OOF RF Permutation Importance (ROC-AUC) Rank", fontsize=10)
        ax.set_title("Biased MDI vs. Unbiased OOF Permutation Importance Rank Shifts", fontsize=11, fontweight="bold")
        ax.invert_xaxis()
        ax.invert_yaxis()
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        fig.savefig(fig_dir / "permutation_vs_mdi_comparison.png", dpi=180)
        plt.close(fig)
        logger.info(f"Saved rank comparison plot to {fig_dir / 'permutation_vs_mdi_comparison.png'}")

        print("\nKey Rank Shifts (Old MDI -> OOF RF Perm AUC -> OOF TreeSHAP):")
        key_rows = comp_common[comp_common["feature"].isin(highlight)].sort_values("rf_perm_auc_rank")
        print(key_rows[["feature", "mdi_rank", "rf_perm_auc_rank", "xgb_perm_auc_rank", "shap_rank"]].to_string(index=False))

    return perm_df, shap_df


def evaluate_rf_subset(
    df_eval: pd.DataFrame,
    features: List[str],
    skf: StratifiedKFold,
    tr_11: pd.DataFrame,
    te_12: pd.DataFrame,
    tr_12: pd.DataFrame,
    te_13: pd.DataFrame,
) -> Dict[str, float]:
    """Evaluates Balanced RandomForest on 10-Fold CV + 2011->2012 + 2012->2013."""
    X_raw = df_eval[features]
    y_all = df_eval["label_year12"].astype(int).to_numpy()

    fold_metrics = []
    for tr_idx, va_idx in skf.split(X_raw, y_all):
        X_tr, y_tr = X_raw.iloc[tr_idx], y_all[tr_idx]
        X_va, y_va = X_raw.iloc[va_idx], y_all[va_idx]
        rus = balanced_undersample_indices(y_tr, 1.0, 42)
        prep, _, _ = build_preprocessor(features)
        pipe = Pipeline([
            ("prep", prep),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ])
        pipe.fit(X_tr.iloc[rus], y_tr[rus])
        y_prob = pipe.predict_proba(X_va)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        _, _, f1_arr, _ = precision_recall_fscore_support(y_va, y_pred, labels=[0, 1], zero_division=0)
        fold_metrics.append({
            "acc": accuracy_score(y_va, y_pred),
            "macro_f1": 0.5 * (f1_arr[0] + f1_arr[1]),
            "f1_c1": f1_arr[1],
            "f1_c0": f1_arr[0],
            "roc_auc": roc_auc_score(y_va, y_prob),
            "pr_auc": average_precision_score(y_va, y_prob),
        })
    cv_df = pd.DataFrame(fold_metrics).mean().to_dict()

    def eval_holdout(df_tr: pd.DataFrame, df_te: pd.DataFrame) -> Tuple[float, float, float]:
        y_tr = df_tr["label_year12"].astype(int).to_numpy()
        y_te = df_te["label_year12"].astype(int).to_numpy()
        rus = balanced_undersample_indices(y_tr, 1.0, 42)
        prep, _, _ = build_preprocessor(features)
        pipe = Pipeline([
            ("prep", prep),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ])
        pipe.fit(df_tr[features].iloc[rus], y_tr[rus])
        y_prob = pipe.predict_proba(df_te[features])[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        _, _, f1_arr, _ = precision_recall_fscore_support(y_te, y_pred, labels=[0, 1], zero_division=0)
        return float(0.5 * (f1_arr[0] + f1_arr[1])), float(roc_auc_score(y_te, y_prob)), float(average_precision_score(y_te, y_prob))

    f1_12, auc_12, pr_12 = eval_holdout(tr_11, te_12)
    f1_13, auc_13, pr_13 = eval_holdout(tr_12, te_13)

    return {
        "cv_accuracy": float(cv_df["acc"]),
        "cv_macro_f1": float(cv_df["macro_f1"]),
        "cv_f1_maint": float(cv_df["f1_c1"]),
        "cv_f1_aband": float(cv_df["f1_c0"]),
        "cv_roc_auc": float(cv_df["roc_auc"]),
        "cv_pr_auc": float(cv_df["pr_auc"]),
        "f1_2011_2012": f1_12,
        "auc_2011_2012": auc_12,
        "pr_2011_2012": pr_12,
        "f1_2012_2013": f1_13,
        "auc_2012_2013": auc_13,
        "pr_2012_2013": pr_13,
    }


def run_permutation_guided_pruning(
    df_eval: pd.DataFrame,
    perm_df: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path,
    old_pruning_path: Path,
    corr_threshold: float,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("STEP 3B: Permutation-Guided Cluster-Aware Iterative Pruning (38 -> 10)")
    logger.info("=" * 75)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    from sklearn.model_selection import train_test_split
    df_11 = df_eval[df_eval["grant_year"].astype(str) == "2011"].reset_index(drop=True)
    tr_11, _ = train_test_split(df_11, test_size=0.20, stratify=df_11["label_year12"].astype(int), random_state=42)
    tr_11 = tr_11.reset_index(drop=True)
    te_12 = df_eval[df_eval["grant_year"].astype(str) == "2012"].reset_index(drop=True)
    df_12 = df_eval[df_eval["grant_year"].astype(str) == "2012"].reset_index(drop=True)
    tr_12, _ = train_test_split(df_12, test_size=0.20, stratify=df_12["label_year12"].astype(int), random_state=42)
    tr_12 = tr_12.reset_index(drop=True)
    te_13 = df_eval[df_eval["grant_year"].astype(str) == "2013"].reset_index(drop=True)

    # Full correlation matrix across numerical clean features
    num_df = df_eval[[c for c in PHASE_A_CLEAN_FEATURES if c != "industry"]].astype(float)
    num_df = num_df.fillna(num_df.median())
    corr_mat = num_df.corr().abs()

    perm_score = dict(zip(perm_df["feature"], perm_df["rf_perm_auc_mean"]))
    remaining = list(PHASE_A_CLEAN_FEATURES)

    def get_corr_pairs(feats: List[str]) -> List[Tuple[str, str, float]]:
        num_f = [f for f in feats if f != "industry"]
        pairs = []
        for i in range(len(num_f)):
            for j in range(i + 1, len(num_f)):
                r = float(corr_mat.loc[num_f[i], num_f[j]])
                if r >= corr_threshold:
                    pairs.append((num_f[i], num_f[j], r))
        return sorted(pairs, key=lambda x: -x[2])

    # Step 0: full 38 features
    res0 = evaluate_rf_subset(df_eval, remaining, skf, tr_11, te_12, tr_12, te_13)
    pairs0 = get_corr_pairs(remaining)
    max_corr0 = pairs0[0][2] if pairs0 else 0.0
    history = [{
        "step": 0,
        "num_features": len(remaining),
        "dropped_feature": "None",
        "drop_reason": "initial_clean_set",
        "max_remaining_corr": max_corr0,
        "delta_cv_auc": 0.0,
        "delta_cv_f1": 0.0,
        **res0,
    }]
    prev_auc = res0["cv_roc_auc"]
    prev_f1 = res0["cv_macro_f1"]
    logger.info(
        f"Step 0 (k={len(remaining)}): CV MacroF1={res0['cv_macro_f1']:.4f}, "
        f"CV AUC={res0['cv_roc_auc']:.4f}, 11->12 AUC={res0['auc_2011_2012']:.4f}, 12->13 AUC={res0['auc_2012_2013']:.4f}"
    )

    step = 0
    while len(remaining) > 10:
        step += 1
        active_pairs = get_corr_pairs(remaining)

        if active_pairs:
            # Gather lower-ranked member from each pair, ordered by ascending permutation importance
            cand_to_partner: Dict[str, Tuple[str, float]] = {}
            for f1, f2, r_val in active_pairs:
                low, high = (f1, f2) if perm_score[f1] <= perm_score[f2] else (f2, f1)
                if low not in cand_to_partner or r_val > cand_to_partner[low][1]:
                    cand_to_partner[low] = (high, r_val)
            candidates = sorted(cand_to_partner.keys(), key=lambda c: perm_score[c])

            chosen = None
            chosen_res = None
            chosen_reason = None

            # Try lowest-importance correlated candidate first; guard against sharp loss (< -0.0025 AUC)
            best_fallback = None
            for cand in candidates[:4]:
                trial_feats = [f for f in remaining if f != cand]
                trial_res = evaluate_rf_subset(df_eval, trial_feats, skf, tr_11, te_12, tr_12, te_13)
                d_auc = trial_res["cv_roc_auc"] - prev_auc
                partner, r_val = cand_to_partner[cand]
                if best_fallback is None or trial_res["cv_roc_auc"] > best_fallback[1]["cv_roc_auc"]:
                    best_fallback = (cand, trial_res, f"corr_cluster_r={r_val:.3f}_vs_{partner}")
                if d_auc >= -0.0025:
                    chosen = cand
                    chosen_res = trial_res
                    chosen_reason = f"corr_cluster_r={r_val:.3f}_vs_{partner}"
                    break

            if chosen is None:
                # Also check partner of top candidate if its loss was sharp (e.g. maint_compat_ipc vs abandon_compat_ipc)
                top_cand = candidates[0]
                partner, r_val = cand_to_partner[top_cand]
                trial_feats = [f for f in remaining if f != partner]
                trial_res = evaluate_rf_subset(df_eval, trial_feats, skf, tr_11, te_12, tr_12, te_13)
                if trial_res["cv_roc_auc"] > best_fallback[1]["cv_roc_auc"]:
                    chosen = partner
                    chosen_res = trial_res
                    chosen_reason = f"corr_cluster_partner_swap_r={r_val:.3f}_kept_{top_cand}"
                else:
                    chosen, chosen_res, chosen_reason = best_fallback
                    chosen_reason += "_sharp_loss_guarded"
        else:
            # Phase 2: drop lowest OOF permutation importance feature
            chosen = min(remaining, key=lambda f: perm_score[f])
            trial_feats = [f for f in remaining if f != chosen]
            chosen_res = evaluate_rf_subset(df_eval, trial_feats, skf, tr_11, te_12, tr_12, te_13)
            chosen_reason = "lowest_oof_perm_auc"

        remaining = [f for f in remaining if f != chosen]
        rem_pairs = get_corr_pairs(remaining)
        max_rem_corr = rem_pairs[0][2] if rem_pairs else float(
            corr_mat.loc[
                [f for f in remaining if f != "industry"],
                [f for f in remaining if f != "industry"],
            ].where(~np.eye(len([f for f in remaining if f != "industry"]), dtype=bool)).max().max()
        )
        d_auc = chosen_res["cv_roc_auc"] - prev_auc
        d_f1 = chosen_res["cv_macro_f1"] - prev_f1
        history.append({
            "step": step,
            "num_features": len(remaining),
            "dropped_feature": chosen,
            "drop_reason": chosen_reason,
            "max_remaining_corr": max_rem_corr,
            "delta_cv_auc": d_auc,
            "delta_cv_f1": d_f1,
            **chosen_res,
        })
        logger.info(
            f"Step {step:2d} (k={len(remaining):2d}, drop={chosen:<30s}): "
            f"CV F1={chosen_res['cv_macro_f1']:.4f} ({d_f1:+.4f}), "
            f"CV AUC={chosen_res['cv_roc_auc']:.4f} ({d_auc:+.4f}), "
            f"11->12={chosen_res['auc_2011_2012']:.4f}, 12->13={chosen_res['auc_2012_2013']:.4f}"
        )
        prev_auc = chosen_res["cv_roc_auc"]
        prev_f1 = chosen_res["cv_macro_f1"]

    prune_df = pd.DataFrame(history)
    prune_df.to_csv(out_dir / "phase_a_pruning_results.csv", index=False)
    logger.info(f"Saved pruning curve results to {out_dir / 'phase_a_pruning_results.csv'}")

    # Save optimal subset feature list (highest cv_roc_auc among pruned subsets k <= 34, or overall best)
    best_row = prune_df.loc[prune_df["cv_roc_auc"].idxmax()]
    best_k = int(best_row["num_features"])
    dropped_until_best = set(prune_df[prune_df["step"] <= int(best_row["step"])]["dropped_feature"])
    optimal_feats = [f for f in PHASE_A_CLEAN_FEATURES if f not in dropped_until_best]
    with open(out_dir / "optimal_pruned_features.txt", "w") as f:
        for feat in optimal_feats:
            f.write(feat + "\n")
    logger.info(f"Best CV ROC-AUC={best_row['cv_roc_auc']:.4f} at k={best_k} features (saved to optimal_pruned_features.txt)")

    # Overlay plot vs old MDI pruning curve
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(prune_df["num_features"], prune_df["cv_roc_auc"], marker="o", linewidth=2, color="#1f77b4", label="Phase A Perm-Guided (RF)")
    axes[1].plot(prune_df["num_features"], prune_df["cv_macro_f1"], marker="o", linewidth=2, color="#1f77b4", label="Phase A Perm-Guided (RF)")

    if old_pruning_path.exists():
        old_df = pd.read_csv(old_pruning_path)
        axes[0].plot(old_df["num_features"], old_df["cv_roc_auc"], marker="s", linestyle="--", linewidth=1.7, color="#d62728", alpha=0.85, label="Legacy MDI-Guided (RF)")
        axes[1].plot(old_df["num_features"], old_df["cv_macro_f1"], marker="s", linestyle="--", linewidth=1.7, color="#d62728", alpha=0.85, label="Legacy MDI-Guided (RF)")

    for ax, metric in zip(axes, ["10-Fold CV ROC-AUC", "10-Fold CV Macro F1"]):
        ax.invert_xaxis()
        ax.set_xlabel("Number of Remaining Features", fontsize=10)
        ax.set_ylabel(metric, fontsize=10)
        ax.set_title(f"{metric} During Iterative Pruning", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    plt.suptitle("Legacy MDI Pruning vs. Phase A Permutation-Guided Cluster-Aware Pruning", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "phase_a_pruning_curve.png", dpi=180)
    plt.close(fig)
    logger.info(f"Saved pruning curve comparison to {fig_dir / 'phase_a_pruning_curve.png'}")

    return prune_df


def main():
    parser = argparse.ArgumentParser(description="Phase A Step 3: OOF Permutation, TreeSHAP, and Iterative Pruning.")
    parser.add_argument("--features-file", type=Path, default=Path("data/processed/phase_a/lin_plus_lai_phase_a_features.parquet"))
    parser.add_argument("--mdi-file", type=Path, default=Path("data/processed/rf_feature_importance_initial.csv"))
    parser.add_argument("--old-pruning-file", type=Path, default=Path("data/processed/rf_iterative_pruning_results.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/phase_a"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures/phase_a"))
    parser.add_argument("--corr-threshold", type=float, default=0.70)
    parser.add_argument("--pruning-only", action="store_true", help="Load existing permutation_importance_oof.csv and run Step 3B pruning only.")
    args = parser.parse_args()

    logger = setup_logger()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.features_file)
    df_eval = df[~df["is_baseline_2010"]].reset_index(drop=True)
    logger.info(f"Loaded evaluation cohort: N={len(df_eval):,} patents")

    perm_csv = args.out_dir / "permutation_importance_oof.csv"
    if args.pruning_only and perm_csv.exists():
        logger.info(f"Loading existing OOF permutation importance from {perm_csv}...")
        perm_df = pd.read_csv(perm_csv)
    else:
        perm_df, _ = compute_oof_permutation_and_shap(
            df_eval, PHASE_A_CLEAN_FEATURES, args.out_dir, args.fig_dir, args.mdi_file, logger
        )
    run_permutation_guided_pruning(
        df_eval, perm_df, args.out_dir, args.fig_dir, args.old_pruning_file, args.corr_threshold, logger
    )


if __name__ == "__main__":
    main()
