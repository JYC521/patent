#!/usr/bin/env python3
"""
src/08_feature_selection_rf.py

Correlation analysis and correlation-aware iterative Random Forest feature pruning
on the combined 35-feature dataset (23 Lin, 2015 + 12 Lai et al., 2026) under the
Balanced sampling regime.

Workflow:
  1. Correlation Detection: Compute pairwise correlation matrix (|r|) across all 34
     numerical features after median imputation and save pairs with |r| >= threshold.
  2. Initial RF Importance Ranking: Evaluate 10-Fold Stratified CV under Balanced
     undersampling (1:1 inside training folds only) with median imputation and OHE for
     `industry`; aggregate OHE `industry_*` importances into a single `industry` score.
  3. Correlation-Aware Iterative Pruning (35 -> 10 features, 26 steps):
     - Phase 1: While any remaining pair has |r| >= threshold, gather the lower-ranked
       feature from each correlated pair and drop the least influential candidate overall.
     - Phase 2: Once no pair exceeds threshold, drop the least influential remaining feature.
     - Evaluate Balanced Random Forest on Protocol A (10-Fold Stratified CV) and Protocol B
       (2011 -> 2012, 2012 -> 2013) at every step.

Deliverables:
  - data/processed/feature_correlation_pairs.csv
  - data/processed/rf_feature_importance_initial.csv
  - data/processed/rf_iterative_pruning_results.csv
"""

import argparse
import collections
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder


LIN_23_COLS: List[str] = [
    "maint_compat_ipc", "abandon_compat_ipc",
    "patent_scope_ipc", "patent_scope_uspc",
    "family_size_countries", "family_size_applications", "major_market_index",
    "num_backward_citations", "num_backward_citations_us", "science_linkage_index", "num_forward_citations_5y",
    "num_claims", "num_independent_claims", "approval_time",
    "originality_index_ipc", "generality_index_ipc", "cited_half_life",
    "maint_backward_citations", "cross_state_cooperation",
    "internal_seq_innovation", "forward_self_citation_rate_5y", "backward_self_citation_rate",
    "industry",
]

LAI_12_COLS: List[str] = [
    "lai_spnp",
    "lai_cd",
    "lai_readability_smog",
    "lai_readability_clindex",
    "lai_abstractness_economic",
    "lai_abstractness_idea",
    "lai_log_duration",
    "lai_originality_cpc",
    "lai_generality_cpc",
    "lai_tech_cycle_time",
    "lai_claim_length",
    "lai_forward_citations",
]

NON_FEATURE_COLS = {
    "patent_id", "grant_year", "f500_company_name", "is_baseline_2010",
    "label_year12", "label_year4", "label_year8", "sector",
}


def setup_logger() -> logging.Logger:
    """Configures structured line-buffered console logging."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logger = logging.getLogger("08_feature_selection_rf")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def balanced_undersample_indices(
    y_arr: np.ndarray, sampling_strategy: float = 1.0, random_state: int = 42
) -> np.ndarray:
    """
    Returns sorted positional indices implementing RandomUnderSampler(sampling_strategy=1.0),
    strictly matching src/05_train_baseline_models.py and src/07_train_lai_comparison.py.
    """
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


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    """Computes Accuracy, Macro F1, Class-1/Class-0 F1, and ROC-AUC."""
    acc = float(accuracy_score(y_true, y_pred))
    _, _, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    f1_0, f1_1 = float(f1[0]), float(f1[1])
    macro_f1 = float((f1_0 + f1_1) / 2.0)
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "f1_maint": f1_1,
        "f1_aband": f1_0,
        "roc_auc": roc_auc,
    }


def build_rf_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """
    Builds a leak-free ColumnTransformer strictly matching Step 2 instructions:
      - Numeric: SimpleImputer(strategy='median')
      - Categorical: OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    Dynamically handles empty cat_cols or num_cols if pruned out in later steps.
    """
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    assert transformers, "At least one numerical or categorical feature must remain."
    return ColumnTransformer(transformers=transformers)


def detect_high_correlations(
    df_eval: pd.DataFrame,
    num_cols: List[str],
    corr_method: str,
    corr_threshold: float,
    output_path: Path,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Step 1: Computes pairwise correlation matrix across median-imputed numerical features
    and writes all unordered pairs with |r| >= corr_threshold sorted descending.
    """
    logger.info("=" * 80)
    logger.info(f"STEP 1: Correlation Detection ({corr_method.title()}, threshold |r| >= {corr_threshold:.2f})")
    logger.info("=" * 80)

    imputer = SimpleImputer(strategy="median")
    df_num_imp = pd.DataFrame(imputer.fit_transform(df_eval[num_cols]), columns=num_cols)
    corr_mat = df_num_imp.corr(method=corr_method)

    pairs: List[Dict[str, Any]] = []
    n_num = len(num_cols)
    for i in range(n_num):
        for j in range(i + 1, n_num):
            r_val = float(corr_mat.iloc[i, j])
            abs_r = abs(r_val)
            if abs_r >= corr_threshold:
                pairs.append({
                    "feature_1": num_cols[i],
                    "feature_2": num_cols[j],
                    "correlation": r_val,
                    "abs_correlation": abs_r,
                })

    df_pairs = pd.DataFrame(
        pairs, columns=["feature_1", "feature_2", "correlation", "abs_correlation"]
    )
    if not df_pairs.empty:
        df_pairs = df_pairs.sort_values("abs_correlation", ascending=False).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_pairs.to_csv(output_path, index=False)
    logger.info(
        f"Evaluated {n_num * (n_num - 1) // 2} numerical pairs across {n_num} features; "
        f"saved {len(df_pairs)} high-correlation pairs to {output_path}."
    )
    return corr_mat, df_pairs


def prepare_split_indices(
    df_eval: pd.DataFrame,
    target_col: str,
    n_splits: int,
    random_state: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[str, np.ndarray, np.ndarray]]]:
    """
    Precomputes exact Balanced training/evaluation positional indices for Protocol A (10-Fold CV)
    and Protocol B (2011 -> 2012, 2012 -> 2013) so all pruning steps evaluate identical cohorts.
    """
    y_all = df_eval[target_col].values.astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(df_eval, y_all)):
        bal_rel = balanced_undersample_indices(
            y_all[tr_idx], sampling_strategy=1.0, random_state=random_state + fold_idx
        )
        cv_splits.append((tr_idx[bal_rel], va_idx))

    temporal_splits: List[Tuple[str, np.ndarray, np.ndarray]] = []
    pos_index = np.arange(len(df_eval))
    grant_str = df_eval["grant_year"].astype(str).values
    for exp_name, tr_yr, te_yr in [("2011->2012", "2011", "2012"), ("2012->2013", "2012", "2013")]:
        tr_pos = pos_index[grant_str == tr_yr]
        te_pos = pos_index[grant_str == te_yr]
        tr_int_pos, _ = train_test_split(
            tr_pos,
            test_size=0.20,
            stratify=y_all[tr_pos],
            random_state=random_state,
        )
        bal_rel = balanced_undersample_indices(
            y_all[tr_int_pos], sampling_strategy=1.0, random_state=random_state
        )
        temporal_splits.append((exp_name, tr_int_pos[bal_rel], te_pos))

    return cv_splits, temporal_splits


def extract_aggregated_rf_importances(
    rf_model: RandomForestClassifier,
    prep: ColumnTransformer,
    cat_cols: List[str],
) -> Dict[str, float]:
    """Extracts RF feature importances, summing all OHE `industry_*` scores into `industry`."""
    raw_names = prep.get_feature_names_out()
    importances = rf_model.feature_importances_
    agg: Dict[str, float] = {}
    if "industry" in cat_cols:
        agg["industry"] = 0.0

    for raw_name, imp in zip(raw_names, importances):
        if raw_name.startswith("num__"):
            agg[raw_name[5:]] = float(imp)
        elif raw_name.startswith("cat__"):
            # All categorical columns map back to `industry`
            agg["industry"] = agg.get("industry", 0.0) + float(imp)
        else:
            agg[raw_name] = float(imp)
    return agg


def evaluate_rf_cv(
    df_eval: pd.DataFrame,
    y_all: np.ndarray,
    feature_cols: List[str],
    cat_feature_set: set,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    n_estimators: int,
    random_state: int,
    n_jobs: int,
    collect_importances: bool = False,
) -> Tuple[Dict[str, float], Optional[Dict[str, List[float]]]]:
    """Evaluates Balanced Random Forest across 10-Fold Stratified CV."""
    cat_cols = [c for c in feature_cols if c in cat_feature_set]
    num_cols = [c for c in feature_cols if c not in cat_feature_set]
    df_feat = df_eval[feature_cols]

    fold_metrics: List[Dict[str, float]] = []
    imp_accum: Optional[Dict[str, List[float]]] = (
        collections.defaultdict(list) if collect_importances else None
    )

    for tr_bal_idx, va_idx in cv_splits:
        prep = build_rf_preprocessor(num_cols, cat_cols)
        X_tr = prep.fit_transform(df_feat.iloc[tr_bal_idx])
        X_va = prep.transform(df_feat.iloc[va_idx])
        y_tr = y_all[tr_bal_idx]
        y_va = y_all[va_idx]

        rf = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs
        )
        rf.fit(X_tr, y_tr)

        y_pred = rf.predict(X_va)
        y_prob = rf.predict_proba(X_va)[:, 1]
        fold_metrics.append(compute_metrics(y_va, y_pred, y_prob))

        if imp_accum is not None:
            fold_imp = extract_aggregated_rf_importances(rf, prep, cat_cols)
            for fname in feature_cols:
                imp_accum[fname].append(fold_imp.get(fname, 0.0))

    mean_metrics = {
        k: float(np.mean([fm[k] for fm in fold_metrics]))
        for k in fold_metrics[0].keys()
    }
    return mean_metrics, imp_accum


def evaluate_rf_temporal(
    df_eval: pd.DataFrame,
    y_all: np.ndarray,
    feature_cols: List[str],
    cat_feature_set: set,
    temporal_splits: List[Tuple[str, np.ndarray, np.ndarray]],
    n_estimators: int,
    random_state: int,
    n_jobs: int,
) -> Dict[str, float]:
    """Evaluates Balanced Random Forest across temporal out-of-year holdout splits."""
    cat_cols = [c for c in feature_cols if c in cat_feature_set]
    num_cols = [c for c in feature_cols if c not in cat_feature_set]
    df_feat = df_eval[feature_cols]

    aucs: Dict[str, float] = {}
    for exp_name, tr_bal_idx, te_idx in temporal_splits:
        prep = build_rf_preprocessor(num_cols, cat_cols)
        X_tr = prep.fit_transform(df_feat.iloc[tr_bal_idx])
        X_te = prep.transform(df_feat.iloc[te_idx])
        y_tr = y_all[tr_bal_idx]
        y_te = y_all[te_idx]

        rf = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs
        )
        rf.fit(X_tr, y_tr)
        y_prob = rf.predict_proba(X_te)[:, 1]
        aucs[exp_name] = float(roc_auc_score(y_te, y_prob))
    return aucs


def max_pairwise_abs_corr(corr_mat: pd.DataFrame, rem_num_cols: List[str]) -> float:
    """Computes maximum |r| across distinct remaining numerical feature pairs."""
    if len(rem_num_cols) < 2:
        return 0.0
    sub = corr_mat.loc[rem_num_cols, rem_num_cols].abs().values
    iu = np.triu_indices(len(rem_num_cols), k=1)
    return float(np.max(sub[iu]))


def select_next_feature_to_drop(
    remaining: List[str],
    corr_mat: pd.DataFrame,
    imp_map: Dict[str, float],
    cat_feature_set: set,
    corr_threshold: float,
) -> Tuple[str, str]:
    """
    Applies the two-phase correlation-aware pruning rule:
      - Phase 1: If any pair of remaining numerical features has |r| >= corr_threshold,
        collect the lower-importance feature from each such pair, and drop the single
        least influential candidate overall.
      - Phase 2: Otherwise, drop the single least influential remaining feature overall.
    """
    rem_num = [f for f in remaining if f not in cat_feature_set]

    # loser -> (best_partner_abs_r, partner_importance, partner_name)
    corr_losers: Dict[str, Tuple[float, float, str]] = {}
    n_num = len(rem_num)
    for i in range(n_num):
        u = rem_num[i]
        for j in range(i + 1, n_num):
            v = rem_num[j]
            abs_r = abs(float(corr_mat.at[u, v]))
            if abs_r >= corr_threshold:
                if (imp_map[u], u) >= (imp_map[v], v):
                    winner, loser = u, v
                else:
                    winner, loser = v, u
                cand_key = (abs_r, imp_map[winner], winner)
                if loser not in corr_losers or cand_key > corr_losers[loser]:
                    corr_losers[loser] = cand_key

    if corr_losers:
        chosen_loser = min(corr_losers.keys(), key=lambda f: (imp_map[f], f))
        partner = corr_losers[chosen_loser][2]
        return chosen_loser, f"high_corr_with_{partner}"

    chosen_lowest = min(remaining, key=lambda f: (imp_map[f], f))
    return chosen_lowest, "lowest_importance"


def compute_initial_importance_ranking(
    df_eval: pd.DataFrame,
    y_all: np.ndarray,
    all_features: List[str],
    cat_feature_set: set,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    n_estimators: int,
    random_state: int,
    n_jobs: int,
    output_path: Path,
    logger: logging.Logger,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Step 2: Trains 10-Fold Balanced RF on all 35 features, computes mean importances
    (aggregating OHE `industry_*` scores into `industry`), and saves ranking CSV.
    """
    logger.info("=" * 80)
    logger.info("STEP 2: Initial Random Forest Feature Importance Ranking (10-Fold Balanced CV)")
    logger.info("=" * 80)

    t0 = time.time()
    cv_metrics_full, imp_accum = evaluate_rf_cv(
        df_eval=df_eval,
        y_all=y_all,
        feature_cols=all_features,
        cat_feature_set=cat_feature_set,
        cv_splits=cv_splits,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
        collect_importances=True,
    )
    assert imp_accum is not None

    lai_set = set(LAI_12_COLS)
    rows = []
    for fname in all_features:
        vals = imp_accum[fname]
        mean_imp = float(np.mean(vals))
        std_imp = float(np.std(vals))
        rows.append({
            "feature": fname,
            "source": "Lai (2026)" if fname in lai_set else "Lin (2015)",
            "feature_type": "categorical" if fname in cat_feature_set else "numerical",
            "mean_importance": mean_imp,
            "std_importance": std_imp,
            "importance_pct": mean_imp * 100.0,
        })

    df_imp = (
        pd.DataFrame(rows)
        .sort_values("mean_importance", ascending=False)
        .reset_index(drop=True)
    )
    df_imp.insert(0, "rank", np.arange(1, len(df_imp) + 1))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_imp.to_csv(output_path, index=False)
    logger.info(
        f"Computed initial 35-feature RF importance ranking in {time.time() - t0:.1f}s "
        f"| Full-Set 10-Fold Acc={cv_metrics_full['accuracy']:.4f}, "
        f"MacroF1={cv_metrics_full['macro_f1']:.4f}, AUC={cv_metrics_full['roc_auc']:.4f}"
    )
    logger.info(f"Saved initial importance ranking to {output_path}.")
    return cv_metrics_full, df_imp


def run_iterative_pruning(
    df_eval: pd.DataFrame,
    y_all: np.ndarray,
    all_features: List[str],
    cat_feature_set: set,
    corr_mat: pd.DataFrame,
    df_imp: pd.DataFrame,
    step0_cv_metrics: Dict[str, float],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    temporal_splits: List[Tuple[str, np.ndarray, np.ndarray]],
    corr_threshold: float,
    min_features: int,
    n_estimators: int,
    random_state: int,
    n_jobs: int,
    output_path: Path,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, Dict[int, List[str]]]:
    """
    Step 3: Iteratively prunes features from len(all_features) down to min_features
    and evaluates Balanced Random Forest on Protocol A and Protocol B at every step.
    """
    logger.info("=" * 80)
    logger.info(
        f"STEP 3: Correlation-Aware Iterative Feature Pruning "
        f"({len(all_features)} -> {min_features} features)"
    )
    logger.info("=" * 80)

    imp_map = dict(zip(df_imp["feature"], df_imp["mean_importance"]))
    remaining = list(all_features)
    subsets_by_k: Dict[int, List[str]] = {len(remaining): list(remaining)}
    history: List[Dict[str, Any]] = []

    # Step 0: Evaluate full 35-feature set (reusing Step 2 10-Fold CV metrics)
    t0 = time.time()
    temp0 = evaluate_rf_temporal(
        df_eval=df_eval,
        y_all=y_all,
        feature_cols=remaining,
        cat_feature_set=cat_feature_set,
        temporal_splits=temporal_splits,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    rem_num = [f for f in remaining if f not in cat_feature_set]
    max_corr0 = max_pairwise_abs_corr(corr_mat, rem_num)
    history.append({
        "step": 0,
        "num_features": len(remaining),
        "dropped_feature": "None",
        "drop_reason": "initial_full_set",
        "max_remaining_corr": max_corr0,
        "cv_accuracy": step0_cv_metrics["accuracy"],
        "cv_macro_f1": step0_cv_metrics["macro_f1"],
        "cv_f1_maint": step0_cv_metrics["f1_maint"],
        "cv_f1_aband": step0_cv_metrics["f1_aband"],
        "cv_roc_auc": step0_cv_metrics["roc_auc"],
        "auc_2011_2012": temp0["2011->2012"],
        "auc_2012_2013": temp0["2012->2013"],
    })
    logger.info(
        f"  Step 00 | k={len(remaining):2d} | dropped={'None':<28} | "
        f"max|r|={max_corr0:.4f} | CV_MacF1={step0_cv_metrics['macro_f1']:.4f} | "
        f"CV_AUC={step0_cv_metrics['roc_auc']:.4f} | "
        f"11->12={temp0['2011->2012']:.4f} | 12->13={temp0['2012->2013']:.4f} ({time.time() - t0:.1f}s)"
    )

    step_num = 0
    while len(remaining) > min_features:
        step_num += 1
        t_step = time.time()
        dropped, reason = select_next_feature_to_drop(
            remaining=remaining,
            corr_mat=corr_mat,
            imp_map=imp_map,
            cat_feature_set=cat_feature_set,
            corr_threshold=corr_threshold,
        )
        remaining.remove(dropped)
        subsets_by_k[len(remaining)] = list(remaining)

        rem_num = [f for f in remaining if f not in cat_feature_set]
        max_corr = max_pairwise_abs_corr(corr_mat, rem_num)

        cv_m, _ = evaluate_rf_cv(
            df_eval=df_eval,
            y_all=y_all,
            feature_cols=remaining,
            cat_feature_set=cat_feature_set,
            cv_splits=cv_splits,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
            collect_importances=False,
        )
        temp_m = evaluate_rf_temporal(
            df_eval=df_eval,
            y_all=y_all,
            feature_cols=remaining,
            cat_feature_set=cat_feature_set,
            temporal_splits=temporal_splits,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        history.append({
            "step": step_num,
            "num_features": len(remaining),
            "dropped_feature": dropped,
            "drop_reason": reason,
            "max_remaining_corr": max_corr,
            "cv_accuracy": cv_m["accuracy"],
            "cv_macro_f1": cv_m["macro_f1"],
            "cv_f1_maint": cv_m["f1_maint"],
            "cv_f1_aband": cv_m["f1_aband"],
            "cv_roc_auc": cv_m["roc_auc"],
            "auc_2011_2012": temp_m["2011->2012"],
            "auc_2012_2013": temp_m["2012->2013"],
        })
        logger.info(
            f"  Step {step_num:02d} | k={len(remaining):2d} | dropped={dropped:<28} | "
            f"{reason:<35} | max|r|={max_corr:.4f} | CV_MacF1={cv_m['macro_f1']:.4f} | "
            f"CV_AUC={cv_m['roc_auc']:.4f} | 11->12={temp_m['2011->2012']:.4f} | "
            f"12->13={temp_m['2012->2013']:.4f} ({time.time() - t_step:.1f}s)"
        )

    df_hist = pd.DataFrame(history)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_hist.to_csv(output_path, index=False)
    logger.info(f"Saved iterative pruning log ({len(df_hist)} rows) to {output_path}.")
    return df_hist, subsets_by_k


def print_console_summaries(
    df_pairs: pd.DataFrame,
    df_imp: pd.DataFrame,
    df_hist: pd.DataFrame,
    subsets_by_k: Dict[int, List[str]],
    corr_threshold: float,
    min_features: int,
) -> None:
    """Prints clean Deliverable 4 tables and optimal/surviving feature highlights."""
    print("\n" + "=" * 92)
    print(f"HIGH-CORRELATION NUMERICAL FEATURE PAIRS (|r| >= {corr_threshold:.2f})")
    print("=" * 92)
    if df_pairs.empty:
        print(f"No numerical pairs exceeded |r| >= {corr_threshold:.2f}.")
    else:
        print(f"{'Rank':>4} | {'Feature 1':<30} | {'Feature 2':<30} | {'Corr r':>8} | {'|r|':>7}")
        print("-" * 92)
        for idx, row in df_pairs.iterrows():
            print(
                f"{idx + 1:>4} | {row['feature_1']:<30} | {row['feature_2']:<30} | "
                f"{row['correlation']:>+8.4f} | {row['abs_correlation']:>7.4f}"
            )
    print("=" * 92)

    print("\n" + "=" * 92)
    print("INITIAL BALANCED RANDOM FOREST FEATURE IMPORTANCE RANKING (35 FEATURES, 10-FOLD CV)")
    print("=" * 92)
    print(f"{'Rank':>4} | {'Feature':<34} | {'Source':<10} | {'Type':<11} | {'Mean Imp':>9} | {'Share':>7}")
    print("-" * 92)
    for _, r in df_imp.iterrows():
        print(
            f"{int(r['rank']):>4} | {r['feature']:<34} | {r['source']:<10} | "
            f"{r['feature_type']:<11} | {r['mean_importance']:>9.5f} | {r['importance_pct']:>6.2f}%"
        )
    print("=" * 92)

    print("\n" + "=" * 118)
    print("ITERATIVE CORRELATION-AWARE RANDOM FOREST PRUNING LOG (35 -> 10 FEATURES, BALANCED REGIME)")
    print("=" * 118)
    print(
        f"{'k':>3} | {'Dropped Feature':<28} | {'Drop Reason':<36} | {'max|r|':>6} | "
        f"{'CV_MacF1':>8} | {'CV_AUC':>7} | {'11->12':>7} | {'12->13':>7}"
    )
    print("-" * 118)
    for _, r in df_hist.iterrows():
        print(
            f"{int(r['num_features']):>3} | {r['dropped_feature']:<28} | {r['drop_reason']:<36} | "
            f"{r['max_remaining_corr']:>6.4f} | {r['cv_macro_f1']:>8.4f} | "
            f"{r['cv_roc_auc']:>7.4f} | {r['auc_2011_2012']:>7.4f} | {r['auc_2012_2013']:>7.4f}"
        )
    print("=" * 118)

    best_f1_row = df_hist.loc[df_hist["cv_macro_f1"].idxmax()]
    best_auc_row = df_hist.loc[df_hist["cv_roc_auc"].idxmax()]
    imp_order = {f: i for i, f in enumerate(df_imp["feature"].tolist())}

    print("\n" + "=" * 92)
    print("OPTIMAL FEATURE SUBSETS & FINAL SURVIVING FEATURES")
    print("=" * 92)
    k_f1 = int(best_f1_row["num_features"])
    k_auc = int(best_auc_row["num_features"])
    print(
        f"Optimal by 10-Fold Macro F1 : k={k_f1} features "
        f"(CV_MacroF1={best_f1_row['cv_macro_f1']:.4f}, CV_AUC={best_f1_row['cv_roc_auc']:.4f}, "
        f"2011->2012={best_f1_row['auc_2011_2012']:.4f}, 2012->2013={best_f1_row['auc_2012_2013']:.4f})"
    )
    print(
        f"Optimal by 10-Fold ROC-AUC  : k={k_auc} features "
        f"(CV_ROC_AUC={best_auc_row['cv_roc_auc']:.4f}, CV_MacroF1={best_auc_row['cv_macro_f1']:.4f}, "
        f"2011->2012={best_auc_row['auc_2011_2012']:.4f}, 2012->2013={best_auc_row['auc_2012_2013']:.4f})"
    )

    k_final = min_features
    final_feats = sorted(subsets_by_k[k_final], key=lambda f: imp_order[f])
    print(f"\nFinal {k_final} Surviving Features (ordered by initial RF importance rank):")
    imp_lookup = dict(zip(df_imp["feature"], df_imp["mean_importance"]))
    rank_lookup = dict(zip(df_imp["feature"], df_imp["rank"]))
    src_lookup = dict(zip(df_imp["feature"], df_imp["source"]))
    for pos, fname in enumerate(final_feats, 1):
        print(
            f"  {pos:2d}. {fname:<32} [Source: {src_lookup[fname]:<10} | "
            f"Init Rank #{int(rank_lookup[fname]):2d} | Imp={imp_lookup[fname]:.5f}]"
        )
    print("=" * 92 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Correlation-aware iterative Random Forest feature selection (Lin 23 + Lai 12)."
    )
    parser.add_argument(
        "--input-file", type=Path, default=Path("data/processed/lin_plus_lai_features.parquet")
    )
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--corr-method", type=str, default="pearson", choices=["pearson", "spearman"])
    parser.add_argument("--corr-threshold", type=float, default=0.70)
    parser.add_argument("--min-features", type=int, default=10)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--corr-output", type=Path, default=Path("data/processed/feature_correlation_pairs.csv")
    )
    parser.add_argument(
        "--imp-output", type=Path, default=Path("data/processed/rf_feature_importance_initial.csv")
    )
    parser.add_argument(
        "--pruning-output", type=Path, default=Path("data/processed/rf_iterative_pruning_results.csv")
    )
    args = parser.parse_args()

    logger = setup_logger()
    t_start = time.time()

    assert args.input_file.exists(), f"Missing feature file: {args.input_file}"
    df_raw = pd.read_parquet(args.input_file)

    target_col = "label_year12" if args.stage == 3 else f"label_year{args.stage * 4}"
    assert target_col in df_raw.columns, f"Missing target column '{target_col}' in {args.input_file}"

    eval_mask = (~df_raw["is_baseline_2010"]) & (df_raw[target_col].notna())
    df_eval = df_raw[eval_mask].copy().reset_index(drop=True)
    df_eval[target_col] = df_eval[target_col].astype(int)

    all_features = [c for c in (LIN_23_COLS + LAI_12_COLS) if c not in NON_FEATURE_COLS]
    for col in all_features:
        assert col in df_eval.columns, f"Expected feature column missing: {col}"
    cat_feature_set = {
        c for c in all_features if df_eval[c].dtype == "object" or str(df_eval[c].dtype) == "string" or c == "industry"
    }
    num_cols = [c for c in all_features if c not in cat_feature_set]

    logger.info(
        f"Loaded {args.input_file} | Stage {args.stage} target='{target_col}' | "
        f"Evaluation cohort N={len(df_eval):,} (2011-2013 labeled records; 2010 lag records excluded)"
    )
    logger.info(
        f"Feature inventory: {len(all_features)} total ({len(num_cols)} numerical, "
        f"{len(cat_feature_set)} categorical: {sorted(cat_feature_set)})"
    )

    corr_mat, df_pairs = detect_high_correlations(
        df_eval=df_eval,
        num_cols=num_cols,
        corr_method=args.corr_method,
        corr_threshold=args.corr_threshold,
        output_path=args.corr_output,
        logger=logger,
    )

    y_all = df_eval[target_col].values.astype(int)
    cv_splits, temporal_splits = prepare_split_indices(
        df_eval=df_eval,
        target_col=target_col,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )

    step0_cv_metrics, df_imp = compute_initial_importance_ranking(
        df_eval=df_eval,
        y_all=y_all,
        all_features=all_features,
        cat_feature_set=cat_feature_set,
        cv_splits=cv_splits,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        output_path=args.imp_output,
        logger=logger,
    )

    df_hist, subsets_by_k = run_iterative_pruning(
        df_eval=df_eval,
        y_all=y_all,
        all_features=all_features,
        cat_feature_set=cat_feature_set,
        corr_mat=corr_mat,
        df_imp=df_imp,
        step0_cv_metrics=step0_cv_metrics,
        cv_splits=cv_splits,
        temporal_splits=temporal_splits,
        corr_threshold=args.corr_threshold,
        min_features=args.min_features,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        output_path=args.pruning_output,
        logger=logger,
    )

    print_console_summaries(
        df_pairs=df_pairs,
        df_imp=df_imp,
        df_hist=df_hist,
        subsets_by_k=subsets_by_k,
        corr_threshold=args.corr_threshold,
        min_features=args.min_features,
    )
    logger.info(f"Completed feature selection pipeline in {time.time() - t_start:.2f} seconds.")


if __name__ == "__main__":
    main()
