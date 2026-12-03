#!/usr/bin/env python3
"""
src/07_train_lai_comparison.py

Performs an apples-to-apples ablation study comparing predictive performance between:
  1. Baseline (`Lin_23`): Original 23 Lin (2015) bibliometric features
  2. Enhanced (`Lin_23 + Lai_12`): Combined 35 features (+12 Lai et al., 2026 indicators)

Evaluates our top three gradient-boosted and tree ensemble models:
  - RandomForestClassifier(n_estimators=200, random_state=42)
  - LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
  - XGBClassifier(n_estimators=200, learning_rate=0.05, eval_metric='logloss', random_state=42)

Uses the exact same Balanced training regime (RandomUnderSampler 1:1 on training splits
only; validation/test sets are NEVER balanced), preprocessing pipeline (SimpleImputer
median + StandardScaler + OneHotEncoder fitted strictly inside training folds/splits),
and evaluation protocols as src/05_train_baseline_models.py:
  - Protocol A: 10-Fold Stratified Cross-Validation (pooled evaluation cohort)
  - Protocol B: Temporal Out-of-Year Holdout Splits (2011 -> 2012, 2012 -> 2013)

Outputs:
  - data/processed/model_evaluation_lai_comparison.csv
  - Console side-by-side ablation table (with vs. without Lai indicators & exact deltas)
  - Console Top 15 Feature Importances (by Gain) from the enhanced XGBoost model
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
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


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


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("07_train_lai_comparison")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


class RandomUnderSampler:
    """
    Exact functional equivalent of imblearn.under_sampling.RandomUnderSampler(sampling_strategy=1.0)
    implemented natively to preserve parity with src/05_train_baseline_models.py.
    """

    def __init__(self, sampling_strategy: float = 1.0, random_state: int = 42):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state

    def fit_resample(self, X: pd.DataFrame, y: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
        rng = np.random.RandomState(self.random_state)
        y_arr = np.asarray(y)
        idx_0 = np.where(y_arr == 0)[0]
        idx_1 = np.where(y_arr == 1)[0]
        n_0, n_1 = len(idx_0), len(idx_1)

        if n_0 <= n_1:
            n_maj_keep = int(n_0 / self.sampling_strategy)
            idx_1_sub = rng.choice(idx_1, size=min(n_1, n_maj_keep), replace=False)
            idx_sampled = np.sort(np.concatenate([idx_0, idx_1_sub]))
        else:
            n_maj_keep = int(n_1 / self.sampling_strategy)
            idx_0_sub = rng.choice(idx_0, size=min(n_0, n_maj_keep), replace=False)
            idx_sampled = np.sort(np.concatenate([idx_0_sub, idx_1]))

        return X.iloc[idx_sampled].reset_index(drop=True), y_arr[idx_sampled]


def compute_evaluation_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    """Computes Accuracy, Macro F1, Class-0/1 Precision/Recall/F1, and ROC-AUC."""
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    p0, p1 = float(p[0]), float(p[1])
    r0, r1 = float(r[0]), float(r[1])
    f1_0, f1_1 = float(f1[0]), float(f1[1])
    macro_f1 = float((f1_0 + f1_1) / 2.0)

    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "f1_class1": f1_1,
        "f1_class0": f1_0,
        "precision_class1": p1,
        "recall_class1": r1,
        "precision_class0": p0,
        "recall_class0": r0,
        "roc_auc": roc_auc,
    }


def build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """
    Leak-free ColumnTransformer strictly replicating src/05_train_baseline_models.py:
      - Numeric: SimpleImputer(strategy='median') + StandardScaler()
      - Categorical: OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def get_models(random_state: int = 42, n_jobs: int = -1) -> Dict[str, Any]:
    """Exact same model hyperparameters as src/05_train_baseline_models.py."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=n_jobs
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200, learning_rate=0.05, random_state=random_state, verbose=-1, n_jobs=n_jobs
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, learning_rate=0.05, eval_metric="logloss", random_state=random_state, n_jobs=n_jobs
        ),
    }


def extract_clean_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Extracts human-readable feature names from fitted ColumnTransformer."""
    names = []
    for raw_name in preprocessor.get_feature_names_out():
        if raw_name.startswith("num__"):
            names.append(raw_name[5:])
        elif raw_name.startswith("cat__"):
            names.append(raw_name[5:])
        else:
            names.append(raw_name)
    return names


def evaluate_feature_set(
    df_eval: pd.DataFrame,
    feature_set_name: str,
    feature_cols: List[str],
    target_col: str,
    models: Dict[str, Any],
    n_splits: int,
    random_state: int,
    logger: logging.Logger,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Runs Protocol A (10-Fold CV) and Protocol B (Temporal Holdout) under Balanced Regime."""
    cat_cols = [c for c in feature_cols if df_eval[c].dtype == "object" or c == "industry"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    logger.info("-" * 80)
    logger.info(
        f"EVALUATING FEATURE SET: [{feature_set_name}] "
        f"({len(feature_cols)} features: {len(num_cols)} num, {len(cat_cols)} cat)"
    )
    logger.info("-" * 80)

    results: List[Dict[str, Any]] = []
    xgb_gain_accum: Dict[str, List[float]] = collections.defaultdict(list)

    # -------------------------------------------------------------------------
    # Protocol A: 10-Fold Stratified Cross-Validation
    # -------------------------------------------------------------------------
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits_a = list(skf.split(df_eval, df_eval[target_col]))

    for model_name, base_clf in models.items():
        t0 = time.time()
        fold_metrics = []

        for fold_idx, (train_idx, val_idx) in enumerate(splits_a):
            df_tr = df_eval.iloc[train_idx]
            df_va = df_eval.iloc[val_idx]

            y_tr_raw = df_tr[target_col].values.astype(int)
            y_va = df_va[target_col].values.astype(int)

            rus = RandomUnderSampler(sampling_strategy=1.0, random_state=random_state + fold_idx)
            df_tr_res, y_tr_bal = rus.fit_resample(df_tr[feature_cols], y_tr_raw)

            prep = build_preprocessor(num_cols, cat_cols)
            X_tr = prep.fit_transform(df_tr_res)
            X_va = prep.transform(df_va[feature_cols])

            clf = clone(base_clf)
            clf.fit(X_tr, y_tr_bal)

            y_pred = clf.predict(X_va)
            y_prob = clf.predict_proba(X_va)[:, 1]
            fold_metrics.append(compute_evaluation_metrics(y_va, y_pred, y_prob))

            # Collect XGBoost Gain importances across all CV folds
            if model_name == "XGBoost":
                feat_names = extract_clean_feature_names(prep)
                gain_dict = clf.get_booster().get_score(importance_type="gain")
                for idx, fname in enumerate(feat_names):
                    xgb_gain_accum[fname].append(float(gain_dict.get(f"f{idx}", 0.0)))

        elapsed = time.time() - t0
        metric_keys = list(fold_metrics[0].keys())
        mean_m = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in metric_keys}
        std_m = {k: float(np.std([fm[k] for fm in fold_metrics])) for k in metric_keys}

        logger.info(
            f"  [10-Fold CV] {model_name:<12} | Acc={mean_m['accuracy']:.4f} | "
            f"MacroF1={mean_m['macro_f1']:.4f} | F1_Aband={mean_m['f1_class0']:.4f} | "
            f"AUC={mean_m['roc_auc']:.4f} ({elapsed:.1f}s)"
        )

        results.append({
            "protocol": "10-Fold CV",
            "feature_set": feature_set_name,
            "num_features": len(feature_cols),
            "model_name": model_name,
            "split_type": "cv_mean",
            **mean_m,
            "train_time_sec": round(elapsed, 2),
        })
        results.append({
            "protocol": "10-Fold CV",
            "feature_set": feature_set_name,
            "num_features": len(feature_cols),
            "model_name": model_name,
            "split_type": "cv_std",
            **std_m,
            "train_time_sec": 0.0,
        })

    # -------------------------------------------------------------------------
    # Protocol B: Temporal Out-of-Year Holdout Splits (2011 -> 2012, 2012 -> 2013)
    # -------------------------------------------------------------------------
    temporal_exps = [
        ("2011->2012", "2011", "2012"),
        ("2012->2013", "2012", "2013"),
    ]

    for exp_name, tr_yr, te_yr in temporal_exps:
        df_tr_full = df_eval[df_eval["grant_year"].astype(str) == tr_yr].copy()
        df_te_full = df_eval[df_eval["grant_year"].astype(str) == te_yr].copy()

        # Replicate internal 80/20 split identically to src/05_train_baseline_models.py
        df_tr_int, _ = train_test_split(
            df_tr_full,
            test_size=0.20,
            stratify=df_tr_full[target_col],
            random_state=random_state,
        )

        y_tr_raw = df_tr_int[target_col].values.astype(int)
        y_te = df_te_full[target_col].values.astype(int)

        rus = RandomUnderSampler(sampling_strategy=1.0, random_state=random_state)
        df_tr_res, y_tr_bal = rus.fit_resample(df_tr_int[feature_cols], y_tr_raw)

        prep = build_preprocessor(num_cols, cat_cols)
        X_tr = prep.fit_transform(df_tr_res)
        X_te = prep.transform(df_te_full[feature_cols])

        for model_name, base_clf in models.items():
            t0 = time.time()
            clf = clone(base_clf)
            clf.fit(X_tr, y_tr_bal)
            elapsed = time.time() - t0

            y_pred = clf.predict(X_te)
            y_prob = clf.predict_proba(X_te)[:, 1]
            m = compute_evaluation_metrics(y_te, y_pred, y_prob)

            logger.info(
                f"  [{exp_name}] {model_name:<12} | Acc={m['accuracy']:.4f} | "
                f"MacroF1={m['macro_f1']:.4f} | F1_Aband={m['f1_class0']:.4f} | "
                f"AUC={m['roc_auc']:.4f} ({elapsed:.1f}s)"
            )
            results.append({
                "protocol": exp_name,
                "feature_set": feature_set_name,
                "num_features": len(feature_cols),
                "model_name": model_name,
                "split_type": "holdout_test",
                **m,
                "train_time_sec": round(elapsed, 2),
            })

    avg_xgb_gain = {k: float(np.mean(v)) for k, v in xgb_gain_accum.items()}
    return results, avg_xgb_gain


def print_ablation_summary(df_res: pd.DataFrame, xgb_gain: Dict[str, float]) -> None:
    """Prints clean side-by-side comparison table and Top 15 XGBoost Gain importances."""
    sub = df_res[df_res["split_type"].isin(["cv_mean", "holdout_test"])].copy()

    print("\n" + "=" * 124)
    print("           ABLATION COMPARISON: LIN (2015) 23 FEATURES vs. LIN (23) + LAI ET AL. (2026) 12 FEATURES (BALANCED)")
    print("=" * 124)
    print(
        f"{'Protocol':<11} | {'Model':<12} | {'Set':<13} | {'Acc':>6} | {'MacroF1':>7} | "
        f"{'F1_Mnt':>6} | {'F1_Abd':>6} | {'P_Abd':>6} | {'R_Abd':>6} | {'ROC-AUC':>7} || "
        f"{'ΔAcc':>7} | {'ΔMacF1':>7} | {'ΔF1_M':>7} | {'ΔF1_A':>7} | {'ΔAUC':>7}"
    )
    print("-" * 124)

    protocols = ["10-Fold CV", "2011->2012", "2012->2013"]
    models_order = ["RandomForest", "LightGBM", "XGBoost"]

    for prot in protocols:
        for mod in models_order:
            r_base = sub[(sub["protocol"] == prot) & (sub["model_name"] == mod) & (sub["feature_set"] == "Lin_23")]
            r_enh = sub[(sub["protocol"] == prot) & (sub["model_name"] == mod) & (sub["feature_set"] == "Lin_23+Lai_12")]
            if r_base.empty or r_enh.empty:
                continue
            b = r_base.iloc[0]
            e = r_enh.iloc[0]

            d_acc = e["accuracy"] - b["accuracy"]
            d_mf1 = e["macro_f1"] - b["macro_f1"]
            d_f1m = e["f1_class1"] - b["f1_class1"]
            d_f1a = e["f1_class0"] - b["f1_class0"]
            d_auc = e["roc_auc"] - b["roc_auc"]

            print(
                f"{prot:<11} | {mod:<12} | {'Lin_23':<13} | "
                f"{b['accuracy']:>6.4f} | {b['macro_f1']:>7.4f} | {b['f1_class1']:>6.4f} | {b['f1_class0']:>6.4f} | "
                f"{b['precision_class0']:>6.4f} | {b['recall_class0']:>6.4f} | {b['roc_auc']:>7.4f} || "
                f"{'':>7} | {'':>7} | {'':>7} | {'':>7} | {'':>7}"
            )
            print(
                f"{'':<11} | {'':<12} | {'Lin_23+Lai_12':<13} | "
                f"{e['accuracy']:>6.4f} | {e['macro_f1']:>7.4f} | {e['f1_class1']:>6.4f} | {e['f1_class0']:>6.4f} | "
                f"{e['precision_class0']:>6.4f} | {e['recall_class0']:>6.4f} | {e['roc_auc']:>7.4f} || "
                f"{d_acc:>+7.4f} | {d_mf1:>+7.4f} | {d_f1m:>+7.4f} | {d_f1a:>+7.4f} | {d_auc:>+7.4f}"
            )
        print("-" * 124)

    # Top 15 Feature Importances (by Gain) from Enhanced XGBoost
    print("\n" + "=" * 82)
    print("   TOP 15 FEATURE IMPORTANCES BY GAIN — ENHANCED XGBOOST (Lin_23 + Lai_12, 10-Fold CV Avg)")
    print("=" * 82)
    sorted_imp = sorted(xgb_gain.items(), key=lambda kv: kv[1], reverse=True)
    tot_gain = sum(v for _, v in sorted_imp) or 1.0
    lai_set = set(LAI_12_COLS)
    print(f"{'Rank':>4} | {'Feature Name':<34} | {'Source':<10} | {'Mean Gain':>12} | {'Gain Share':>10}")
    print("-" * 82)
    for rank, (fname, gain_val) in enumerate(sorted_imp[:15], 1):
        src = "Lai (2026)" if fname in lai_set else "Lin (2015)"
        share = gain_val / tot_gain * 100.0
        print(f"{rank:>4} | {fname:<34} | {src:<10} | {gain_val:>12.4f} | {share:>9.2f}%")
    print("=" * 82 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Ablation evaluation: Lin_23 vs Lin_23+Lai_12")
    parser.add_argument("--input-file", type=Path, default=Path("data/processed/lin_plus_lai_features.parquet"))
    parser.add_argument("--output-file", type=Path, default=Path("data/processed/model_evaluation_lai_comparison.csv"))
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    logger = setup_logger()
    t_start = time.time()

    assert args.input_file.exists(), f"Missing dataset: {args.input_file}"
    df_raw = pd.read_parquet(args.input_file)
    target_col = "label_year12" if args.stage == 3 else f"label_year{args.stage * 4}"
    assert target_col in df_raw.columns, f"Missing target column: {target_col}"

    eval_mask = (~df_raw["is_baseline_2010"]) & (df_raw[target_col].notna())
    df_eval = df_raw[eval_mask].copy()
    df_eval[target_col] = df_eval[target_col].astype(int)

    logger.info(f"Loaded {args.input_file}: evaluation sample N={len(df_eval):,} patents")
    for c in LIN_23_COLS + LAI_12_COLS:
        assert c in df_eval.columns, f"Expected feature column missing: {c}"

    models = get_models(random_state=args.random_state, n_jobs=args.n_jobs)

    res_base, _ = evaluate_feature_set(
        df_eval=df_eval,
        feature_set_name="Lin_23",
        feature_cols=LIN_23_COLS,
        target_col=target_col,
        models=models,
        n_splits=args.n_splits,
        random_state=args.random_state,
        logger=logger,
    )

    res_enh, xgb_gain_enh = evaluate_feature_set(
        df_eval=df_eval,
        feature_set_name="Lin_23+Lai_12",
        feature_cols=LIN_23_COLS + LAI_12_COLS,
        target_col=target_col,
        models=models,
        n_splits=args.n_splits,
        random_state=args.random_state,
        logger=logger,
    )

    df_out = pd.DataFrame(res_base + res_enh)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.output_file, index=False)
    logger.info(f"Saved ablation evaluation results to {args.output_file} ({len(df_out)} rows)")

    print_ablation_summary(df_out, xgb_gain_enh)
    logger.info(f"Comparison pipeline completed in {time.time() - t_start:.2f} seconds.")


if __name__ == "__main__":
    main()
