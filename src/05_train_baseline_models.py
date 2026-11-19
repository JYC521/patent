#!/usr/bin/env python3
"""
src/05_train_baseline_models.py

Comprehensive evaluation script that trains and evaluates predictive tabular ML models
on the engineered Lin (2015) 23-feature dataset.

Replicates academic baselines:
  - Chang (2010): Decision Tree (C4.5 equivalent), Bagging Decision Tree, SVM, Bagging SVM
  - Lin (2015): Naive Bayes, Bagging Naive Bayes, SVM, Bagging SVM
Incorporates modern competitive baselines:
  - Random Forest, LightGBM, XGBoost

Evaluates models under two training sampling regimes:
  - Condition 1: Natural / Empirical class distribution (~66.5% Maintained vs 33.5% Abandoned)
  - Condition 2: Balanced Sampling (1:1 Ratio via random undersampling on training set only)

Evaluates under two rigorous protocols:
  - Protocol A: 10-Fold Stratified Cross-Validation on pooled evaluation cohort (2011-2013)
  - Protocol B: Temporal Out-of-Year Holdout (Exp 1: 2011 -> 2012, Exp 2: 2012 -> 2013)

Outputs:
  - data/processed/model_evaluation_results.csv (comprehensive summary metrics)
  - data/processed/model_evaluation_cv_folds.csv (detailed individual fold metrics)
  - Formatted console summaries comparing Base vs. Bagging, Natural vs. Balanced, Traditional vs. Modern GBDTs
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


# -----------------------------------------------------------------------------
# Structured Logging Setup
# -----------------------------------------------------------------------------
def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("05_train_baseline_models")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


# -----------------------------------------------------------------------------
# Dependency-Free Balanced Sampler (Python 3.8 compatible)
# -----------------------------------------------------------------------------
class RandomUnderSampler:
    """
    Exact functional equivalent of imblearn.under_sampling.RandomUnderSampler(sampling_strategy=1.0)
    implemented natively to eliminate external dependency incompatibilities with Python 3.8.
    """

    def __init__(self, sampling_strategy: float = 1.0, random_state: int = 42):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state

    def fit_resample(
        self, X: Any, y: Any
    ) -> Tuple[Any, Any]:
        """
        Downsamples the majority class to match the minority class at the requested ratio.
        Works seamlessly with pandas DataFrame/Series and numpy ndarrays.
        """
        rng = np.random.RandomState(self.random_state)
        y_arr = np.asarray(y)
        idx_0 = np.where(y_arr == 0)[0]
        idx_1 = np.where(y_arr == 1)[0]
        n_0 = len(idx_0)
        n_1 = len(idx_1)

        if n_0 <= n_1:
            # Class 0 is minority; downsample Class 1
            n_maj_keep = int(n_0 / self.sampling_strategy)
            idx_1_sub = rng.choice(idx_1, size=min(n_1, n_maj_keep), replace=False)
            idx_sampled = np.sort(np.concatenate([idx_0, idx_1_sub]))
        else:
            # Class 1 is minority; downsample Class 0
            n_maj_keep = int(n_1 / self.sampling_strategy)
            idx_0_sub = rng.choice(idx_0, size=min(n_0, n_maj_keep), replace=False)
            idx_sampled = np.sort(np.concatenate([idx_0_sub, idx_1]))

        if hasattr(X, "iloc"):
            X_res = X.iloc[idx_sampled].reset_index(drop=True)
        else:
            X_res = X[idx_sampled]

        if hasattr(y, "iloc"):
            y_res = y.iloc[idx_sampled].reset_index(drop=True)
        else:
            y_res = y_arr[idx_sampled]

        return X_res, y_res


# -----------------------------------------------------------------------------
# Evaluation Metric Computation
# -----------------------------------------------------------------------------
def compute_evaluation_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    """
    Computes all standard classification metrics:
      - Accuracy
      - Precision, Recall, F1 for Class 1 (Maintained)
      - Precision, Recall, F1 for Class 0 (Abandoned)
      - Macro F1
      - ROC-AUC
    """
    acc = float(accuracy_score(y_true, y_pred))

    # precision, recall, f1 for both class 0 and class 1
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    p0, p1 = float(p[0]), float(p[1])
    r0, r1 = float(r[0]), float(r[1])
    f1_0, f1_1 = float(f1[0]), float(f1[1])
    macro_f1 = float((f1_0 + f1_1) / 2.0)

    try:
        if len(np.unique(y_true)) > 1:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        else:
            roc_auc = float("nan")
    except Exception:
        roc_auc = float("nan")

    return {
        "accuracy": acc,
        "precision_class1": p1,
        "recall_class1": r1,
        "f1_class1": f1_1,
        "precision_class0": p0,
        "recall_class0": r0,
        "f1_class0": f1_0,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
    }


# -----------------------------------------------------------------------------
# Preprocessor Construction
# -----------------------------------------------------------------------------
def build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """
    Builds a leak-free ColumnTransformer:
      - Numeric: SimpleImputer(median) + StandardScaler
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


# -----------------------------------------------------------------------------
# Model Factory
# -----------------------------------------------------------------------------
def get_model_definitions(
    svm_max_samples: Optional[int] = 5000,
    bagging_svm_max_samples: int = 2000,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    """
    Instantiates all baseline and modern classifiers.
    """
    models = {
        # 1. Decision Tree (C4.5 equivalent)
        "DecisionTree": DecisionTreeClassifier(
            criterion="entropy", min_samples_leaf=5, random_state=random_state
        ),
        # 2. Bagging Decision Tree (Chang 2010 baseline)
        "Bagging_DT": BaggingClassifier(
            estimator=DecisionTreeClassifier(
                criterion="entropy", min_samples_leaf=5, random_state=random_state
            ),
            n_estimators=15,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        # 3. Naive Bayes
        "NaiveBayes": GaussianNB(),
        # 4. Bagging Naive Bayes (Lin 2015 baseline)
        "Bagging_NB": BaggingClassifier(
            estimator=GaussianNB(),
            n_estimators=15,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        # 5. Support Vector Machine (RBF kernel)
        "SVM_RBF": SVC(
            kernel="rbf",
            probability=True,
            cache_size=1000,
            random_state=random_state,
        ),
        # 6. Bagging SVM (Chang 2010 / Lin 2015 baseline)
        "Bagging_SVM": BaggingClassifier(
            estimator=SVC(
                kernel="rbf",
                probability=True,
                cache_size=500,
                random_state=random_state,
            ),
            n_estimators=15,
            max_samples=bagging_svm_max_samples,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        # 7. Modern Baselines: Random Forest
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=n_jobs
        ),
    }

    if LGBMClassifier is not None:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=random_state,
            verbose=-1,
            n_jobs=n_jobs,
        )

    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=n_jobs,
        )

    return models


# -----------------------------------------------------------------------------
# Train and Evaluate Helper
# -----------------------------------------------------------------------------
def train_and_predict(
    model: Any,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    svm_max_samples: Optional[int] = 5000,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, Any]:
    """
    Fits a model (applying stratified subsampling for base SVM if requested to prevent
    O(N^3) explosion on 36,000 samples) and returns predictions, predicted probabilities,
    fit time, and the fitted model.
    """
    clf = clone(model)
    t0 = time.time()

    # Stratified subsampling for base SVM if training set exceeds svm_max_samples
    if (
        model_name == "SVM_RBF"
        and svm_max_samples is not None
        and svm_max_samples > 0
        and len(X_train) > svm_max_samples
    ):
        sub_idx, _ = train_test_split(
            np.arange(len(X_train)),
            train_size=svm_max_samples,
            stratify=y_train,
            random_state=random_state,
        )
        X_fit = X_train[sub_idx]
        y_fit = y_train[sub_idx]
    else:
        X_fit = X_train
        y_fit = y_train

    # Guard against max_samples > len(X_fit) for BaggingClassifier
    if (
        hasattr(clf, "max_samples")
        and clf.max_samples is not None
        and isinstance(clf.max_samples, int)
        and clf.max_samples > len(X_fit)
    ):
        clf.max_samples = len(X_fit)

    clf.fit(X_fit, y_fit)
    train_time = time.time() - t0

    y_pred = clf.predict(X_test)
    if hasattr(clf, "predict_proba"):
        y_prob = clf.predict_proba(X_test)[:, 1]
    elif hasattr(clf, "decision_function"):
        df_score = clf.decision_function(X_test)
        y_prob = 1.0 / (1.0 + np.exp(-df_score))
    else:
        y_prob = y_pred.astype(float)

    return y_pred, y_prob, train_time, clf


# -----------------------------------------------------------------------------
# Protocol A: 10-Fold Stratified Cross-Validation
# -----------------------------------------------------------------------------
def run_protocol_a_cv(
    df: pd.DataFrame,
    feature_cols: List[str],
    num_cols: List[str],
    cat_cols: List[str],
    target_col: str,
    model_dict: Dict[str, Any],
    n_splits: int = 10,
    svm_max_samples: Optional[int] = 5000,
    random_state: int = 42,
    logger: Optional[logging.Logger] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Runs Protocol A: 10-Fold Stratified Cross-Validation on the pooled evaluation cohort.
    Evaluates each model under both Natural and Balanced training conditions.
    """
    if logger is None:
        logger = logging.getLogger("05_train_baseline_models")

    logger.info("=" * 80)
    logger.info(f"STARTING PROTOCOL A: {n_splits}-FOLD STRATIFIED CROSS-VALIDATION")
    logger.info(f"Cohort Size: {len(df):,} patents | Features: {len(feature_cols)}")
    logger.info("=" * 80)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_results: List[Dict[str, Any]] = []
    summary_results: List[Dict[str, Any]] = []

    sampling_conditions = ["Natural", "Balanced"]

    for cond in sampling_conditions:
        logger.info(f"\n>>> Running Protocol A under Training Condition: [{cond}]")

        for model_name, model in model_dict.items():
            logger.info(f"  Training Model: {model_name:<15} ({n_splits} folds)...")
            fold_metrics_list = []
            total_train_time = 0.0

            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(df, df[target_col])):
                df_train = df.iloc[train_idx].copy()
                df_val = df.iloc[val_idx].copy()

                y_train_raw = df_train[target_col].values.astype(int)
                y_val = df_val[target_col].values.astype(int)

                # Build preprocessor
                preprocessor = build_preprocessor(num_cols, cat_cols)

                if cond == "Balanced":
                    # Downsample majority class strictly on training fold
                    rus = RandomUnderSampler(sampling_strategy=1.0, random_state=random_state + fold_idx)
                    df_train_res, y_train = rus.fit_resample(df_train[feature_cols], y_train_raw)
                    preprocessor.fit(df_train_res)
                    X_train_trans = preprocessor.transform(df_train_res)
                else:
                    preprocessor.fit(df_train[feature_cols])
                    X_train_trans = preprocessor.transform(df_train[feature_cols])
                    y_train = y_train_raw

                # Test/val set remains unmodified and evaluated against true distribution
                X_val_trans = preprocessor.transform(df_val[feature_cols])

                y_pred, y_prob, train_time, _ = train_and_predict(
                    model=model,
                    model_name=model_name,
                    X_train=X_train_trans,
                    y_train=y_train,
                    X_test=X_val_trans,
                    svm_max_samples=svm_max_samples,
                    random_state=random_state + fold_idx,
                )
                total_train_time += train_time

                metrics = compute_evaluation_metrics(y_val, y_pred, y_prob)

                fold_record = {
                    "protocol": "Protocol A (10-Fold CV)",
                    "experiment": "10-Fold Stratified CV",
                    "sampling_condition": cond,
                    "model_name": model_name,
                    "fold": fold_idx + 1,
                    "train_size": len(y_train),
                    "test_size": len(y_val),
                    **metrics,
                    "train_time_sec": round(train_time, 3),
                }
                fold_results.append(fold_record)
                fold_metrics_list.append(metrics)

            # Compute mean and standard deviation across folds
            metric_keys = [
                "accuracy",
                "precision_class1",
                "recall_class1",
                "f1_class1",
                "precision_class0",
                "recall_class0",
                "f1_class0",
                "macro_f1",
                "roc_auc",
            ]

            mean_record = {
                "protocol": "Protocol A (10-Fold CV)",
                "experiment": "10-Fold Stratified CV",
                "sampling_condition": cond,
                "model_name": model_name,
                "split_type": "cv_mean",
                "train_size": int(np.mean([r["train_size"] for r in fold_results[-n_splits:]])),
                "test_size": int(np.mean([r["test_size"] for r in fold_results[-n_splits:]])),
                "total_train_time_sec": round(total_train_time, 2),
            }
            std_record = {
                "protocol": "Protocol A (10-Fold CV)",
                "experiment": "10-Fold Stratified CV",
                "sampling_condition": cond,
                "model_name": model_name,
                "split_type": "cv_std",
                "train_size": 0,
                "test_size": 0,
                "total_train_time_sec": 0.0,
            }

            for k in metric_keys:
                vals = [m[k] for m in fold_metrics_list if not np.isnan(m[k])]
                mean_record[k] = float(np.mean(vals)) if vals else float("nan")
                std_record[k] = float(np.std(vals)) if vals else float("nan")

            summary_results.append(mean_record)
            summary_results.append(std_record)

            logger.info(
                f"    -> {model_name:<14} | Acc: {mean_record['accuracy']:.4f}±{std_record['accuracy']:.4f} | "
                f"F1(Macro): {mean_record['macro_f1']:.4f}±{std_record['macro_f1']:.4f} | "
                f"ROC-AUC: {mean_record['roc_auc']:.4f}±{std_record['roc_auc']:.4f} | "
                f"Rec(Aband): {mean_record['recall_class0']:.4f}±{std_record['recall_class0']:.4f}"
            )

    return fold_results, summary_results


# -----------------------------------------------------------------------------
# Protocol B: Temporal Out-of-Year Holdout Evaluation
# -----------------------------------------------------------------------------
def run_protocol_b_temporal(
    df: pd.DataFrame,
    feature_cols: List[str],
    num_cols: List[str],
    cat_cols: List[str],
    target_col: str,
    model_dict: Dict[str, Any],
    svm_max_samples: Optional[int] = 5000,
    random_state: int = 42,
    logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """
    Runs Protocol B: Temporal Out-of-Year Holdout Evaluation (Lin 2015 Setup):
      - Experiment 1: Train on 2011 (with 80/20 internal val split), Test on 2012
      - Experiment 2: Train on 2012 (with 80/20 internal val split), Test on 2013
    Evaluated under both Natural and Balanced training conditions.
    """
    if logger is None:
        logger = logging.getLogger("05_train_baseline_models")

    logger.info("\n" + "=" * 80)
    logger.info("STARTING PROTOCOL B: TEMPORAL OUT-OF-YEAR HOLDOUT EVALUATION")
    logger.info("=" * 80)

    temporal_experiments = [
        {"exp_name": "Exp 1: 2011 -> 2012", "train_year": "2011", "test_year": "2012"},
        {"exp_name": "Exp 2: 2012 -> 2013", "train_year": "2012", "test_year": "2013"},
    ]

    results: List[Dict[str, Any]] = []
    sampling_conditions = ["Natural", "Balanced"]

    for exp in temporal_experiments:
        exp_name = exp["exp_name"]
        train_year = exp["train_year"]
        test_year = exp["test_year"]

        df_train_full = df[df["grant_year"] == train_year].copy()
        df_test_full = df[df["grant_year"] == test_year].copy()

        logger.info(f"\n>>> Protocol B: {exp_name}")
        logger.info(
            f"  Train Set ({train_year}): {len(df_train_full):,} records "
            f"({np.mean(df_train_full[target_col] == 1)*100:.1f}% Maintained)"
        )
        logger.info(
            f"  Test Set  ({test_year}): {len(df_test_full):,} records "
            f"({np.mean(df_test_full[target_col] == 1)*100:.1f}% Maintained)"
        )

        # Internal 80/20 train/validation split within the training year
        df_train_internal, df_val_internal = train_test_split(
            df_train_full,
            test_size=0.20,
            stratify=df_train_full[target_col],
            random_state=random_state,
        )

        for cond in sampling_conditions:
            logger.info(f"  --- Sampling Condition: [{cond}] ---")

            for model_name, model in model_dict.items():
                preprocessor = build_preprocessor(num_cols, cat_cols)

                y_train_raw = df_train_internal[target_col].values.astype(int)
                y_val = df_val_internal[target_col].values.astype(int)
                y_test = df_test_full[target_col].values.astype(int)

                if cond == "Balanced":
                    rus = RandomUnderSampler(sampling_strategy=1.0, random_state=random_state)
                    df_train_res, y_train = rus.fit_resample(df_train_internal[feature_cols], y_train_raw)
                    preprocessor.fit(df_train_res)
                    X_train_trans = preprocessor.transform(df_train_res)
                else:
                    preprocessor.fit(df_train_internal[feature_cols])
                    X_train_trans = preprocessor.transform(df_train_internal[feature_cols])
                    y_train = y_train_raw

                X_val_trans = preprocessor.transform(df_val_internal[feature_cols])
                X_test_trans = preprocessor.transform(df_test_full[feature_cols])

                # Train model on internal train split and evaluate directly on test and val
                y_pred_test, y_prob_test, train_time, fitted_clf = train_and_predict(
                    model=model,
                    model_name=model_name,
                    X_train=X_train_trans,
                    y_train=y_train,
                    X_test=X_test_trans,
                    svm_max_samples=svm_max_samples,
                    random_state=random_state,
                )

                # Validation predictions from the fitted model
                y_pred_val = fitted_clf.predict(X_val_trans)
                if hasattr(fitted_clf, "predict_proba"):
                    y_prob_val = fitted_clf.predict_proba(X_val_trans)[:, 1]
                elif hasattr(fitted_clf, "decision_function"):
                    df_score = fitted_clf.decision_function(X_val_trans)
                    y_prob_val = 1.0 / (1.0 + np.exp(-df_score))
                else:
                    y_prob_val = y_pred_val.astype(float)

                val_metrics = compute_evaluation_metrics(y_val, y_pred_val, y_prob_val)
                test_metrics = compute_evaluation_metrics(y_test, y_pred_test, y_prob_test)

                # Record internal validation result
                val_record = {
                    "protocol": "Protocol B (Temporal Holdout)",
                    "experiment": exp_name,
                    "sampling_condition": cond,
                    "model_name": model_name,
                    "split_type": "val_internal_80_20",
                    "train_size": len(y_train),
                    "test_size": len(y_val),
                    **val_metrics,
                    "train_time_sec": round(train_time, 3),
                }
                results.append(val_record)

                # Record holdout test result
                test_record = {
                    "protocol": "Protocol B (Temporal Holdout)",
                    "experiment": exp_name,
                    "sampling_condition": cond,
                    "model_name": model_name,
                    "split_type": "holdout_test",
                    "train_size": len(y_train),
                    "test_size": len(y_test),
                    **test_metrics,
                    "train_time_sec": round(train_time, 3),
                }
                results.append(test_record)

                logger.info(
                    f"    {model_name:<14} | Test Acc: {test_metrics['accuracy']:.4f} | "
                    f"Macro F1: {test_metrics['macro_f1']:.4f} | ROC-AUC: {test_metrics['roc_auc']:.4f} | "
                    f"Rec(Aband): {test_metrics['recall_class0']:.4f} | Rec(Maint): {test_metrics['recall_class1']:.4f}"
                )

    return results


# -----------------------------------------------------------------------------
# Formatted Console Summary Printers
# -----------------------------------------------------------------------------
def print_comparison_tables(df_results: pd.DataFrame) -> None:
    """
    Renders structured ASCII comparison tables:
      1. Base Learners vs. Bagging Ensembles (Chang 2010 / Lin 2015 variance reduction gains)
      2. Natural Distribution vs. Balanced Sampling (Precision-Recall trade-off on abandonment)
      3. Traditional Baselines vs. Modern Gradient Boosted Decision Trees (GBDTs)
    """
    print("\n" + "=" * 90)
    print("                     COMPREHENSIVE BASELINE EVALUATION SUMMARY")
    print("=" * 90)

    # Filter to Protocol A cv_mean records
    df_cv = df_results[
        (df_results["protocol"] == "Protocol A (10-Fold CV)")
        & (df_results["split_type"] == "cv_mean")
    ].copy()

    # Filter to Protocol B holdout test records
    df_b = df_results[
        (df_results["protocol"] == "Protocol B (Temporal Holdout)")
        & (df_results["split_type"] == "holdout_test")
    ].copy()

    # -------------------------------------------------------------------------
    # 1. Base Learners vs. Bagging Ensembles (Protocol A)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 90)
    print("TABLE 1: BASE LEARNERS vs. BAGGING ENSEMBLES (Protocol A: 10-Fold CV)")
    print("Validating Variance Reduction Gains from Breiman (1996), Chang (2010) & Lin (2015)")
    print("-" * 90)
    print(
        f"{'Condition':<10} | {'Base Model':<14} | {'Bagged Model':<14} | "
        f"{'Base Acc':<8} | {'Bag Acc':<8} | {'Acc Δ':<7} | "
        f"{'Base AUC':<8} | {'Bag AUC':<8} | {'AUC Δ':<7} | {'Macro F1 Δ':<10}"
    )
    print("-" * 90)

    pairs = [
        ("DecisionTree", "Bagging_DT"),
        ("NaiveBayes", "Bagging_NB"),
        ("SVM_RBF", "Bagging_SVM"),
    ]

    for cond in ["Natural", "Balanced"]:
        df_cond = df_cv[df_cv["sampling_condition"] == cond].set_index("model_name")
        for base_m, bag_m in pairs:
            if base_m in df_cond.index and bag_m in df_cond.index:
                b_row = df_cond.loc[base_m]
                g_row = df_cond.loc[bag_m]

                acc_b = b_row["accuracy"]
                acc_g = g_row["accuracy"]
                acc_delta = acc_g - acc_b

                auc_b = b_row["roc_auc"]
                auc_g = g_row["roc_auc"]
                auc_delta = auc_g - auc_b

                f1_b = b_row["macro_f1"]
                f1_g = g_row["macro_f1"]
                f1_delta = f1_g - f1_b

                print(
                    f"{cond:<10} | {base_m:<14} | {bag_m:<14} | "
                    f"{acc_b:.4f}   | {acc_g:.4f}   | {acc_delta:+.4f} | "
                    f"{auc_b:.4f}   | {auc_g:.4f}   | {auc_delta:+.4f} | {f1_delta:+.4f}"
                )
        print("-" * 90)

    # -------------------------------------------------------------------------
    # 2. Natural Distribution vs. Balanced Sampling (Protocol A)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 90)
    print("TABLE 2: NATURAL DISTRIBUTION vs. BALANCED SAMPLING (Protocol A: 10-Fold CV)")
    print("Trade-off Analysis: Abandoned Patent Recall (Class 0) vs. Overall Accuracy")
    print("-" * 90)
    print(
        f"{'Model':<14} | {'Regime':<8} | {'Accuracy':<8} | {'Macro F1':<8} | "
        f"{'Rec(Aband)':<10} | {'Prec(Aband)':<11} | {'Rec(Maint)':<10} | {'ROC-AUC':<8}"
    )
    print("-" * 90)

    models_order = [
        "DecisionTree", "Bagging_DT", "NaiveBayes", "Bagging_NB",
        "SVM_RBF", "Bagging_SVM", "RandomForest", "LightGBM", "XGBoost"
    ]

    for model_m in models_order:
        df_m = df_cv[df_cv["model_name"] == model_m]
        if len(df_m) >= 2:
            row_nat = df_m[df_m["sampling_condition"] == "Natural"].iloc[0]
            row_bal = df_m[df_m["sampling_condition"] == "Balanced"].iloc[0]

            print(
                f"{model_m:<14} | {'Natural':<8} | {row_nat['accuracy']:.4f}   | {row_nat['macro_f1']:.4f}   | "
                f"{row_nat['recall_class0']:.4f}     | {row_nat['precision_class0']:.4f}      | "
                f"{row_nat['recall_class1']:.4f}     | {row_nat['roc_auc']:.4f}"
            )
            print(
                f"{'':<14} | {'Balanced':<8} | {row_bal['accuracy']:.4f}   | {row_bal['macro_f1']:.4f}   | "
                f"{row_bal['recall_class0']:.4f}     | {row_bal['precision_class0']:.4f}      | "
                f"{row_bal['recall_class1']:.4f}     | {row_bal['roc_auc']:.4f}"
            )
            print("-" * 90)

    # -------------------------------------------------------------------------
    # 3. Traditional Baselines vs. Modern GBDTs (Protocol A & Protocol B)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 90)
    print("TABLE 3: TRADITIONAL BASELINES vs. MODERN GRADIENT BOOSTED TREES")
    print("Performance Comparison across CV and Temporal Holdout Splits (Balanced Regime)")
    print("-" * 90)
    print(
        f"{'Model':<14} | {'Model Family':<15} | {'10-Fold Acc':<11} | {'10-Fold AUC':<11} | "
        f"{'2011->2012 AUC':<14} | {'2012->2013 AUC':<14}"
    )
    print("-" * 90)

    family_map = {
        "DecisionTree": "Traditional (DT)",
        "Bagging_DT": "Chang 2010 (BagDT)",
        "NaiveBayes": "Traditional (NB)",
        "Bagging_NB": "Lin 2015 (BagNB)",
        "SVM_RBF": "Traditional (SVM)",
        "Bagging_SVM": "Chang/Lin (BagSVM)",
        "RandomForest": "Modern Ensemble",
        "LightGBM": "Modern GBDT",
        "XGBoost": "Modern GBDT",
    }

    for model_m in models_order:
        row_cv = df_cv[
            (df_cv["model_name"] == model_m) & (df_cv["sampling_condition"] == "Balanced")
        ]
        if not row_cv.empty:
            acc_cv = row_cv.iloc[0]["accuracy"]
            auc_cv = row_cv.iloc[0]["roc_auc"]
        else:
            acc_cv, auc_cv = float("nan"), float("nan")

        row_b1 = df_b[
            (df_b["model_name"] == model_m)
            & (df_b["sampling_condition"] == "Balanced")
            & (df_b["experiment"] == "Exp 1: 2011 -> 2012")
        ]
        auc_b1 = row_b1.iloc[0]["roc_auc"] if not row_b1.empty else float("nan")

        row_b2 = df_b[
            (df_b["model_name"] == model_m)
            & (df_b["sampling_condition"] == "Balanced")
            & (df_b["experiment"] == "Exp 2: 2012 -> 2013")
        ]
        auc_b2 = row_b2.iloc[0]["roc_auc"] if not row_b2.empty else float("nan")

        fam = family_map.get(model_m, "Baseline")
        print(
            f"{model_m:<14} | {fam:<15} | {acc_cv:.4f}      | {auc_cv:.4f}      | "
            f"{auc_b1:.4f}         | {auc_b2:.4f}"
        )

    print("=" * 90 + "\n")


# -----------------------------------------------------------------------------
# Main Execution Pipeline
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive Baseline Model Training & Evaluation (Chang 2010, Lin 2015, Modern GBDTs)"
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default="data/processed/lin_2015_features.parquet",
        help="Path to engineered Lin 2015 feature dataset.",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="data/processed/model_evaluation_results.csv",
        help="Path to save aggregated evaluation metrics.",
    )
    parser.add_argument(
        "--folds-output-file",
        type=str,
        default="data/processed/model_evaluation_cv_folds.csv",
        help="Path to save individual CV fold metrics.",
    )
    parser.add_argument(
        "--stage",
        type=int,
        default=3,
        choices=[1, 2, 3],
        help="Maintenance renewal stage: 1 (Year 4), 2 (Year 8), 3 (Year 12). Default: 3.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=10,
        help="Number of folds for Protocol A stratified cross-validation. Default: 10.",
    )
    parser.add_argument(
        "--svm-max-samples",
        type=int,
        default=5000,
        help="Maximum training samples for base SVM to avoid O(N^3) scaling bottleneck (0 for full). Default: 5000.",
    )
    parser.add_argument(
        "--bagging-svm-max-samples",
        type=int,
        default=2000,
        help="Subsample size per base estimator in Bagging SVM. Default: 2000.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility. Default: 42.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Number of CPU cores for parallel estimators (-1 for all). Default: -1.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast smoke test flag (runs 2 folds instead of 10).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Optional comma-separated list of models to evaluate (e.g. 'DecisionTree,RandomForest,LightGBM').",
    )

    args = parser.parse_args()
    logger = setup_logger()

    logger.info("Initializing 05_train_baseline_models pipeline...")
    logger.info(f"Target Maintenance Decision Stage: Stage {args.stage} (12th-year renewal)")

    input_path = Path(args.input_file)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)

    logger.info(f"Loading feature dataset from {input_path}...")
    df_raw = pd.read_parquet(input_path)
    logger.info(f"Loaded raw dataset shape: {df_raw.shape}")

    # Determine target column
    if args.stage == 3:
        target_col = "label_year12"
    else:
        target_col = f"label_year{args.stage * 4}"
        if target_col not in df_raw.columns:
            logger.error(f"Stage {args.stage} column '{target_col}' not present in {input_path}.")
            sys.exit(1)

    # Restrict strictly to primary evaluation cohort (2011-2013, is_baseline_2010 == False)
    if "is_baseline_2010" in df_raw.columns:
        eval_mask = (~df_raw["is_baseline_2010"]) & (df_raw[target_col].notna())
        df_eval = df_raw[eval_mask].copy()
    else:
        df_eval = df_raw[df_raw[target_col].notna()].copy()

    df_eval[target_col] = df_eval[target_col].astype(int)
    logger.info(f"Filtered evaluation sample size: {len(df_eval):,} utility patents")
    class_counts = df_eval[target_col].value_counts()
    n_maint = class_counts.get(1, 0)
    n_aband = class_counts.get(0, 0)
    logger.info(
        f"Evaluation Class Distribution: Maintained (1) = {n_maint:,} ({n_maint/len(df_eval)*100:.2f}%) | "
        f"Abandoned (0) = {n_aband:,} ({n_aband/len(df_eval)*100:.2f}%)"
    )

    # Identify features
    non_feature_cols = {
        "patent_id", "grant_year", "f500_company_name", "is_baseline_2010",
        "label_year12", "label_year4", "label_year8", "sector", target_col
    }
    feature_cols = [c for c in df_eval.columns if c not in non_feature_cols]
    cat_cols = [c for c in feature_cols if df_eval[c].dtype == "object" or c == "industry"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    logger.info(
        f"Identified {len(feature_cols)} features ({len(num_cols)} numerical, {len(cat_cols)} categorical)"
    )

    # Instantiate models
    all_models = get_model_definitions(
        svm_max_samples=args.svm_max_samples,
        bagging_svm_max_samples=args.bagging_svm_max_samples,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )

    if args.models:
        selected_model_names = [m.strip() for m in args.models.split(",") if m.strip()]
        model_dict = {k: v for k, v in all_models.items() if k in selected_model_names}
        logger.info(f"Evaluating user-specified models: {list(model_dict.keys())}")
    else:
        model_dict = all_models
        logger.info(f"Evaluating all {len(model_dict)} models: {list(model_dict.keys())}")

    n_splits = 2 if args.fast else args.n_splits

    # -------------------------------------------------------------------------
    # Protocol A: 10-Fold Stratified Cross-Validation
    # -------------------------------------------------------------------------
    t_start = time.time()
    cv_fold_records, cv_summary_records = run_protocol_a_cv(
        df=df_eval,
        feature_cols=feature_cols,
        num_cols=num_cols,
        cat_cols=cat_cols,
        target_col=target_col,
        model_dict=model_dict,
        n_splits=n_splits,
        svm_max_samples=args.svm_max_samples,
        random_state=args.random_state,
        logger=logger,
    )

    # -------------------------------------------------------------------------
    # Protocol B: Temporal Out-of-Year Holdout Evaluation
    # -------------------------------------------------------------------------
    temporal_records = run_protocol_b_temporal(
        df=df_eval,
        feature_cols=feature_cols,
        num_cols=num_cols,
        cat_cols=cat_cols,
        target_col=target_col,
        model_dict=model_dict,
        svm_max_samples=args.svm_max_samples,
        random_state=args.random_state,
        logger=logger,
    )

    total_pipeline_time = time.time() - t_start
    logger.info(f"\nCompleted all evaluations in {total_pipeline_time/60:.2f} minutes.")

    # -------------------------------------------------------------------------
    # Save Results to Parquet and CSV
    # -------------------------------------------------------------------------
    all_summary_records = cv_summary_records + temporal_records
    df_all_results = pd.DataFrame(all_summary_records)
    df_cv_folds = pd.DataFrame(cv_fold_records)

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_all_results.to_csv(out_path, index=False)
    logger.info(f"Saved aggregated evaluation summary to {out_path} ({len(df_all_results)} rows)")

    folds_out_path = Path(args.folds_output_file)
    df_cv_folds.to_csv(folds_out_path, index=False)
    logger.info(f"Saved individual CV fold metrics to {folds_out_path} ({len(df_cv_folds)} rows)")

    # -------------------------------------------------------------------------
    # Display Formatted Summary Tables
    # -------------------------------------------------------------------------
    print_comparison_tables(df_all_results)

    logger.info("Pipeline execution finished successfully.")


if __name__ == "__main__":
    main()
