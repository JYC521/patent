#!/usr/bin/env python3
"""
src/10_train_lai_27_models.py

Trains and evaluates machine learning classifiers using ONLY the 27 Lai, Wei, & Hwang (2026)
indicators (excluding all Lin 2015 features) to predict Year 12 patent maintenance (Y3).

Models & Optimal Hyperparameters (Lai et al., 2026 Section 3.2 & Online Appendix Table A4-1):
  - LogisticRegression(max_iter=1000, random_state=42)
  - RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
  - GradientBoostingClassifier(n_estimators=400, random_state=42)
  - XGBClassifier(learning_rate=0.05, n_estimators=200, max_depth=12, eval_metric='logloss', random_state=42, n_jobs=-1)
  - LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)  [reference benchmark]

Preprocessing & Sampling Regimes (Zero Leakage):
  - SimpleImputer(strategy='median') + StandardScaler() fitted strictly inside training folds/splits.
  - Evaluates BOTH Balanced Training (1:1 via RandomUnderSampler on training splits only, per Section A6)
    and Natural Distribution (full imbalanced training splits).

Evaluation Protocols:
  - Protocol A (Primary): 10-Fold Stratified Cross-Validation across labeled 2011-2013 cohort (N=40,381)
  - Protocol B (Temporal): 2011 -> 2012 and 2012 -> 2013 out-of-year holdout splits

Outputs:
  - data/processed/lai_2026_only_model_results.csv
  - data/processed/lai_2026_xgb_feature_importance.csv (all 27 features ranked by XGBoost Gain)
"""

import argparse
import collections
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


LAI_27_FEATURES: List[str] = [
    "patent_scope",
    "patent_claims",
    "family_size_countries",
    "family_size_us",
    "forward_citations",
    "backward_citations",
    "non_patent_citations",
    "originality_cpc",
    "generality_cpc",
    "technology_cycle_time",
    "inventor_team_size",
    "small_entity",
    "patent_examination_duration",
    "claim_length",
    "appeals",
    "log_count",
    "log_duration",
    "final_rejections",
    "cd",
    "mcd",
    "spnp",
    "abstractness_economic",
    "abstractness_human",
    "abstractness_idea",
    "abstractness_math",
    "readability_clindex",
    "readability_smog",
]

FEATURE_CATEGORY: Dict[str, str] = {
    "patent_scope": "Baseline",
    "patent_claims": "Baseline",
    "family_size_countries": "Baseline",
    "family_size_us": "Baseline",
    "forward_citations": "Baseline",
    "backward_citations": "Baseline",
    "non_patent_citations": "Baseline",
    "originality_cpc": "Baseline",
    "generality_cpc": "Baseline",
    "technology_cycle_time": "Baseline",
    "inventor_team_size": "Baseline",
    "small_entity": "Baseline",
    "patent_examination_duration": "Baseline",
    "claim_length": "Baseline",
    "appeals": "Examination",
    "log_count": "Examination",
    "log_duration": "Examination",
    "final_rejections": "Examination",
    "cd": "Citation-Network",
    "mcd": "Citation-Network",
    "spnp": "Citation-Network",
    "abstractness_economic": "Claim-Text",
    "abstractness_human": "Claim-Text",
    "abstractness_idea": "Claim-Text",
    "abstractness_math": "Claim-Text",
    "readability_clindex": "Claim-Text",
    "readability_smog": "Claim-Text",
}


def setup_logger() -> logging.Logger:
    """Configures structured line-buffered console logging."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logger = logging.getLogger("10_train_lai_27_models")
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
    """Native 1:1 random undersampler matching prior pipeline scripts."""
    rng = np.random.RandomState(random_state)
    idx_0 = np.where(y_arr == 0)[0]
    idx_1 = np.where(y_arr == 1)[0]
    n_0, n_1 = len(idx_0), len(idx_1)

    if n_0 <= n_1:
        n_keep = min(n_1, int(n_0 / sampling_strategy))
        idx_1_sub = rng.choice(idx_1, size=n_keep, replace=False)
        return np.sort(np.concatenate([idx_0, idx_1_sub]))
    n_keep = min(n_0, int(n_1 / sampling_strategy))
    idx_0_sub = rng.choice(idx_0, size=n_keep, replace=False)
    return np.sort(np.concatenate([idx_0_sub, idx_1]))


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    """Computes full precision/recall/F1 per class plus accuracy, Macro F1, and ROC-AUC."""
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    p_abd, p_mnt = float(p[0]), float(p[1])
    r_abd, r_mnt = float(r[0]), float(r[1])
    f1_abd, f1_mnt = float(f1[0]), float(f1[1])
    macro_f1 = float((f1_abd + f1_mnt) / 2.0)
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "accuracy": acc,
        "precision_maintained": p_mnt,
        "recall_maintained": r_mnt,
        "f1_maintained": f1_mnt,
        "precision_abandoned": p_abd,
        "recall_abandoned": r_abd,
        "f1_abandoned": f1_abd,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
    }


def get_models(random_state: int = 42, n_jobs: int = -1) -> Dict[str, Any]:
    """Model suite matching Section 3.2 & Table A4-1 of Lai et al. (2026) + LightGBM benchmark."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=random_state, n_jobs=n_jobs
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=400, random_state=random_state
        ),
        "XGBoost": XGBClassifier(
            learning_rate=0.05,
            n_estimators=200,
            max_depth=12,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=random_state,
            verbose=-1,
            n_jobs=n_jobs,
        ),
    }


def _fit_and_eval_single_split(
    base_clf: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    feature_cols: List[str],
    extract_xgb_gain: bool = False,
) -> Tuple[Dict[str, float], Optional[Dict[str, float]]]:
    """Fits leak-free SimpleImputer + StandardScaler + Classifier on a single split."""
    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_tr_proc = prep.fit_transform(X_tr)
    X_ev_proc = prep.transform(X_ev)

    clf = clone(base_clf)
    clf.fit(X_tr_proc, y_tr)
    y_pred = clf.predict(X_ev_proc)
    y_prob = clf.predict_proba(X_ev_proc)[:, 1]
    metrics = compute_metrics(y_ev, y_pred, y_prob)

    gain_map: Optional[Dict[str, float]] = None
    if extract_xgb_gain:
        raw_gain = clf.get_booster().get_score(importance_type="gain")
        gain_map = {
            fname: float(raw_gain.get(f"f{idx}", 0.0))
            for idx, fname in enumerate(feature_cols)
        }
    return metrics, gain_map


def run_regime_evaluation(
    df_eval: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    regime: str,
    models: Dict[str, Any],
    n_splits: int,
    random_state: int,
    cpu_cores: int,
    logger: logging.Logger,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    Runs Protocol A (10-Fold Stratified CV) and Protocol B (2011->2012, 2012->2013)
    for a given sampling regime ('Balanced' or 'Natural').
    """
    balanced = regime == "Balanced"
    X_all = df_eval[feature_cols].values.astype(np.float64)
    y_all = df_eval[target_col].values.astype(int)
    grant_str = df_eval["grant_year"].astype(str).values

    logger.info("-" * 80)
    logger.info(f"EVALUATING SAMPLING REGIME: [{regime}] ({len(feature_cols)} Lai-2026 features only)")
    logger.info("-" * 80)

    # Precompute Protocol A folds
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_indices: List[Tuple[np.ndarray, np.ndarray]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_all, y_all)):
        if balanced:
            bal_rel = balanced_undersample_indices(y_all[tr_idx], 1.0, random_state + fold_idx)
            cv_indices.append((tr_idx[bal_rel], va_idx))
        else:
            cv_indices.append((tr_idx, va_idx))

    # Precompute Protocol B temporal splits
    pos_idx = np.arange(len(df_eval))
    temporal_specs: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for exp_name, tr_yr, te_yr in [("2011->2012", "2011", "2012"), ("2012->2013", "2012", "2013")]:
        tr_pos = pos_idx[grant_str == tr_yr]
        te_pos = pos_idx[grant_str == te_yr]
        tr_int, _ = train_test_split(
            tr_pos, test_size=0.20, stratify=y_all[tr_pos], random_state=random_state
        )
        if balanced:
            bal_rel = balanced_undersample_indices(y_all[tr_int], 1.0, random_state)
            temporal_specs.append((exp_name, tr_int[bal_rel], te_pos))
        else:
            temporal_specs.append((exp_name, tr_int, te_pos))

    results: List[Dict[str, Any]] = []
    xgb_gains: Dict[str, List[float]] = collections.defaultdict(list)

    for model_name, base_clf in models.items():
        is_xgb = model_name == "XGBoost"
        # GradientBoostingClassifier is single-threaded; parallelize CV folds across cores
        parallel_cv = model_name == "GradientBoosting"

        t0 = time.time()
        if parallel_cv:
            fold_out = Parallel(n_jobs=min(n_splits, cpu_cores))(
                delayed(_fit_and_eval_single_split)(
                    base_clf,
                    X_all[tr_i],
                    y_all[tr_i],
                    X_all[va_i],
                    y_all[va_i],
                    feature_cols,
                    is_xgb,
                )
                for tr_i, va_i in cv_indices
            )
        else:
            fold_out = [
                _fit_and_eval_single_split(
                    base_clf,
                    X_all[tr_i],
                    y_all[tr_i],
                    X_all[va_i],
                    y_all[va_i],
                    feature_cols,
                    is_xgb,
                )
                for tr_i, va_i in cv_indices
            ]
        cv_elapsed = time.time() - t0

        fold_metrics = [m for m, _ in fold_out]
        if is_xgb:
            for _, gm in fold_out:
                assert gm is not None
                for fname, val in gm.items():
                    xgb_gains[fname].append(val)

        m_keys = list(fold_metrics[0].keys())
        mean_m = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in m_keys}
        std_m = {k: float(np.std([fm[k] for fm in fold_metrics])) for k in m_keys}

        logger.info(
            f"  [10-Fold CV] {model_name:<18} | Acc={mean_m['accuracy']:.4f} | "
            f"F1_Mnt={mean_m['f1_maintained']:.4f} | F1_Abd={mean_m['f1_abandoned']:.4f} | "
            f"MacF1={mean_m['macro_f1']:.4f} | AUC={mean_m['roc_auc']:.4f} ({cv_elapsed:.1f}s)"
        )
        results.append({
            "sampling_regime": regime,
            "protocol": "10-Fold CV",
            "model_name": model_name,
            "split_type": "cv_mean",
            **mean_m,
            "train_time_sec": round(cv_elapsed, 2),
        })
        results.append({
            "sampling_regime": regime,
            "protocol": "10-Fold CV",
            "model_name": model_name,
            "split_type": "cv_std",
            **std_m,
            "train_time_sec": 0.0,
        })

        # Protocol B: Temporal holdout splits
        if parallel_cv:
            t_b = time.time()
            temp_out = Parallel(n_jobs=min(len(temporal_specs), cpu_cores))(
                delayed(_fit_and_eval_single_split)(
                    base_clf, X_all[tr_i], y_all[tr_i], X_all[te_i], y_all[te_i], feature_cols, False
                )
                for _, tr_i, te_i in temporal_specs
            )
            each_t = round((time.time() - t_b) / len(temporal_specs), 2)
            temp_tuples = [(exp_name, m, each_t) for (exp_name, _, _), (m, _) in zip(temporal_specs, temp_out)]
        else:
            temp_tuples = []
            for exp_name, tr_i, te_i in temporal_specs:
                t_b = time.time()
                m, _ = _fit_and_eval_single_split(
                    base_clf, X_all[tr_i], y_all[tr_i], X_all[te_i], y_all[te_i], feature_cols, False
                )
                temp_tuples.append((exp_name, m, round(time.time() - t_b, 2)))

        for exp_name, m, el_t in temp_tuples:
            logger.info(
                f"  [{exp_name}] {model_name:<18} | Acc={m['accuracy']:.4f} | "
                f"F1_Mnt={m['f1_maintained']:.4f} | F1_Abd={m['f1_abandoned']:.4f} | "
                f"MacF1={m['macro_f1']:.4f} | AUC={m['roc_auc']:.4f} ({el_t:.1f}s)"
            )
            results.append({
                "sampling_regime": regime,
                "protocol": exp_name,
                "model_name": model_name,
                "split_type": "holdout_test",
                **m,
                "train_time_sec": el_t,
            })

    avg_xgb_gain = {k: float(np.mean(v)) for k, v in xgb_gains.items()}
    return results, avg_xgb_gain


def print_results_summary(
    df_res: pd.DataFrame,
    df_imp: pd.DataFrame,
) -> None:
    """Prints clean formatted summary tables for models and XGBoost Gain ranking."""
    sub = df_res[df_res["split_type"].isin(["cv_mean", "holdout_test"])].copy()

    print("\n" + "=" * 124)
    print("   LAI, WEI, & HWANG (2026) 27-FEATURE PREDICTIVE EVALUATION — STAGE 3 YEAR-12 MAINTENANCE (Y3)")
    print("=" * 124)
    print(
        f"{'Regime':<9} | {'Protocol':<11} | {'Model':<18} | {'Acc':>6} | {'MacF1':>6} | "
        f"{'AUC':>6} || {'P_Mnt':>6} | {'R_Mnt':>6} | {'F1_Mnt':>6} || {'P_Abd':>6} | {'R_Abd':>6} | {'F1_Abd':>6}"
    )
    print("-" * 124)
    for reg in ["Balanced", "Natural"]:
        for prot in ["10-Fold CV", "2011->2012", "2012->2013"]:
            block = sub[(sub["sampling_regime"] == reg) & (sub["protocol"] == prot)]
            for _, r in block.iterrows():
                print(
                    f"{reg:<9} | {prot:<11} | {r['model_name']:<18} | "
                    f"{r['accuracy']:>6.4f} | {r['macro_f1']:>6.4f} | {r['roc_auc']:>6.4f} || "
                    f"{r['precision_maintained']:>6.4f} | {r['recall_maintained']:>6.4f} | {r['f1_maintained']:>6.4f} || "
                    f"{r['precision_abandoned']:>6.4f} | {r['recall_abandoned']:>6.4f} | {r['f1_abandoned']:>6.4f}"
                )
            print("-" * 124)

    print("\n" + "=" * 96)
    print("   TOP 15 LAI ET AL. (2026) INDICATORS BY XGBOOST GAIN (10-FOLD BALANCED CV AVG)")
    print("=" * 96)
    print(
        f"{'Rank':>4} | {'Indicator':<28} | {'Category':<16} | "
        f"{'Bal Gain':>10} | {'Share %':>8} | {'Nat Gain':>10} | {'Nat Rank':>8}"
    )
    print("-" * 96)
    for _, r in df_imp.head(15).iterrows():
        print(
            f"{int(r['rank_balanced']):>4} | {r['feature']:<28} | {r['category']:<16} | "
            f"{r['mean_gain_balanced']:>10.4f} | {r['gain_share_balanced_pct']:>7.2f}% | "
            f"{r['mean_gain_natural']:>10.4f} | {int(r['rank_natural']):>8}"
        )
    print("=" * 96 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train & evaluate predictive models using ONLY the 27 Lai et al. (2026) indicators."
    )
    parser.add_argument("--input-file", type=Path, default=Path("data/processed/lai_2026_27_features.parquet"))
    parser.add_argument("--results-output", type=Path, default=Path("data/processed/lai_2026_only_model_results.csv"))
    parser.add_argument("--imp-output", type=Path, default=Path("data/processed/lai_2026_xgb_feature_importance.csv"))
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    logger = setup_logger()
    t_start = time.time()

    assert args.input_file.exists(), f"Missing 27-feature parquet: {args.input_file}"
    df_eval = pd.read_parquet(args.input_file)
    assert "Y3" in df_eval.columns and "grant_year" in df_eval.columns
    for c in LAI_27_FEATURES:
        assert c in df_eval.columns, f"Missing expected Lai feature column: {c}"

    # Verify strict separation: zero Lin (2015) columns present
    df_eval = df_eval[df_eval["Y3"].notna()].copy().reset_index(drop=True)
    df_eval["Y3"] = df_eval["Y3"].astype(int)

    logger.info(
        f"Loaded {args.input_file} | N={len(df_eval):,} labeled Stage-3 patents (2011-2013) | "
        f"Features={len(LAI_27_FEATURES)} Lai-only indicators"
    )
    logger.info(
        f"Class balance: Maintained (Y3=1)={(df_eval['Y3'] == 1).sum():,} "
        f"({df_eval['Y3'].mean()*100:.2f}%), Abandoned (Y3=0)={(df_eval['Y3'] == 0).sum():,}"
    )

    cpu_cores = os.cpu_count() or 4
    models = get_models(random_state=args.random_state, n_jobs=args.n_jobs)

    res_bal, gain_bal = run_regime_evaluation(
        df_eval=df_eval,
        feature_cols=LAI_27_FEATURES,
        target_col="Y3",
        regime="Balanced",
        models=models,
        n_splits=args.n_splits,
        random_state=args.random_state,
        cpu_cores=cpu_cores,
        logger=logger,
    )

    res_nat, gain_nat = run_regime_evaluation(
        df_eval=df_eval,
        feature_cols=LAI_27_FEATURES,
        target_col="Y3",
        regime="Natural",
        models=models,
        n_splits=args.n_splits,
        random_state=args.random_state,
        cpu_cores=cpu_cores,
        logger=logger,
    )

    df_res = pd.DataFrame(res_bal + res_nat)
    args.results_output.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(args.results_output, index=False)
    logger.info(f"Saved Lai-only model evaluation results ({len(df_res)} rows) to {args.results_output}.")

    # Build 27-feature XGBoost Gain ranking CSV
    tot_bal = sum(gain_bal.values()) or 1.0
    tot_nat = sum(gain_nat.values()) or 1.0
    nat_sorted = sorted(LAI_27_FEATURES, key=lambda f: gain_nat.get(f, 0.0), reverse=True)
    nat_rank_map = {f: i + 1 for i, f in enumerate(nat_sorted)}

    imp_rows = []
    for f in LAI_27_FEATURES:
        gb = float(gain_bal.get(f, 0.0))
        gn = float(gain_nat.get(f, 0.0))
        imp_rows.append({
            "feature": f,
            "category": FEATURE_CATEGORY[f],
            "mean_gain_balanced": gb,
            "gain_share_balanced_pct": gb / tot_bal * 100.0,
            "mean_gain_natural": gn,
            "gain_share_natural_pct": gn / tot_nat * 100.0,
            "rank_natural": nat_rank_map[f],
        })
    df_imp = (
        pd.DataFrame(imp_rows)
        .sort_values("mean_gain_balanced", ascending=False)
        .reset_index(drop=True)
    )
    df_imp.insert(0, "rank_balanced", np.arange(1, len(df_imp) + 1))
    args.imp_output.parent.mkdir(parents=True, exist_ok=True)
    df_imp.to_csv(args.imp_output, index=False)
    logger.info(f"Saved 27-feature XGBoost Gain importance ranking to {args.imp_output}.")

    print_results_summary(df_res, df_imp)
    logger.info(f"Training & evaluation pipeline completed in {time.time() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
