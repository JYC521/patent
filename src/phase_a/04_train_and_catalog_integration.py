#!/usr/bin/env python3
"""
src/phase_a/04_train_and_catalog_integration.py

Phase A - Step 4: Controlled Ablation, Calibration, Threshold Tuning,
Inductive Hierarchical Target Encoding, and Lin (2015) Catalog Integration.

Evaluates RandomForest, LightGBM, and XGBoost across:
  - Protocol A: 10-Fold Stratified CV (pooled 2011-2013 cohort, N=40,381)
  - Protocol B1: Temporal Holdout 2011 -> 2012
  - Protocol B2: Temporal Holdout 2012 -> 2013

Controlled Ablation Stages:
  - A0_Baseline_Lin23              : Original 23 Lin features, Balanced RUS(1.0), tau=0.50
  - A1_Lin23_plus_Lai12_Raw        : Original 35 features, Balanced RUS(1.0), tau=0.50
  - A2_PhaseA_Clean                : Audited + orthogonal Phase A features (38), Balanced RUS(1.0), tau=0.50
  - A2b_PhaseA_Pruned_Optimal      : Optimal pruned subset from Step 3, Balanced RUS(1.0), tau=0.50
  - A3a_Balanced_TunedTau          : Clean 38 features, Balanced RUS(1.0), inner-OOF tuned tau
  - A3b_Natural_Weighted_TunedTau  : Clean 38 features, Natural class-weighted, inner-OOF tuned tau
  - A3c_Natural_Calibrated_TunedTau: Clean 38 features, Natural + Platt sigmoid calibration, inner-OOF tuned tau
  - A4_Inductive_Hierarchical_TE   : A3c + strictly inductive OOF Empirical-Bayes Assignee x IPC3 target encoding
  - A5_Lin2015_Catalog_w1          : Lin (2015) Eqs. 2-3 Bayesian group adjustment (w=1.0, alpha=0.50) on A3c
  - A5_Lin2015_Catalog_Tuned       : Lin (2015) Eqs. 2-3 with (w, alpha, eps, unseen) selected via inner OOF

Outputs:
  - data/processed/phase_a/phase_a_ablation_results.csv
  - data/processed/phase_a/phase_a_catalog_grid.csv
  - data/processed/phase_a/phase_a_decile_precision.csv
  - reports/figures/phase_a/catalog_integration_decile_precision.png
  - reports/figures/phase_a/phase_a_ablation_bar.png
"""

import argparse
import collections
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-phase-a")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
    "lai_spnp", "lai_cd", "lai_readability_smog", "lai_readability_clindex",
    "lai_abstractness_economic", "lai_abstractness_idea", "lai_log_duration",
    "lai_originality_cpc", "lai_generality_cpc", "lai_tech_cycle_time",
    "lai_claim_length", "lai_forward_citations",
]

PHASE_A_CLEAN_COLS: List[str] = [
    "maint_compat_ipc", "abandon_compat_ipc",
    "patent_scope_ipc", "patent_scope_uspc",
    "family_size_countries", "family_size_applications", "major_market_index",
    "num_backward_citations", "num_backward_citations_us", "science_linkage_index",
    "num_forward_citations_5y", "num_claims", "num_independent_claims", "approval_time",
    "generality_index_ipc", "maint_backward_citations", "cross_state_cooperation",
    "internal_seq_innovation", "forward_self_citation_rate_5y", "backward_self_citation_rate",
    "industry",
    "lai_spnp", "lai_cd", "lai_readability_smog", "lai_readability_clindex",
    "lai_abstractness_economic", "lai_abstractness_idea", "lai_claim_length",
    "lai_originality_cpc", "lai_generality_cpc", "lai_tech_cycle_time", "lai_forward_citations",
    "lai_log_duration_clean", "compat_diff", "compat_ratio",
    "post_grant_log_duration_clean", "avg_words_per_claim", "num_backward_citations_foreign",
]


def setup_logger() -> logging.Logger:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logger = logging.getLogger("04_train_and_catalog_integration")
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


def build_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    cat_cols = [c for c in feature_cols if c == "industry"]
    num_cols = [c for c in feature_cols if c != "industry"]
    transformers = []
    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    return ColumnTransformer(transformers=transformers)


def make_model(model_name: str, weighted: bool = False, pos_weight: float = 1.0, random_state: int = 42) -> Any:
    if model_name == "RandomForest":
        cw = "balanced" if weighted else None
        return RandomForestClassifier(
            n_estimators=200, class_weight=cw, random_state=random_state, n_jobs=-1
        )
    if model_name == "LightGBM":
        cw = "balanced" if weighted else None
        return LGBMClassifier(
            n_estimators=200, learning_rate=0.05, class_weight=cw,
            random_state=random_state, verbose=-1, n_jobs=-1
        )
    if model_name == "XGBoost":
        spw = pos_weight if weighted else 1.0
        return XGBClassifier(
            n_estimators=200, learning_rate=0.05, scale_pos_weight=spw,
            eval_metric="logloss", random_state=random_state, n_jobs=-1
        )
    raise ValueError(f"Unknown model: {model_name}")


def compute_full_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50
) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    pr = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))
    return {
        "accuracy": acc,
        "macro_f1": float(0.5 * (f1[0] + f1[1])),
        "f1_class1": float(f1[1]),
        "f1_class0": float(f1[0]),
        "precision_class1": float(p[1]),
        "recall_class1": float(r[1]),
        "precision_class0": float(p[0]),
        "recall_class0": float(r[0]),
        "roc_auc": roc,
        "pr_auc": pr,
        "brier_score": brier,
    }


def compute_tail_precision(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Lin (2015) diagnostic:
      - Abandonment precision P(Y3=0) in bottom 5%, 10%, 20% of P(Y3=1)
      - Maintenance precision P(Y3=1) in top 5%, 10%, 20% of P(Y3=1)
    """
    n = len(y_true)
    order = np.argsort(y_prob, kind="mergesort")
    y_sorted = y_true[order]
    out = {}
    for pct in [5, 10, 20]:
        k = max(1, int(round(n * pct / 100.0)))
        out[f"bottom_{pct}pct_aband_prec"] = float(1.0 - y_sorted[:k].mean())
        out[f"top_{pct}pct_maint_prec"] = float(y_sorted[-k:].mean())
    return out


def tune_threshold_macro_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Finds tau in [0.10, 0.90] maximizing Macro F1 on OOF training predictions."""
    taus = np.linspace(0.10, 0.90, 161)
    best_tau = 0.50
    best_f1 = -1.0
    for tau in taus:
        y_pred = (y_prob >= tau).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
        mf1 = 0.5 * (f1[0] + f1[1])
        if mf1 > best_f1:
            best_f1 = mf1
            best_tau = float(tau)
    return best_tau


# -----------------------------------------------------------------------------
# Inductive Hierarchical Target Encoding (Assignee x 3-digit IPC, m=10)
# -----------------------------------------------------------------------------
def fit_hierarchical_te_stats(
    assignees: np.ndarray, ipc_lists: List[List[str]], y: np.ndarray, m: float = 10.0
) -> Dict[str, Any]:
    """Learns empirical-Bayes hierarchical target encoding lookup strictly from training data."""
    global_prior = float(y.mean())

    ipc_sum: Dict[str, float] = collections.defaultdict(float)
    ipc_cnt: Dict[str, int] = collections.defaultdict(int)
    asg_sum: Dict[str, float] = collections.defaultdict(float)
    asg_cnt: Dict[str, int] = collections.defaultdict(int)
    pair_sum: Dict[Tuple[str, str], float] = collections.defaultdict(float)
    pair_cnt: Dict[Tuple[str, str], int] = collections.defaultdict(int)

    for a, ipcs, yi in zip(assignees, ipc_lists, y):
        asg_sum[a] += float(yi)
        asg_cnt[a] += 1
        for c in ipcs:
            ipc_sum[c] += float(yi)
            ipc_cnt[c] += 1
            pair_sum[(a, c)] += float(yi)
            pair_cnt[(a, c)] += 1

    p_ipc = {c: (ipc_sum[c] + m * global_prior) / (ipc_cnt[c] + m) for c in ipc_cnt}
    p_asg = {a: (asg_sum[a] + m * global_prior) / (asg_cnt[a] + m) for a in asg_cnt}

    p_pair: Dict[Tuple[str, str], float] = {}
    for (a, c), cnt in pair_cnt.items():
        parent_prior = 0.5 * (p_asg[a] + p_ipc[c])
        p_pair[(a, c)] = (pair_sum[(a, c)] + m * parent_prior) / (cnt + m)

    return {
        "global_prior": global_prior,
        "p_ipc": p_ipc,
        "p_asg": p_asg,
        "p_pair": p_pair,
    }


def transform_hierarchical_te(
    stats: Dict[str, Any], assignees: np.ndarray, ipc_lists: List[List[str]]
) -> np.ndarray:
    g = stats["global_prior"]
    p_ipc = stats["p_ipc"]
    p_asg = stats["p_asg"]
    p_pair = stats["p_pair"]
    out = np.empty(len(assignees), dtype=np.float64)

    for i, (a, ipcs) in enumerate(zip(assignees, ipc_lists)):
        vals = []
        a_prior = p_asg.get(a, None)
        for c in ipcs:
            key = (a, c)
            if key in p_pair:
                vals.append(p_pair[key])
            else:
                c_prior = p_ipc.get(c, None)
                if a_prior is not None and c_prior is not None:
                    vals.append(0.5 * (a_prior + c_prior))
                elif a_prior is not None:
                    vals.append(a_prior)
                elif c_prior is not None:
                    vals.append(c_prior)
                else:
                    vals.append(g)
        out[i] = float(np.mean(vals)) if vals else g
    return out


def compute_inductive_oof_te(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    y_tr: np.ndarray,
    group_map: Dict[str, Tuple[str, List[str]]],
    m: float = 10.0,
    n_inner: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes strictly out-of-fold hierarchical TE for training rows (5-fold inside train)
    and full-train hierarchical TE for test rows.
    """
    pids_tr = df_tr["patent_id"].astype(str).tolist()
    pids_te = df_te["patent_id"].astype(str).tolist()
    asg_tr = np.array([group_map[p][0] for p in pids_tr], dtype=object)
    ipc_tr = [group_map[p][1] for p in pids_tr]
    asg_te = np.array([group_map[p][0] for p in pids_te], dtype=object)
    ipc_te = [group_map[p][1] for p in pids_te]

    te_tr = np.zeros(len(df_tr), dtype=np.float64)
    skf_in = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)
    for in_tr, in_va in skf_in.split(df_tr, y_tr):
        st = fit_hierarchical_te_stats(
            asg_tr[in_tr], [ipc_tr[idx] for idx in in_tr], y_tr[in_tr], m=m
        )
        te_tr[in_va] = transform_hierarchical_te(
            st, asg_tr[in_va], [ipc_tr[idx] for idx in in_va]
        )

    full_st = fit_hierarchical_te_stats(asg_tr, ipc_tr, y_tr, m=m)
    te_te = transform_hierarchical_te(full_st, asg_te, ipc_te)
    return te_tr, te_te


# -----------------------------------------------------------------------------
# Lin (2015) Catalog Integration (Eqs. 2-3 + Gating Extension alpha)
# -----------------------------------------------------------------------------
def compute_training_group_rates(
    pids_tr: List[str],
    y_tr: np.ndarray,
    group_map: Dict[str, Tuple[str, List[str]]],
) -> Tuple[int, int, Dict[Tuple[str, str], float]]:
    """Computes training-set |C1|, |C0| and per-group training maintenance rates for alpha gating."""
    c1_prior = int((y_tr == 1).sum())
    c0_prior = int((y_tr == 0).sum())
    g_sum: Dict[Tuple[str, str], int] = collections.defaultdict(int)
    g_cnt: Dict[Tuple[str, str], int] = collections.defaultdict(int)

    for pid, yi in zip(pids_tr, y_tr):
        a, cats = group_map[pid]
        for c in cats:
            g_sum[(a, c)] += int(yi)
            g_cnt[(a, c)] += 1

    train_rates = {k: g_sum[k] / g_cnt[k] for k in g_cnt}
    return c1_prior, c0_prior, train_rates


def apply_lin_catalog_integration(
    p_base: np.ndarray,
    pids_batch: List[str],
    group_map: Dict[str, Tuple[str, List[str]]],
    c1_prior: int,
    c0_prior: int,
    train_rates: Dict[Tuple[str, str], float],
    w: float,
    alpha: float,
    eps: float = 1.0,
    pred_threshold: float = 0.50,
    unseen_policy: str = "keep_base",
) -> np.ndarray:
    """
    Applies Lin (2015) Eqs. 2-3 on a test/validation batch using ONLY:
      - training priors |C1|, |C0|
      - base model unlabeled predictions C_hat(d_k) on the batch
      - multi-label averaging over each patent's (assignee x category) groups
      - gating extension alpha: enhance only if train_rate > 1-alpha or < alpha
    """
    if w == 0.0:
        return p_base.copy()

    p_clip = np.clip(p_base, 1e-9, 1.0 - 1e-9)
    c_hat = (p_clip >= pred_threshold).astype(int)

    # Count predicted C1 and C0 per group S in the unlabeled batch
    n1_grp: Dict[Tuple[str, str], int] = collections.defaultdict(int)
    n0_grp: Dict[Tuple[str, str], int] = collections.defaultdict(int)
    for pid, ch in zip(pids_batch, c_hat):
        a, cats = group_map[pid]
        for c in cats:
            if ch == 1:
                n1_grp[(a, c)] += 1
            else:
                n0_grp[(a, c)] += 1

    # Precompute P(C1|S), P(C0|S) per group
    grp_post: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for g_key in set(n1_grp.keys()) | set(n0_grp.keys()):
        num1 = float(c1_prior) * ((n1_grp[g_key] + eps) ** w)
        num0 = float(c0_prior) * ((n0_grp[g_key] + eps) ** w)
        denom = num1 + num0
        if denom <= 0.0:
            grp_post[g_key] = (0.5, 0.5)
        else:
            grp_post[g_key] = (num1 / denom, num0 / denom)

    # Combine per-patent across all its groups
    p_out = np.empty(len(pids_batch), dtype=np.float64)
    for idx, pid in enumerate(pids_batch):
        pb1 = float(p_clip[idx])
        pb0 = 1.0 - pb1
        a, cats = group_map[pid]
        grp_probs = []
        for c in cats:
            g_key = (a, c)
            tr_rate = train_rates.get(g_key, None)
            if tr_rate is None:
                gate_on = (unseen_policy == "enhance")
            else:
                gate_on = (tr_rate >= (1.0 - alpha)) or (tr_rate <= alpha)

            if not gate_on:
                grp_probs.append(pb1)
            else:
                pg1, pg0 = grp_post[g_key]
                j1 = pb1 * pg1
                j0 = pb0 * pg0
                tot = j1 + j0
                grp_probs.append((j1 / tot) if tot > 0 else pb1)

        p_out[idx] = float(np.mean(grp_probs)) if grp_probs else pb1

    return p_out


# -----------------------------------------------------------------------------
# Fit & OOF Prediction Helpers (Strictly Leak-Free)
# -----------------------------------------------------------------------------
def fit_and_predict_stage(
    stage_mode: str,
    model_name: str,
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    feature_cols: List[str],
    y_tr: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Fits model on training split and returns:
      (oof_probs_on_train, test_probs, tuned_tau, train_time_sec)
    For fixed-threshold stages (A0/A1/A2/A2b), returns tau=0.50 without extra inner CV.
    """
    t0 = time.time()
    X_tr_raw = df_tr[feature_cols]
    X_te_raw = df_te[feature_cols]

    if stage_mode == "balanced_fixed":
        rus = balanced_undersample_indices(y_tr, 1.0, seed)
        prep = build_preprocessor(feature_cols)
        X_tr_mat = prep.fit_transform(X_tr_raw.iloc[rus])
        X_te_mat = prep.transform(X_te_raw)
        clf = make_model(model_name, weighted=False, random_state=42)
        clf.fit(X_tr_mat, y_tr[rus])
        p_te = clf.predict_proba(X_te_mat)[:, 1]
        return np.array([]), p_te, 0.50, time.time() - t0

    # Inner 5-fold OOF on training split for threshold tuning (and calibration / catalog selection)
    skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_tr = np.zeros(len(df_tr), dtype=np.float64)

    if stage_mode == "balanced_tuned":
        for in_f, (itr, iva) in enumerate(skf_in.split(X_tr_raw, y_tr)):
            rus = balanced_undersample_indices(y_tr[itr], 1.0, seed + in_f)
            prep_in = build_preprocessor(feature_cols)
            X_itr = prep_in.fit_transform(X_tr_raw.iloc[itr].iloc[rus])
            X_iva = prep_in.transform(X_tr_raw.iloc[iva])
            clf_in = make_model(model_name, weighted=False, random_state=42)
            clf_in.fit(X_itr, y_tr[itr][rus])
            oof_tr[iva] = clf_in.predict_proba(X_iva)[:, 1]

        tau = tune_threshold_macro_f1(y_tr, oof_tr)
        rus_full = balanced_undersample_indices(y_tr, 1.0, seed)
        prep = build_preprocessor(feature_cols)
        X_tr_mat = prep.fit_transform(X_tr_raw.iloc[rus_full])
        X_te_mat = prep.transform(X_te_raw)
        clf = make_model(model_name, weighted=False, random_state=42)
        clf.fit(X_tr_mat, y_tr[rus_full])
        p_te = clf.predict_proba(X_te_mat)[:, 1]
        return oof_tr, p_te, tau, time.time() - t0

    if stage_mode == "natural_weighted":
        for itr, iva in skf_in.split(X_tr_raw, y_tr):
            y_itr = y_tr[itr]
            spw = float((y_itr == 0).sum() / max(1, (y_itr == 1).sum()))
            prep_in = build_preprocessor(feature_cols)
            X_itr = prep_in.fit_transform(X_tr_raw.iloc[itr])
            X_iva = prep_in.transform(X_tr_raw.iloc[iva])
            clf_in = make_model(model_name, weighted=True, pos_weight=spw, random_state=42)
            clf_in.fit(X_itr, y_itr)
            oof_tr[iva] = clf_in.predict_proba(X_iva)[:, 1]

        tau = tune_threshold_macro_f1(y_tr, oof_tr)
        spw_full = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        prep = build_preprocessor(feature_cols)
        X_tr_mat = prep.fit_transform(X_tr_raw)
        X_te_mat = prep.transform(X_te_raw)
        clf = make_model(model_name, weighted=True, pos_weight=spw_full, random_state=42)
        clf.fit(X_tr_mat, y_tr)
        p_te = clf.predict_proba(X_te_mat)[:, 1]
        return oof_tr, p_te, tau, time.time() - t0

    if stage_mode == "natural_calibrated":
        skf_cal = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        oof_tr = np.zeros(len(df_tr), dtype=np.float64)
        for itr, iva in skf_cal.split(X_tr_raw, y_tr):
            prep_in = build_preprocessor(feature_cols)
            X_itr = prep_in.fit_transform(X_tr_raw.iloc[itr])
            X_iva = prep_in.transform(X_tr_raw.iloc[iva])
            base_in = make_model(model_name, weighted=False, random_state=42)
            cal_in = CalibratedClassifierCV(base_in, method="sigmoid", cv=3)
            cal_in.fit(X_itr, y_tr[itr])
            oof_tr[iva] = cal_in.predict_proba(X_iva)[:, 1]

        tau = tune_threshold_macro_f1(y_tr, oof_tr)
        prep = build_preprocessor(feature_cols)
        X_tr_mat = prep.fit_transform(X_tr_raw)
        X_te_mat = prep.transform(X_te_raw)
        base_full = make_model(model_name, weighted=False, random_state=42)
        cal_full = CalibratedClassifierCV(base_full, method="sigmoid", cv=5)
        cal_full.fit(X_tr_mat, y_tr)
        p_te = cal_full.predict_proba(X_te_mat)[:, 1]
        return oof_tr, p_te, tau, time.time() - t0

    raise ValueError(f"Unknown stage_mode: {stage_mode}")


def main():
    parser = argparse.ArgumentParser(description="Phase A Step 4: Ablation, Calibration, TE, and Lin Catalog Integration.")
    parser.add_argument("--features-file", type=Path, default=Path("data/processed/phase_a/lin_plus_lai_phase_a_features.parquet"))
    parser.add_argument("--groups-file", type=Path, default=Path("data/processed/phase_a/patent_source_groups.parquet"))
    parser.add_argument("--pruned-file", type=Path, default=Path("data/processed/phase_a/optimal_pruned_features.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/phase_a"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures/phase_a"))
    args = parser.parse_args()

    logger = setup_logger()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.features_file)
    df["patent_id"] = df["patent_id"].astype(str)
    df_eval = df[~df["is_baseline_2010"]].reset_index(drop=True)

    grp_df = pd.read_parquet(args.groups_file)
    grp_df["patent_id"] = grp_df["patent_id"].astype(str)
    grp_ipc3 = {
        r["patent_id"]: (str(r["assignee_id"]), list(r["ipc3_list"]))
        for _, r in grp_df.iterrows()
    }
    grp_cpc4 = {
        r["patent_id"]: (str(r["assignee_id"]), list(r["cpc4_list"]))
        for _, r in grp_df.iterrows()
    }
    grp_f500_ipc3 = {
        r["patent_id"]: (str(r["f500_company_name"]), list(r["ipc3_list"]))
        for _, r in grp_df.iterrows()
    }

    if args.pruned_file.exists():
        with open(args.pruned_file) as f:
            pruned_cols = [line.strip() for line in f if line.strip()]
    else:
        pruned_cols = list(PHASE_A_CLEAN_COLS)

    logger.info(f"Loaded evaluation cohort: N={len(df_eval):,}; optimal pruned count={len(pruned_cols)}")

    # Define splits matching 07_train_lai_comparison.py
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_splits = list(skf.split(df_eval, df_eval["label_year12"].astype(int)))

    df_11 = df_eval[df_eval["grant_year"].astype(str) == "2011"].reset_index(drop=True)
    tr_11, _ = train_test_split(df_11, test_size=0.20, stratify=df_11["label_year12"].astype(int), random_state=42)
    tr_11 = tr_11.reset_index(drop=True)
    te_12 = df_eval[df_eval["grant_year"].astype(str) == "2012"].reset_index(drop=True)

    df_12 = df_eval[df_eval["grant_year"].astype(str) == "2012"].reset_index(drop=True)
    tr_12, _ = train_test_split(df_12, test_size=0.20, stratify=df_12["label_year12"].astype(int), random_state=42)
    tr_12 = tr_12.reset_index(drop=True)
    te_13 = df_eval[df_eval["grant_year"].astype(str) == "2013"].reset_index(drop=True)

    protocols = [
        ("10-Fold CV", cv_splits, None, None),
        ("2011->2012", None, tr_11, te_12),
        ("2012->2013", None, tr_12, te_13),
    ]
    models_list = ["RandomForest", "LightGBM", "XGBoost"]

    stages = [
        ("A0_Baseline_Lin23", "balanced_fixed", LIN_23_COLS),
        ("A1_Lin23_plus_Lai12_Raw", "balanced_fixed", LIN_23_COLS + LAI_12_COLS),
        ("A2_PhaseA_Clean", "balanced_fixed", PHASE_A_CLEAN_COLS),
        ("A2b_PhaseA_Pruned_Optimal", "balanced_fixed", pruned_cols),
        ("A3a_Balanced_TunedTau", "balanced_tuned", PHASE_A_CLEAN_COLS),
        ("A3b_Natural_Weighted_TunedTau", "natural_weighted", PHASE_A_CLEAN_COLS),
        ("A3c_Natural_Calibrated_TunedTau", "natural_calibrated", PHASE_A_CLEAN_COLS),
        ("A4_Inductive_Hierarchical_TE", "natural_calibrated_te", PHASE_A_CLEAN_COLS + ["te_hier_assignee_ipc3"]),
    ]

    ablation_rows = []
    # Cache A3c calibrated predictions per (protocol, model) for A5 Catalog Integration & Decile Precision
    a3c_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    decile_store: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]] = {}

    for stage_name, stage_mode, feat_cols in stages:
        logger.info("=" * 80)
        logger.info(f"RUNNING STAGE: {stage_name} ({len(feat_cols)} features, mode={stage_mode})")
        logger.info("=" * 80)

        for model_name in models_list:
            for proto_name, splits_cv, tr_hold, te_hold in protocols:
                if splits_cv is not None:
                    fold_m = []
                    oof_probs_all = []
                    oof_y_all = []
                    taus = []
                    tot_time = 0.0

                    for f_idx, (tr_i, va_i) in enumerate(splits_cv):
                        d_tr = df_eval.iloc[tr_i].reset_index(drop=True)
                        d_va = df_eval.iloc[va_i].reset_index(drop=True)
                        y_tr = d_tr["label_year12"].astype(int).to_numpy()
                        y_va = d_va["label_year12"].astype(int).to_numpy()

                        if stage_mode == "natural_calibrated_te":
                            te_tr_arr, te_va_arr = compute_inductive_oof_te(d_tr, d_va, y_tr, grp_ipc3, m=10.0)
                            d_tr["te_hier_assignee_ipc3"] = te_tr_arr
                            d_va["te_hier_assignee_ipc3"] = te_va_arr
                            run_mode = "natural_calibrated"
                        else:
                            run_mode = stage_mode

                        oof_tr, p_va, tau, dt = fit_and_predict_stage(
                            run_mode, model_name, d_tr, d_va, feat_cols, y_tr, seed=42 + f_idx
                        )
                        tot_time += dt
                        taus.append(tau)
                        fold_m.append(compute_full_metrics(y_va, p_va, threshold=tau))
                        oof_probs_all.append(p_va)
                        oof_y_all.append(y_va)

                        if stage_name == "A3c_Natural_Calibrated_TunedTau":
                            a3c_cache[(proto_name, model_name)].append({
                                "pids_tr": d_tr["patent_id"].tolist(),
                                "y_tr": y_tr,
                                "oof_tr": oof_tr,
                                "pids_te": d_va["patent_id"].tolist(),
                                "y_te": y_va,
                                "p_te": p_va,
                                "tau": tau,
                            })

                    m_df = pd.DataFrame(fold_m)
                    mean_m = m_df.mean().to_dict()
                    std_m = m_df.std().to_dict()
                    ablation_rows.append({
                        "protocol": proto_name, "stage": stage_name, "num_features": len(feat_cols),
                        "model_name": model_name, "split_type": "cv_mean",
                        "avg_tau": float(np.mean(taus)), **mean_m, "train_time_sec": round(tot_time, 2),
                    })
                    ablation_rows.append({
                        "protocol": proto_name, "stage": stage_name, "num_features": len(feat_cols),
                        "model_name": model_name, "split_type": "cv_std",
                        "avg_tau": float(np.std(taus)), **std_m, "train_time_sec": 0.0,
                    })
                    if stage_name in {"A0_Baseline_Lin23", "A2_PhaseA_Clean", "A3c_Natural_Calibrated_TunedTau", "A4_Inductive_Hierarchical_TE"}:
                        decile_store[(proto_name, model_name, stage_name)] = (
                            np.concatenate(oof_y_all), np.concatenate(oof_probs_all)
                        )
                    logger.info(
                        f"  [{proto_name}] {model_name:<12} | tau={np.mean(taus):.3f} | "
                        f"MacF1={mean_m['macro_f1']:.4f} | F1_C0={mean_m['f1_class0']:.4f} | "
                        f"AUC={mean_m['roc_auc']:.4f} | PR={mean_m['pr_auc']:.4f} | Brier={mean_m['brier_score']:.4f}"
                    )
                else:
                    d_tr = tr_hold.copy()
                    d_va = te_hold.copy()
                    y_tr = d_tr["label_year12"].astype(int).to_numpy()
                    y_va = d_va["label_year12"].astype(int).to_numpy()

                    if stage_mode == "natural_calibrated_te":
                        te_tr_arr, te_va_arr = compute_inductive_oof_te(d_tr, d_va, y_tr, grp_ipc3, m=10.0)
                        d_tr["te_hier_assignee_ipc3"] = te_tr_arr
                        d_va["te_hier_assignee_ipc3"] = te_va_arr
                        run_mode = "natural_calibrated"
                    else:
                        run_mode = stage_mode

                    oof_tr, p_va, tau, dt = fit_and_predict_stage(
                        run_mode, model_name, d_tr, d_va, feat_cols, y_tr, seed=42
                    )
                    m = compute_full_metrics(y_va, p_va, threshold=tau)
                    ablation_rows.append({
                        "protocol": proto_name, "stage": stage_name, "num_features": len(feat_cols),
                        "model_name": model_name, "split_type": "holdout_test",
                        "avg_tau": tau, **m, "train_time_sec": round(dt, 2),
                    })
                    if stage_name == "A3c_Natural_Calibrated_TunedTau":
                        a3c_cache[(proto_name, model_name)].append({
                            "pids_tr": d_tr["patent_id"].tolist(),
                            "y_tr": y_tr,
                            "oof_tr": oof_tr,
                            "pids_te": d_va["patent_id"].tolist(),
                            "y_te": y_va,
                            "p_te": p_va,
                            "tau": tau,
                        })
                    if stage_name in {"A0_Baseline_Lin23", "A2_PhaseA_Clean", "A3c_Natural_Calibrated_TunedTau", "A4_Inductive_Hierarchical_TE"}:
                        decile_store[(proto_name, model_name, stage_name)] = (y_va, p_va)
                    logger.info(
                        f"  [{proto_name}] {model_name:<12} | tau={tau:.3f} | "
                        f"MacF1={m['macro_f1']:.4f} | F1_C0={m['f1_class0']:.4f} | "
                        f"AUC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | Brier={m['brier_score']:.4f}"
                    )

    # -------------------------------------------------------------------------
    # Stage A5: Lin (2015) Catalog Integration (Eqs. 2-3 + Gating alpha)
    # -------------------------------------------------------------------------
    logger.info("=" * 80)
    logger.info("RUNNING STAGE: A5_Lin2015_Catalog_Integration (w, alpha, eps, group grid)")
    logger.info("=" * 80)

    w_grid = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    alpha_grid = [0.15, 0.20, 0.25, 0.30, 0.50]
    eps_grid = [1e-6, 1.0]
    unseen_grid = ["keep_base", "enhance"]
    group_defs = {
        "assignee_ipc3": grp_ipc3,
        "assignee_cpc4": grp_cpc4,
        "f500_ipc3": grp_f500_ipc3,
    }

    catalog_grid_rows = []
    # Full grid sweep on inner-OOF training predictions (and test evaluations logged for diagnostic table)
    # Inner selection picks best (w, alpha, eps, unseen) strictly on inner OOF!
    for model_name in models_list:
        for proto_name, _, _, _ in protocols:
            folds_data = a3c_cache[(proto_name, model_name)]

            # 1. Canonical Lin (w=1.0, alpha=0.50, eps=1.0, keep_base) and Inner-OOF Tuned
            fold_m_w1 = []
            fold_m_tuned = []
            y_all_a5_w1, p_all_a5_w1 = [], []
            y_all_a5_tu, p_all_a5_tu = [], []

            for f_idx, fd in enumerate(folds_data):
                pids_tr, y_tr, oof_tr = fd["pids_tr"], fd["y_tr"], fd["oof_tr"]
                pids_te, y_te, p_te_base, tau = fd["pids_te"], fd["y_te"], fd["p_te"], fd["tau"]

                c1_prior, c0_prior, tr_rates = compute_training_group_rates(pids_tr, y_tr, grp_ipc3)

                # Inner OOF split on training data to select (w, alpha, eps, unseen) leak-free
                # Only compute full grid on Fold 1 of CV (for speed & CV sweep log) and on Holdouts,
                # or quickly on every fold using fast numpy/dict lookup!
                best_cfg = (1.0, 0.50, 1.0, "keep_base")
                best_inner_f1 = -1.0
                skf_cat = StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + f_idx)
                in_splits = list(skf_cat.split(oof_tr, y_tr))

                # Precompute inner training group stats for the 3 inner folds
                in_pre = []
                for itr, iva in in_splits:
                    c1_i, c0_i, r_i = compute_training_group_rates(
                        [pids_tr[i] for i in itr], y_tr[itr], grp_ipc3
                    )
                    in_pre.append((
                        [pids_tr[i] for i in iva], y_tr[iva], oof_tr[iva], c1_i, c0_i, r_i
                    ))

                for eps_val in eps_grid:
                    for unseen_val in unseen_grid:
                        for w_val in w_grid:
                            for a_val in alpha_grid:
                                # Skip redundant alpha checks when w=0
                                if w_val == 0.0 and a_val != 0.50:
                                    continue
                                in_f1s = []
                                for p_va_i, y_va_i, pb_va_i, c1_i, c0_i, r_i in in_pre:
                                    pe_i = apply_lin_catalog_integration(
                                        pb_va_i, p_va_i, grp_ipc3, c1_i, c0_i, r_i,
                                        w=w_val, alpha=a_val, eps=eps_val,
                                        pred_threshold=tau, unseen_policy=unseen_val,
                                    )
                                    m_i = compute_full_metrics(y_va_i, pe_i, threshold=tau)
                                    in_f1s.append(m_i["macro_f1"])
                                mean_in_f1 = float(np.mean(in_f1s))

                                if f_idx == 0:
                                    # Also record test-side evaluation for diagnostic grid table
                                    pe_te_diag = apply_lin_catalog_integration(
                                        p_te_base, pids_te, grp_ipc3, c1_prior, c0_prior, tr_rates,
                                        w=w_val, alpha=a_val, eps=eps_val,
                                        pred_threshold=tau, unseen_policy=unseen_val,
                                    )
                                    m_te_diag = compute_full_metrics(y_te, pe_te_diag, threshold=tau)
                                    catalog_grid_rows.append({
                                        "protocol": proto_name, "model_name": model_name,
                                        "group_type": "assignee_ipc3", "eps": eps_val,
                                        "unseen_policy": unseen_val, "w": w_val, "alpha": a_val,
                                        "inner_oof_macro_f1": mean_in_f1,
                                        "eval_macro_f1": m_te_diag["macro_f1"],
                                        "eval_f1_class0": m_te_diag["f1_class0"],
                                        "eval_roc_auc": m_te_diag["roc_auc"],
                                        "eval_pr_auc": m_te_diag["pr_auc"],
                                        "eval_brier": m_te_diag["brier_score"],
                                    })

                                if mean_in_f1 > best_inner_f1:
                                    best_inner_f1 = mean_in_f1
                                    best_cfg = (w_val, a_val, eps_val, unseen_val)

                # Evaluate canonical Lin w=1.0, alpha=0.50, eps=1.0
                p_w1 = apply_lin_catalog_integration(
                    p_te_base, pids_te, grp_ipc3, c1_prior, c0_prior, tr_rates,
                    w=1.0, alpha=0.50, eps=1.0, pred_threshold=tau, unseen_policy="keep_base",
                )
                fold_m_w1.append(compute_full_metrics(y_te, p_w1, threshold=tau))
                y_all_a5_w1.append(y_te)
                p_all_a5_w1.append(p_w1)

                # Evaluate inner-OOF selected best_cfg
                w_b, a_b, e_b, u_b = best_cfg
                p_tu = apply_lin_catalog_integration(
                    p_te_base, pids_te, grp_ipc3, c1_prior, c0_prior, tr_rates,
                    w=w_b, alpha=a_b, eps=e_b, pred_threshold=tau, unseen_policy=u_b,
                )
                fold_m_tuned.append(compute_full_metrics(y_te, p_tu, threshold=tau))
                y_all_a5_tu.append(y_te)
                p_all_a5_tu.append(p_tu)

                # Secondary group comparison on fold 0 / holdout (assignee_cpc4 & f500_ipc3 at w=1, alpha=0.5)
                if f_idx == 0:
                    for g_label in ["assignee_cpc4", "f500_ipc3"]:
                        g_map_sec = group_defs[g_label]
                        c1_s, c0_s, r_s = compute_training_group_rates(pids_tr, y_tr, g_map_sec)
                        for w_val in [0.5, 1.0, 2.0]:
                            pe_s = apply_lin_catalog_integration(
                                p_te_base, pids_te, g_map_sec, c1_s, c0_s, r_s,
                                w=w_val, alpha=0.50, eps=1.0, pred_threshold=tau, unseen_policy="keep_base",
                            )
                            m_s = compute_full_metrics(y_te, pe_s, threshold=tau)
                            catalog_grid_rows.append({
                                "protocol": proto_name, "model_name": model_name,
                                "group_type": g_label, "eps": 1.0, "unseen_policy": "keep_base",
                                "w": w_val, "alpha": 0.50, "inner_oof_macro_f1": np.nan,
                                "eval_macro_f1": m_s["macro_f1"],
                                "eval_f1_class0": m_s["f1_class0"],
                                "eval_roc_auc": m_s["roc_auc"],
                                "eval_pr_auc": m_s["pr_auc"],
                                "eval_brier": m_s["brier_score"],
                            })

            split_lbl = "cv_mean" if proto_name == "10-Fold CV" else "holdout_test"
            for st_lbl, f_list, y_l, p_l in [
                ("A5_Lin2015_Catalog_w1", fold_m_w1, y_all_a5_w1, p_all_a5_w1),
                ("A5_Lin2015_Catalog_Tuned", fold_m_tuned, y_all_a5_tu, p_all_a5_tu),
            ]:
                m_agg = pd.DataFrame(f_list).mean().to_dict()
                ablation_rows.append({
                    "protocol": proto_name, "stage": st_lbl, "num_features": len(PHASE_A_CLEAN_COLS),
                    "model_name": model_name, "split_type": split_lbl,
                    "avg_tau": float(np.mean([fd["tau"] for fd in folds_data])),
                    **m_agg, "train_time_sec": 0.0,
                })
                decile_store[(proto_name, model_name, st_lbl)] = (
                    np.concatenate(y_l), np.concatenate(p_l)
                )
                logger.info(
                    f"  [{proto_name}] {model_name:<12} | {st_lbl:<24} | "
                    f"MacF1={m_agg['macro_f1']:.4f} | F1_C0={m_agg['f1_class0']:.4f} | "
                    f"AUC={m_agg['roc_auc']:.4f} | PR={m_agg['pr_auc']:.4f}"
                )

    # Save ablation table with deltas vs A0 and A1
    ab_df = pd.DataFrame(ablation_rows)
    a0_ref = ab_df[(ab_df["stage"] == "A0_Baseline_Lin23") & (ab_df["split_type"].isin(["cv_mean", "holdout_test"]))][
        ["protocol", "model_name", "macro_f1", "f1_class0", "roc_auc", "pr_auc"]
    ].rename(columns={c: f"{c}_a0" for c in ["macro_f1", "f1_class0", "roc_auc", "pr_auc"]})
    a1_ref = ab_df[(ab_df["stage"] == "A1_Lin23_plus_Lai12_Raw") & (ab_df["split_type"].isin(["cv_mean", "holdout_test"]))][
        ["protocol", "model_name", "macro_f1", "f1_class0", "roc_auc", "pr_auc"]
    ].rename(columns={c: f"{c}_a1" for c in ["macro_f1", "f1_class0", "roc_auc", "pr_auc"]})

    ab_df = ab_df.merge(a0_ref, on=["protocol", "model_name"], how="left").merge(a1_ref, on=["protocol", "model_name"], how="left")
    for base in ["a0", "a1"]:
        for mcol in ["macro_f1", "f1_class0", "roc_auc", "pr_auc"]:
            ab_df[f"delta_{mcol}_vs_{base}"] = ab_df[mcol] - ab_df[f"{mcol}_{base}"]

    ab_df.to_csv(args.out_dir / "phase_a_ablation_results.csv", index=False)
    logger.info(f"Saved ablation results to {args.out_dir / 'phase_a_ablation_results.csv'}")

    grid_df = pd.DataFrame(catalog_grid_rows)
    grid_df.to_csv(args.out_dir / "phase_a_catalog_grid.csv", index=False)
    logger.info(f"Saved catalog grid results ({len(grid_df)} rows) to {args.out_dir / 'phase_a_catalog_grid.csv'}")

    # Decile precision table
    dec_rows = []
    for (proto_name, model_name, st_lbl), (y_vec, p_vec) in sorted(decile_store.items()):
        tp = compute_tail_precision(y_vec, p_vec)
        dec_rows.append({"protocol": proto_name, "model_name": model_name, "stage": st_lbl, **tp})
    dec_df = pd.DataFrame(dec_rows)
    dec_df.to_csv(args.out_dir / "phase_a_decile_precision.csv", index=False)
    logger.info(f"Saved decile precision diagnostics to {args.out_dir / 'phase_a_decile_precision.csv'}")

    # Plot 1: Phase A Ablation Bar Plot (10-Fold CV Macro F1 & F1_C0 across models)
    cv_mean_df = ab_df[ab_df["split_type"] == "cv_mean"].copy()
    stage_order = [s[0] for s in stages] + ["A5_Lin2015_Catalog_w1", "A5_Lin2015_Catalog_Tuned"]
    short_labels = {
        "A0_Baseline_Lin23": "A0 Lin23",
        "A1_Lin23_plus_Lai12_Raw": "A1 +Lai12",
        "A2_PhaseA_Clean": "A2 Clean38",
        "A2b_PhaseA_Pruned_Optimal": "A2b Pruned",
        "A3a_Balanced_TunedTau": "A3a Bal+Tau",
        "A3b_Natural_Weighted_TunedTau": "A3b NatWt+Tau",
        "A3c_Natural_Calibrated_TunedTau": "A3c Calib+Tau",
        "A4_Inductive_Hierarchical_TE": "A4 +InductTE",
        "A5_Lin2015_Catalog_w1": "A5 Cat(w=1)",
        "A5_Lin2015_Catalog_Tuned": "A5 Cat(Tuned)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=False)
    x = np.arange(len(stage_order))
    width = 0.26
    colors = {"RandomForest": "#1f77b4", "LightGBM": "#2ca02c", "XGBoost": "#ff7f0e"}
    for idx_m, m_name in enumerate(models_list):
        sub_m = cv_mean_df[cv_mean_df["model_name"] == m_name].set_index("stage").reindex(stage_order)
        axes[0].bar(x + (idx_m - 1) * width, sub_m["macro_f1"], width, label=m_name, color=colors[m_name], alpha=0.88)
        axes[1].bar(x + (idx_m - 1) * width, sub_m["f1_class0"], width, label=m_name, color=colors[m_name], alpha=0.88)

    for ax, ttl, yl in zip(
        axes,
        ["10-Fold CV Macro F1 Across Phase A Stages", "10-Fold CV F1 (Abandoned / Class 0) Across Stages"],
        ["Macro F1", "F1 (Abandoned / Class 0)"],
    ):
        ax.set_xticks(x)
        ax.set_xticklabels([short_labels[s] for s in stage_order], rotation=35, ha="right", fontsize=8.5)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(ttl, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)
        ax.set_ylim(0.50, 0.72)

    plt.suptitle("Phase A Controlled Ablation Summary (Stage 3 Year 12 Maintenance)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(args.fig_dir / "phase_a_ablation_bar.png", dpi=180)
    plt.close(fig)

    # Plot 2: Decile / Tail Precision Plot (Best model on 10-Fold CV & Temporal Holdouts)
    best_cv = cv_mean_df[cv_mean_df["stage"] == "A3c_Natural_Calibrated_TunedTau"].sort_values("macro_f1", ascending=False).iloc[0]["model_name"]
    sub_dec = dec_df[(dec_df["model_name"] == best_cv) & (dec_df["protocol"] == "10-Fold CV")].copy()
    dec_stages = [
        ("A0_Baseline_Lin23", "A0 Baseline"),
        ("A3c_Natural_Calibrated_TunedTau", "A3c Calibrated"),
        ("A4_Inductive_Hierarchical_TE", "A4 +Induct TE"),
        ("A5_Lin2015_Catalog_w1", "A5 Catalog (w=1)"),
        ("A5_Lin2015_Catalog_Tuned", "A5 Catalog (Tuned)"),
    ]
    sub_dec = sub_dec.set_index("stage").reindex([s[0] for s in dec_stages])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    x_d = np.arange(len(dec_stages))
    w_d = 0.25
    for idx_p, (pct, col_c) in enumerate([(5, "#d62728"), (10, "#ff7f0e"), (20, "#9467bd")]):
        axes[0].bar(x_d + (idx_p - 1) * w_d, sub_dec[f"bottom_{pct}pct_aband_prec"], w_d, label=f"Bottom {pct}%", color=col_c, alpha=0.88)
    for idx_p, (pct, col_c) in enumerate([(5, "#1f77b4"), (10, "#2ca02c"), (20, "#17becf")]):
        axes[1].bar(x_d + (idx_p - 1) * w_d, sub_dec[f"top_{pct}pct_maint_prec"], w_d, label=f"Top {pct}%", color=col_c, alpha=0.88)

    axes[0].set_title(f"Bottom-Tail Abandonment Precision P(Y3=0) — {best_cv}", fontsize=10.5, fontweight="bold")
    axes[1].set_title(f"Top-Tail Maintenance Precision P(Y3=1) — {best_cv}", fontsize=10.5, fontweight="bold")
    for ax in axes:
        ax.set_xticks(x_d)
        ax.set_xticklabels([s[1] for s in dec_stages], rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Precision", fontsize=10)
        ax.set_ylim(0.50, 1.0)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9)
    plt.suptitle("Lin (2015) Tail Precision Diagnostic (10-Fold CV OOF)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(args.fig_dir / "catalog_integration_decile_precision.png", dpi=180)
    plt.close(fig)
    logger.info("Saved Phase A ablation & decile precision plots.")


if __name__ == "__main__":
    main()
