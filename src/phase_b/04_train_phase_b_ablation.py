#!/usr/bin/env python3
"""
src/phase_b/04_train_phase_b_ablation.py

Phase B - Step 4: Controlled Ablation, OOF Permutation Importance & Pruning,
Dual-Threshold & Prior-Shift Diagnostics (Memory-Safe Meta-Cache Architecture).

Evaluates RandomForest, LightGBM, and XGBoost under Natural + Platt sigmoid
calibration across:
  - Protocol A: 10-Fold Stratified CV (pooled 2011-2013 cohort, N=40,381)
  - Protocol B1: Temporal Holdout 2011 -> 2012
  - Protocol B2: Temporal Holdout 2012 -> 2013

Controlled Ablation Stages:
  - B0_PhaseA_A4_Anchor              : Phase A A4 champion (39 features)
  - B1_A4_plus_Velocity              : B0 + Family B1 citation trajectory/velocity (60)
  - B2_A4_plus_Structure             : B0 + Family B2 prosecution/claims/family (62)
  - B3a_TextOnly_Probe               : Standalone text & semantic signals (4)
  - B3b_A4_plus_Text_Portable        : B0 + portable B3 semantic + PCA16 + text probe (63)
  - B3c_A4_plus_Text_and_SemCentroid : B3b + fold-safe corporate semantic centroids (66)
  - B4_Full_PhaseB                   : B0 + B1 + B2 + B3c combined (110)
  - B5_Full_PhaseB_Pruned            : OOF Permutation-guided optimal pruned subset of B4
  - B6_Portable_Only_Reference       : Portable-only features from B4 (zero-shot NTU R&D anchor)

Outputs:
  - data/processed/phase_b/phase_b_meta_cache.npz
  - data/processed/phase_b/phase_b_ablation_results.csv
  - data/processed/phase_b/phase_b_decile_precision.csv
  - data/processed/phase_b/phase_b_permutation_importance.csv
  - data/processed/phase_b/phase_b_pruning_results.csv
  - data/processed/phase_b/phase_b_prior_shift_diagnostic.csv
  - data/processed/phase_b/optimal_pruned_features_phase_b.txt
  - data/processed/phase_b/pca32_sensitivity.txt
  - reports/figures/phase_b/phase_b_ablation_comparison.png
  - reports/figures/phase_b/phase_b_permutation_top20.png
  - reports/figures/phase_b/phase_b_decile_precision.png
  - reports/figures/phase_b/phase_b_threshold_shift_diagnostic.png
"""

import argparse
import collections
import gc
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-phase-b")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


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

B1_COLS: List[str] = [
    "fwd_cite_0_3_5y", "fwd_cite_3_5_7_5y", "fwd_cite_7_5_11_5y", "fwd_cite_total_11_5y",
    "fwd_cite_late_share", "fwd_cite_accel_ratio", "fwd_cite_slope", "fwd_cite_annual_slope",
    "has_fwd_cite_11_5y", "fwd_cite_time_to_first_days", "fwd_cite_lag_median", "fwd_cite_lag_std",
    "fwd_self_cite_7_5_11_5y", "fwd_ext_cite_7_5_11_5y", "cpc4_cite_momentum",
    "bwd_age_p25_days", "bwd_age_p75_days", "bwd_age_iqr_days",
    "bwd_examiner_cite_count", "bwd_applicant_cite_count", "bwd_examiner_cite_share",
]

B2_COLS: List[str] = [
    "clean_tx_count_pre_grant", "clean_tx_count_post_grant_11_5y",
    "clean_appeals_count", "clean_final_rejections_count", "clean_rce_or_oa_count",
    "clean_post_grant_petition_or_reexam_count", "has_post_grant_clean_tx",
    "inventor_team_size", "fam_us_apps_fil_0y", "fam_post_filing_us_apps_5y",
    "fam_post_filing_us_grants_5y", "is_continuation_text", "is_divisional_text", "is_cip_text",
    "num_dependent_claims", "indep_claim_share", "first_claim_word_count",
    "indep_claim_mean_words", "claim_word_count_std", "claim_word_count_max",
    "dep_to_indep_ratio", "assignee_cohort_patent_count", "assignee_cum_patents_prior",
]

B3_SEM_STATIC_COLS: List[str] = [
    "sem_novelty_prior", "sem_novelty_max_sim_prior", "sem_has_prior_peers",
    "sem_fwd_impact_11_5y", "sem_fwd_cite_sim_11_5y", "has_cohort_fwd_cite_emb",
    "sem_cpc_uniqueness",
]

PCA_16_COLS: List[str] = [f"emb_pca_{i}" for i in range(16)]
PCA_32_COLS: List[str] = [f"emb_pca_{i}" for i in range(32)]

B3_PORTABLE_COLS: List[str] = B3_SEM_STATIC_COLS + ["oof_text_logreg_prob"] + PCA_16_COLS
B3_CORP_COLS: List[str] = ["sem_maint_sim", "sem_abandon_sim", "sem_compat_diff"]
B3A_COLS: List[str] = [
    "oof_text_logreg_prob", "sem_cpc_uniqueness", "sem_novelty_prior", "sem_fwd_impact_11_5y",
]

B0_COLS: List[str] = PHASE_A_CLEAN_COLS + ["te_hier_assignee_ipc3"]
B4_ALL_COLS: List[str] = B0_COLS + B1_COLS + B2_COLS + B3_PORTABLE_COLS + B3_CORP_COLS

CORPORATE_ONLY_COLS = {
    "industry", "maint_compat_ipc", "abandon_compat_ipc", "compat_diff", "compat_ratio",
    "internal_seq_innovation", "te_hier_assignee_ipc3",
    "assignee_cohort_patent_count", "assignee_cum_patents_prior",
    "sem_maint_sim", "sem_abandon_sim", "sem_compat_diff",
}
B6_PORTABLE_COLS: List[str] = [c for c in B4_ALL_COLS if c not in CORPORATE_ONLY_COLS]

# Exact column order stored in phase_b_meta_cache.npz
META_COLS: List[str] = (
    ["te_hier_assignee_ipc3", "oof_text_logreg_prob"]
    + PCA_32_COLS
    + B3_CORP_COLS
)
META_COL_IDX: Dict[str, int] = {c: i for i, c in enumerate(META_COLS)}


def setup_logger() -> logging.Logger:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logger = logging.getLogger("04_train_phase_b_ablation")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def assign_feature_group(feat: str) -> str:
    if feat in PHASE_A_CLEAN_COLS or feat == "te_hier_assignee_ipc3":
        return "PhaseA_A4"
    if feat in B1_COLS:
        return "B1_Velocity"
    if feat in B2_COLS:
        return "B2_Structure"
    if feat in B3_PORTABLE_COLS or feat in B3_CORP_COLS or feat in PCA_32_COLS:
        return "B3_Semantic"
    return "Other"


# -----------------------------------------------------------------------------
# Inductive Hierarchical Target Encoding (Assignee x IPC3, m=10)
# -----------------------------------------------------------------------------
def fit_hierarchical_te_stats(
    assignees: np.ndarray, ipc_lists: List[List[str]], y: np.ndarray, m: float = 10.0
) -> Dict[str, Any]:
    global_prior = float(y.mean())
    ipc_sum: Dict[str, float] = collections.defaultdict(float)
    ipc_cnt: Dict[str, int] = collections.defaultdict(int)
    asg_sum: Dict[str, float] = collections.defaultdict(float)
    asg_cnt: Dict[str, int] = collections.defaultdict(int)
    pair_sum: Dict[Tuple[str, str], float] = collections.defaultdict(float)
    pair_cnt: Dict[Tuple[str, str], int] = collections.defaultdict(int)

    for a, ipcs, yi in zip(assignees, ipc_lists, y):
        fyi = float(yi)
        asg_sum[a] += fyi
        asg_cnt[a] += 1
        for c in ipcs:
            ipc_sum[c] += fyi
            ipc_cnt[c] += 1
            pair_sum[(a, c)] += fyi
            pair_cnt[(a, c)] += 1

    p_ipc = {c: (ipc_sum[c] + m * global_prior) / (ipc_cnt[c] + m) for c in ipc_cnt}
    p_asg = {a: (asg_sum[a] + m * global_prior) / (asg_cnt[a] + m) for a in asg_cnt}
    p_pair: Dict[Tuple[str, str], float] = {}
    for (a, c), cnt in pair_cnt.items():
        parent_prior = 0.5 * (p_asg[a] + p_ipc[c])
        p_pair[(a, c)] = (pair_sum[(a, c)] + m * parent_prior) / (cnt + m)
    return {"global_prior": global_prior, "p_ipc": p_ipc, "p_asg": p_asg, "p_pair": p_pair}


def transform_hierarchical_te(
    stats: Dict[str, Any], assignees: np.ndarray, ipc_lists: List[List[str]]
) -> np.ndarray:
    g = stats["global_prior"]
    p_ipc = stats["p_ipc"]
    p_asg = stats["p_asg"]
    p_pair = stats["p_pair"]
    out = np.empty(len(assignees), dtype=np.float32)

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
        out[i] = np.float32(np.mean(vals)) if vals else np.float32(g)
    return out


def compute_inductive_oof_te(
    pids_tr: List[str],
    pids_te: List[str],
    y_tr: np.ndarray,
    group_map: Dict[str, Tuple[str, List[str], str]],
    m: float = 10.0,
    n_inner: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    asg_tr = np.array([group_map[p][0] for p in pids_tr], dtype=object)
    ipc_tr = [group_map[p][1] for p in pids_tr]
    asg_te = np.array([group_map[p][0] for p in pids_te], dtype=object)
    ipc_te = [group_map[p][1] for p in pids_te]

    te_tr = np.zeros(len(pids_tr), dtype=np.float32)
    skf_in = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)
    for in_tr, in_va in skf_in.split(np.zeros(len(y_tr)), y_tr):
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
# Fold-Safe Semantic Portfolio Centroids (corporate-only)
# -----------------------------------------------------------------------------
def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-8, None)


def fit_semantic_centroids(
    E: np.ndarray, y: np.ndarray, assignees: np.ndarray, cpc4s: np.ndarray, min_cnt: int = 3
) -> Dict[str, Any]:
    dim = E.shape[1]
    g_maint = _l2_normalize_rows(E[y == 1].mean(axis=0, keepdims=True))[0] if (y == 1).any() else np.zeros(dim, dtype=np.float32)
    g_aband = _l2_normalize_rows(E[y == 0].mean(axis=0, keepdims=True))[0] if (y == 0).any() else np.zeros(dim, dtype=np.float32)

    cpc_m_sum: Dict[str, np.ndarray] = collections.defaultdict(lambda: np.zeros(dim, dtype=np.float32))
    cpc_m_cnt: Dict[str, int] = collections.defaultdict(int)
    cpc_a_sum: Dict[str, np.ndarray] = collections.defaultdict(lambda: np.zeros(dim, dtype=np.float32))
    cpc_a_cnt: Dict[str, int] = collections.defaultdict(int)

    asg_m_sum: Dict[str, np.ndarray] = collections.defaultdict(lambda: np.zeros(dim, dtype=np.float32))
    asg_m_cnt: Dict[str, int] = collections.defaultdict(int)
    asg_a_sum: Dict[str, np.ndarray] = collections.defaultdict(lambda: np.zeros(dim, dtype=np.float32))
    asg_a_cnt: Dict[str, int] = collections.defaultdict(int)

    for emb, yi, a, c in zip(E, y, assignees, cpc4s):
        if yi == 1:
            cpc_m_sum[c] += emb
            cpc_m_cnt[c] += 1
            asg_m_sum[a] += emb
            asg_m_cnt[a] += 1
        else:
            cpc_a_sum[c] += emb
            cpc_a_cnt[c] += 1
            asg_a_sum[a] += emb
            asg_a_cnt[a] += 1

    cpc_m = {c: _l2_normalize_rows(cpc_m_sum[c][None, :])[0] for c, cnt in cpc_m_cnt.items() if cnt >= min_cnt}
    cpc_a = {c: _l2_normalize_rows(cpc_a_sum[c][None, :])[0] for c, cnt in cpc_a_cnt.items() if cnt >= min_cnt}
    asg_m = {a: _l2_normalize_rows(asg_m_sum[a][None, :])[0] for a, cnt in asg_m_cnt.items() if cnt >= min_cnt}
    asg_a = {a: _l2_normalize_rows(asg_a_sum[a][None, :])[0] for a, cnt in asg_a_cnt.items() if cnt >= min_cnt}

    return {
        "g_maint": g_maint, "g_aband": g_aband,
        "cpc_m": cpc_m, "cpc_a": cpc_a,
        "asg_m": asg_m, "asg_a": asg_a,
    }


def transform_semantic_centroids(
    state: Dict[str, Any], E: np.ndarray, assignees: np.ndarray, cpc4s: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(E)
    dim = E.shape[1]
    M_mat = np.empty((n, dim), dtype=np.float32)
    A_mat = np.empty((n, dim), dtype=np.float32)
    gm, ga = state["g_maint"], state["g_aband"]
    cm, ca = state["cpc_m"], state["cpc_a"]
    am, aa = state["asg_m"], state["asg_a"]

    for i, (a, c) in enumerate(zip(assignees, cpc4s)):
        M_mat[i] = am.get(a, cm.get(c, gm))
        A_mat[i] = aa.get(a, ca.get(c, ga))

    sim_m = np.sum(E * M_mat, axis=1).astype(np.float32)
    sim_a = np.sum(E * A_mat, axis=1).astype(np.float32)
    diff = (sim_m - sim_a).astype(np.float32)
    return sim_m, sim_a, diff


def compute_fold_safe_semantic_centroids(
    E_tr: np.ndarray,
    E_te: np.ndarray,
    pids_tr: List[str],
    pids_te: List[str],
    y_tr: np.ndarray,
    group_map: Dict[str, Tuple[str, List[str], str]],
    n_inner: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    asg_tr = np.array([group_map[p][0] for p in pids_tr], dtype=object)
    cpc_tr = np.array([group_map[p][2] for p in pids_tr], dtype=object)
    asg_te = np.array([group_map[p][0] for p in pids_te], dtype=object)
    cpc_te = np.array([group_map[p][2] for p in pids_te], dtype=object)

    tr_out = np.zeros((len(pids_tr), 3), dtype=np.float32)
    skf_in = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)
    for in_tr, in_va in skf_in.split(np.zeros(len(y_tr)), y_tr):
        st = fit_semantic_centroids(
            E_tr[in_tr], y_tr[in_tr], asg_tr[in_tr], cpc_tr[in_tr], min_cnt=3
        )
        sm, sa, sd = transform_semantic_centroids(st, E_tr[in_va], asg_tr[in_va], cpc_tr[in_va])
        tr_out[in_va, 0] = sm
        tr_out[in_va, 1] = sa
        tr_out[in_va, 2] = sd

    full_st = fit_semantic_centroids(E_tr, y_tr, asg_tr, cpc_tr, min_cnt=3)
    sm_te, sa_te, sd_te = transform_semantic_centroids(full_st, E_te, asg_te, cpc_te)
    te_out = np.column_stack([sm_te, sa_te, sd_te]).astype(np.float32)
    return tr_out, te_out


# -----------------------------------------------------------------------------
# Fold-Safe Text Probe & PCA
# -----------------------------------------------------------------------------
def compute_fold_safe_text_probe_and_pca(
    E_tr: np.ndarray,
    E_te: np.ndarray,
    y_tr: np.ndarray,
    n_pca: int = 32,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    # Tune C inside training fold via 3-fold inner CV
    skf_tune = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    best_c = 0.5
    best_auc = -1.0
    for c_val in [0.1, 0.25, 0.5, 1.0, 2.0]:
        oof_tmp = np.zeros(len(y_tr), dtype=np.float32)
        for itr, iva in skf_tune.split(np.zeros(len(y_tr)), y_tr):
            lr = LogisticRegression(C=c_val, max_iter=300, solver="lbfgs", random_state=random_state)
            lr.fit(E_tr[itr], y_tr[itr])
            oof_tmp[iva] = lr.predict_proba(E_tr[iva])[:, 1]
        auc = float(roc_auc_score(y_tr, oof_tmp))
        if auc > best_auc:
            best_auc = auc
            best_c = c_val

    # 5-fold inner OOF for training rows
    oof_tr = np.zeros(len(y_tr), dtype=np.float32)
    skf_oof = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    for itr, iva in skf_oof.split(np.zeros(len(y_tr)), y_tr):
        lr = LogisticRegression(C=best_c, max_iter=300, solver="lbfgs", random_state=random_state)
        lr.fit(E_tr[itr], y_tr[itr])
        oof_tr[iva] = lr.predict_proba(E_tr[iva])[:, 1]

    lr_full = LogisticRegression(C=best_c, max_iter=300, solver="lbfgs", random_state=random_state)
    lr_full.fit(E_tr, y_tr)
    p_te = lr_full.predict_proba(E_te)[:, 1].astype(np.float32)

    pca = PCA(n_components=n_pca, svd_solver="randomized", iterated_power=4, random_state=random_state)
    pca_tr = pca.fit_transform(E_tr).astype(np.float32)
    pca_te = pca.transform(E_te).astype(np.float32)
    return oof_tr, p_te, pca_tr, pca_te, best_c


def compute_or_load_meta_cache(
    cache_path: Path,
    df_eval: pd.DataFrame,
    splits: List[Tuple[str, np.ndarray, np.ndarray]],
    cohort_patents_path: Path,
    emb_path: Path,
    group_map: Dict[str, Tuple[str, List[str], str]],
    logger: logging.Logger,
) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        logger.info(f"Loading precomputed fold-safe meta cache from {cache_path} ...")
        npz = np.load(cache_path)
        out = {k: npz[k] for k in npz.files}
        npz.close()
        return out

    logger.info("Computing fold-safe meta cache (TE, text LogisticRegression OOF, PCA-32, semantic centroids) ...")
    t0 = time.time()
    coh = pd.read_parquet(cohort_patents_path, columns=["patent_id"])
    coh["patent_id"] = coh["patent_id"].astype(str)
    pid_to_emb_idx = {pid: idx for idx, pid in enumerate(coh["patent_id"].tolist())}
    emb_all = np.load(emb_path)  # (55428, 768) float16

    eval_pids = df_eval["patent_id"].astype(str).tolist()
    eval_y = df_eval["label_year12"].astype(int).to_numpy()
    eval_emb_idx = np.array([pid_to_emb_idx[p] for p in eval_pids], dtype=np.int64)

    cache_dict: Dict[str, np.ndarray] = {}
    for split_key, tr_i, va_i in splits:
        ts = time.time()
        pids_tr = [eval_pids[i] for i in tr_i]
        pids_va = [eval_pids[i] for i in va_i]
        y_tr = eval_y[tr_i]

        te_tr, te_va = compute_inductive_oof_te(
            pids_tr, pids_va, y_tr, group_map, m=10.0, n_inner=5, random_state=42
        )

        E_tr = emb_all[eval_emb_idx[tr_i]].astype(np.float32)
        E_va = emb_all[eval_emb_idx[va_i]].astype(np.float32)

        oof_tr, p_va, pca_tr, pca_va, best_c = compute_fold_safe_text_probe_and_pca(
            E_tr, E_va, y_tr, n_pca=32, random_state=42
        )
        cen_tr, cen_va = compute_fold_safe_semantic_centroids(
            E_tr, E_va, pids_tr, pids_va, y_tr, group_map, n_inner=5, random_state=42
        )

        # Stack in META_COLS order (37 cols float32)
        mat_tr = np.column_stack([te_tr, oof_tr, pca_tr, cen_tr]).astype(np.float32)
        mat_va = np.column_stack([te_va, p_va, pca_va, cen_va]).astype(np.float32)
        cache_dict[f"{split_key}_tr"] = mat_tr
        cache_dict[f"{split_key}_va"] = mat_va
        logger.info(
            f"  Precomputed {split_key:<8} | N_tr={len(tr_i):,}, N_va={len(va_i):,} | "
            f"LR C={best_c:.2f} | {time.time() - ts:.1f}s"
        )

    del emb_all
    gc.collect()

    np.savez(cache_path, **cache_dict)
    logger.info(f"Saved meta cache ({cache_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")
    return cache_dict


# -----------------------------------------------------------------------------
# Modeling Helpers, Metrics, Thresholds
# -----------------------------------------------------------------------------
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


def make_model(model_name: str, random_state: int = 42, n_jobs: int = 6) -> Any:
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=n_jobs
        )
    if model_name == "LightGBM":
        return LGBMClassifier(
            n_estimators=200, learning_rate=0.05, random_state=random_state,
            verbose=-1, n_jobs=n_jobs
        )
    if model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=200, learning_rate=0.05, eval_metric="logloss",
            random_state=random_state, n_jobs=n_jobs
        )
    raise ValueError(f"Unknown model: {model_name}")


def tune_thresholds_dual(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """
    Finds two thresholds in [0.10, 0.90] strictly on inner training-side OOF probabilities:
      1. tau_macro_f1: maximizes Macro F1
      2. tau_f1_c0_balanced: maximizes 0.5 * Macro_F1 + 0.5 * F1_C0
    """
    taus = np.linspace(0.10, 0.90, 161)
    best_tau_mf1 = 0.50
    best_mf1 = -1.0
    best_tau_bal = 0.50
    best_bal = -1.0
    for tau in taus:
        y_pred = (y_prob >= tau).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
        mf1 = 0.5 * (f1[0] + f1[1])
        bal = 0.5 * mf1 + 0.5 * f1[0]
        if mf1 > best_mf1:
            best_mf1 = mf1
            best_tau_mf1 = float(tau)
        if bal > best_bal:
            best_bal = bal
            best_tau_bal = float(tau)
    return best_tau_mf1, best_tau_bal


def compute_full_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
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
    n = len(y_true)
    order = np.argsort(y_prob, kind="mergesort")
    y_sorted = y_true[order]
    out = {}
    for pct in [5, 10, 20]:
        k = max(1, int(round(n * pct / 100.0)))
        out[f"bottom_{pct}pct_aband_prec"] = float(1.0 - y_sorted[:k].mean())
        out[f"top_{pct}pct_maint_prec"] = float(y_sorted[-k:].mean())
    return out


def build_split_feature_frames(
    df_eval: pd.DataFrame,
    tr_i: np.ndarray,
    va_i: np.ndarray,
    split_key: str,
    meta_cache: Dict[str, np.ndarray],
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    base_cols = [c for c in feature_cols if c not in META_COL_IDX]
    meta_need = [c for c in feature_cols if c in META_COL_IDX]

    X_tr = df_eval.iloc[tr_i][base_cols].copy().reset_index(drop=True)
    X_va = df_eval.iloc[va_i][base_cols].copy().reset_index(drop=True)

    if meta_need:
        mat_tr = meta_cache[f"{split_key}_tr"]
        mat_va = meta_cache[f"{split_key}_va"]
        for c in meta_need:
            j = META_COL_IDX[c]
            X_tr[c] = mat_tr[:, j]
            X_va[c] = mat_va[:, j]

    # Preserve exact feature_cols ordering
    return X_tr[feature_cols], X_va[feature_cols]


def fit_and_predict_calibrated(
    model_name: str,
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    y_tr: np.ndarray,
    feature_cols: List[str],
    seed: int = 42,
    n_jobs: int = 6,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    t0 = time.time()
    # 3-fold inner OOF for dual threshold selection (no leakage into test/val)
    skf_cal = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    skf_in_cal = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_tr = np.zeros(len(X_tr), dtype=np.float64)
    for itr, iva in skf_cal.split(X_tr, y_tr):
        prep_in = build_preprocessor(feature_cols)
        X_itr = prep_in.fit_transform(X_tr.iloc[itr])
        X_iva = prep_in.transform(X_tr.iloc[iva])
        base_in = make_model(model_name, random_state=42, n_jobs=n_jobs)
        cal_in = CalibratedClassifierCV(base_in, method="sigmoid", cv=skf_in_cal)
        cal_in.fit(X_itr, y_tr[itr])
        oof_tr[iva] = cal_in.predict_proba(X_iva)[:, 1]

    tau_mf1, tau_bal = tune_thresholds_dual(y_tr, oof_tr)

    prep = build_preprocessor(feature_cols)
    X_tr_mat = prep.fit_transform(X_tr)
    X_va_mat = prep.transform(X_va)
    base_full = make_model(model_name, random_state=42, n_jobs=n_jobs)
    skf_full_cal = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cal_full = CalibratedClassifierCV(base_full, method="sigmoid", cv=skf_full_cal)
    cal_full.fit(X_tr_mat, y_tr)
    p_va = cal_full.predict_proba(X_va_mat)[:, 1]
    return oof_tr, p_va, tau_mf1, tau_bal, time.time() - t0


# -----------------------------------------------------------------------------
# OOF Permutation Importance & Pruning on B4
# -----------------------------------------------------------------------------
def run_oof_permutation_and_pruning(
    df_eval: pd.DataFrame,
    eval_y: np.ndarray,
    cv_splits: List[Tuple[str, np.ndarray, np.ndarray]],
    holdout_splits: List[Tuple[str, str, np.ndarray, np.ndarray]],
    meta_cache: Dict[str, np.ndarray],
    out_dir: Path,
    fig_dir: Path,
    logger: logging.Logger,
    force_rerun: bool = False,
) -> List[str]:
    opt_path = out_dir / "optimal_pruned_features_phase_b.txt"
    imp_path = out_dir / "phase_b_permutation_importance.csv"
    prun_path = out_dir / "phase_b_pruning_results.csv"
    if not force_rerun and opt_path.exists() and imp_path.exists() and prun_path.exists():
        with open(opt_path) as f:
            cached_pruned = [line.strip() for line in f if line.strip()]
        logger.info(
            f"Loaded existing Step 4A/4B outputs ({len(cached_pruned)} optimal features from {opt_path}); skipping perm/pruning rerun."
        )
        return cached_pruned

    logger.info("=" * 80)
    logger.info("STEP 4A: OOF PERMUTATION IMPORTANCE (B4 Full Features, 110 cols)")
    logger.info("=" * 80)

    rf_auc_mat = np.zeros((len(cv_splits), len(B4_ALL_COLS)), dtype=np.float64)
    rf_f1_mat = np.zeros((len(cv_splits), len(B4_ALL_COLS)), dtype=np.float64)
    xgb_auc_mat = np.zeros((len(cv_splits), len(B4_ALL_COLS)), dtype=np.float64)

    for f_idx, (split_key, tr_i, va_i) in enumerate(cv_splits):
        t_fold = time.time()
        X_tr, X_va = build_split_feature_frames(
            df_eval, tr_i, va_i, split_key, meta_cache, B4_ALL_COLS
        )
        y_tr = eval_y[tr_i]
        y_va = eval_y[va_i]

        # n_jobs=6 inside estimator, n_jobs=1 in permutation_importance to prevent 12x RAM fork
        rf_pipe = Pipeline([
            ("prep", build_preprocessor(B4_ALL_COLS)),
            ("clf", make_model("RandomForest", random_state=42 + f_idx, n_jobs=6)),
        ])
        rf_pipe.fit(X_tr, y_tr)
        perm_rf = permutation_importance(
            rf_pipe, X_va, y_va,
            scoring=["roc_auc", "f1_macro"],
            n_repeats=5, random_state=42 + f_idx, n_jobs=1,
        )
        rf_auc_mat[f_idx] = perm_rf["roc_auc"].importances_mean
        rf_f1_mat[f_idx] = perm_rf["f1_macro"].importances_mean

        xgb_pipe = Pipeline([
            ("prep", build_preprocessor(B4_ALL_COLS)),
            ("clf", make_model("XGBoost", random_state=42 + f_idx, n_jobs=6)),
        ])
        xgb_pipe.fit(X_tr, y_tr)
        perm_xgb = permutation_importance(
            xgb_pipe, X_va, y_va,
            scoring="roc_auc",
            n_repeats=5, random_state=42 + f_idx, n_jobs=1,
        )
        xgb_auc_mat[f_idx] = perm_xgb.importances_mean

        del rf_pipe, xgb_pipe, X_tr, X_va
        gc.collect()
        logger.info(f"  Perm Importance Fold {f_idx + 1}/10 done in {time.time() - t_fold:.1f}s")

    imp_df = pd.DataFrame({
        "feature": B4_ALL_COLS,
        "feature_group": [assign_feature_group(f) for f in B4_ALL_COLS],
        "is_portable": [f not in CORPORATE_ONLY_COLS for f in B4_ALL_COLS],
        "rf_perm_roc_auc_mean": rf_auc_mat.mean(axis=0),
        "rf_perm_roc_auc_std": rf_auc_mat.std(axis=0),
        "rf_perm_f1_macro_mean": rf_f1_mat.mean(axis=0),
        "rf_perm_f1_macro_std": rf_f1_mat.std(axis=0),
        "xgb_perm_roc_auc_mean": xgb_auc_mat.mean(axis=0),
        "xgb_perm_roc_auc_std": xgb_auc_mat.std(axis=0),
    }).sort_values("rf_perm_roc_auc_mean", ascending=False).reset_index(drop=True)
    imp_df["rf_rank"] = np.arange(1, len(imp_df) + 1)
    imp_df["xgb_rank"] = imp_df["xgb_perm_roc_auc_mean"].rank(ascending=False, method="min").astype(int)

    imp_path = out_dir / "phase_b_permutation_importance.csv"
    imp_df.to_csv(imp_path, index=False)
    logger.info(f"Saved OOF permutation importance to {imp_path}")
    logger.info("Top 20 B4 Features (RF OOF ROC-AUC Perm Importance):")
    for _, r in imp_df.head(20).iterrows():
        logger.info(
            f"  #{int(r['rf_rank']):>2} [{r['feature_group']:<12}] {r['feature']:<38} "
            f"RF={r['rf_perm_roc_auc_mean']:+.5f} | XGB={r['xgb_perm_roc_auc_mean']:+.5f} (XGB #{int(r['xgb_rank'])})"
        )

    # Plot Top 20 OOF Permutation Importances
    top20 = imp_df.head(20).iloc[::-1]
    grp_colors = {
        "PhaseA_A4": "#4C72B0",
        "B1_Velocity": "#DD8452",
        "B2_Structure": "#55A868",
        "B3_Semantic": "#C44E52",
    }
    colors = [grp_colors.get(g, "#8172B3") for g in top20["feature_group"]]
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.barh(top20["feature"], top20["rf_perm_roc_auc_mean"], xerr=top20["rf_perm_roc_auc_std"], color=colors, alpha=0.9)
    ax.set_xlabel("OOF Permutation Importance (Delta ROC-AUC)")
    ax.set_title("Phase B (B4 Full): Top 20 Features by Out-of-Fold Permutation Importance")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=col, label=lbl) for lbl, col in grp_colors.items()]
    ax.legend(handles=handles, loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(fig_dir / "phase_b_permutation_top20.png", dpi=180)
    plt.close(fig)

    # Permutation-guided iterative pruning sweep
    logger.info("=" * 80)
    logger.info("STEP 4B: PERMUTATION-GUIDED PRUNING SWEEP (B4 -> B5)")
    logger.info("=" * 80)

    ranked_feats = imp_df["feature"].tolist()
    k_grid = [110, 95, 80, 70, 60, 50, 45, 40, 35, 30, 25, 20, 15]
    pruning_rows = []

    def eval_rf_subset(feat_sub: List[str]) -> Dict[str, float]:
        cv_aucs, cv_prs, cv_f1s = [], [], []
        for split_key, tr_i, va_i in cv_splits:
            X_tr, X_va = build_split_feature_frames(
                df_eval, tr_i, va_i, split_key, meta_cache, feat_sub
            )
            prep = build_preprocessor(feat_sub)
            X_tr_m = prep.fit_transform(X_tr)
            X_va_m = prep.transform(X_va)
            clf = make_model("RandomForest", random_state=42, n_jobs=6)
            clf.fit(X_tr_m, eval_y[tr_i])
            p_va = clf.predict_proba(X_va_m)[:, 1]
            y_va = eval_y[va_i]
            cv_aucs.append(roc_auc_score(y_va, p_va))
            cv_prs.append(average_precision_score(y_va, p_va))
            cv_f1s.append(compute_full_metrics(y_va, p_va, 0.60)["macro_f1"])

        hold_res = {}
        for proto_name, split_key, tr_i, va_i in holdout_splits:
            X_tr, X_va = build_split_feature_frames(
                df_eval, tr_i, va_i, split_key, meta_cache, feat_sub
            )
            prep = build_preprocessor(feat_sub)
            X_tr_m = prep.fit_transform(X_tr)
            X_va_m = prep.transform(X_va)
            clf = make_model("RandomForest", random_state=42, n_jobs=6)
            clf.fit(X_tr_m, eval_y[tr_i])
            p_va = clf.predict_proba(X_va_m)[:, 1]
            y_va = eval_y[va_i]
            hold_res[f"{proto_name}_auc"] = float(roc_auc_score(y_va, p_va))
            hold_res[f"{proto_name}_f1"] = float(compute_full_metrics(y_va, p_va, 0.60)["macro_f1"])

        return {
            "cv_roc_auc": float(np.mean(cv_aucs)),
            "cv_pr_auc": float(np.mean(cv_prs)),
            "cv_macro_f1_at_060": float(np.mean(cv_f1s)),
            **hold_res,
        }

    for k in k_grid:
        t_k = time.time()
        sub = ranked_feats[:k]
        m = eval_rf_subset(sub)
        m["num_features"] = k
        m["dropped_last"] = ranked_feats[k - 1] if k < 110 else "NONE"
        pruning_rows.append(m)
        logger.info(
            f"  k={k:>3} | CV AUC={m['cv_roc_auc']:.4f} | PR-AUC={m['cv_pr_auc']:.4f} | "
            f"11->12 AUC={m['2011->2012_auc']:.4f} | 12->13 AUC={m['2012->2013_auc']:.4f} ({time.time() - t_k:.1f}s)"
        )

    prun_df = pd.DataFrame(pruning_rows)
    prun_path = out_dir / "phase_b_pruning_results.csv"
    prun_df.to_csv(prun_path, index=False)

    # Optimal pruned subset: smallest k among strictly smaller subsets whose cv_roc_auc >= max_auc - 0.0005
    sub_smaller = prun_df[prun_df["num_features"] < len(B4_ALL_COLS)].copy()
    peak_auc = float(prun_df["cv_roc_auc"].max())
    cands = sub_smaller[sub_smaller["cv_roc_auc"] >= peak_auc - 0.0005]
    if cands.empty:
        best_row = sub_smaller.sort_values("cv_roc_auc", ascending=False).iloc[0]
    else:
        best_row = cands.sort_values("num_features", ascending=True).iloc[0]

    best_k = int(best_row["num_features"])
    best_pruned = ranked_feats[:best_k]
    with open(out_dir / "optimal_pruned_features_phase_b.txt", "w") as f:
        for col in best_pruned:
            f.write(f"{col}\n")
    logger.info(
        f"Selected B5 optimal pruned k={best_k} (CV ROC-AUC={best_row['cv_roc_auc']:.4f} vs peak={peak_auc:.4f})"
    )
    return best_pruned


# -----------------------------------------------------------------------------
# Main Pipeline
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phase B Step 4: Controlled Ablation & Diagnostics.")
    parser.add_argument("--phase-a-file", type=Path, default=Path("data/processed/phase_a/lin_plus_lai_phase_a_features.parquet"))
    parser.add_argument("--phase-b-tab-file", type=Path, default=Path("data/processed/phase_b/phase_b_tabular_features.parquet"))
    parser.add_argument("--phase-b-sem-file", type=Path, default=Path("data/processed/phase_b/phase_b_semantic_features.parquet"))
    parser.add_argument("--groups-file", type=Path, default=Path("data/processed/phase_a/patent_source_groups.parquet"))
    parser.add_argument("--cohort-patents-file", type=Path, default=Path("data/interim/cohort_patents.parquet"))
    parser.add_argument("--emb-file", type=Path, default=Path("data/processed/phase_b/patent_embeddings_fp16.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/phase_b"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures/phase_b"))
    args = parser.parse_args()

    logger = setup_logger()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    logger.info("Loading Phase A + Phase B tabular + semantic parquet files ...")
    df_a = pd.read_parquet(args.phase_a_file)
    df_bt = pd.read_parquet(args.phase_b_tab_file)
    df_bs = pd.read_parquet(args.phase_b_sem_file)
    for d in (df_a, df_bt, df_bs):
        d["patent_id"] = d["patent_id"].astype(str)

    bt_cols = ["patent_id"] + B1_COLS + B2_COLS
    bs_cols = ["patent_id"] + B3_SEM_STATIC_COLS
    df = df_a.merge(df_bt[bt_cols], on="patent_id", how="inner")
    df = df.merge(df_bs[bs_cols], on="patent_id", how="inner")
    del df_a, df_bt, df_bs
    gc.collect()

    df_eval = df[~df["is_baseline_2010"]].reset_index(drop=True)
    del df
    gc.collect()

    # Cast numeric feature columns to float32 to minimize memory footprint
    for col in df_eval.columns:
        if col not in {"patent_id", "grant_year", "f500_company_name", "industry", "is_baseline_2010", "label_year12"}:
            df_eval[col] = df_eval[col].astype(np.float32)

    eval_y = df_eval["label_year12"].astype(int).to_numpy()
    logger.info(
        f"Eval cohort loaded: N={len(df_eval):,} | PosRate(Y3=1)={eval_y.mean():.4f}"
    )

    grp_df = pd.read_parquet(args.groups_file)
    grp_df["patent_id"] = grp_df["patent_id"].astype(str)
    group_map: Dict[str, Tuple[str, List[str], str]] = {}
    for r in grp_df.itertuples(index=False):
        cpc4_lst = list(r.cpc4_list)
        cpc4_0 = str(cpc4_lst[0]) if cpc4_lst else "UNK"
        group_map[str(r.patent_id)] = (str(r.assignee_id), list(r.ipc3_list), cpc4_0)
    del grp_df
    gc.collect()

    # Define exact CV & holdout splits matching Phase A
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_splits: List[Tuple[str, np.ndarray, np.ndarray]] = [
        (f"cv_{i}", tr_i, va_i) for i, (tr_i, va_i) in enumerate(skf.split(df_eval, eval_y))
    ]

    idx_11 = np.where(df_eval["grant_year"].astype(str) == "2011")[0]
    y_11 = eval_y[idx_11]
    tr_11_idx, _ = train_test_split(idx_11, test_size=0.20, stratify=y_11, random_state=42)
    tr_11_idx = np.sort(tr_11_idx)
    te_12_idx = np.where(df_eval["grant_year"].astype(str) == "2012")[0]

    idx_12 = np.where(df_eval["grant_year"].astype(str) == "2012")[0]
    y_12 = eval_y[idx_12]
    tr_12_idx, _ = train_test_split(idx_12, test_size=0.20, stratify=y_12, random_state=42)
    tr_12_idx = np.sort(tr_12_idx)
    te_13_idx = np.where(df_eval["grant_year"].astype(str) == "2013")[0]

    holdout_splits: List[Tuple[str, str, np.ndarray, np.ndarray]] = [
        ("2011->2012", "h_11_12", tr_11_idx, te_12_idx),
        ("2012->2013", "h_12_13", tr_12_idx, te_13_idx),
    ]
    all_splits_for_cache = cv_splits + [(s[1], s[2], s[3]) for s in holdout_splits]

    meta_cache = compute_or_load_meta_cache(
        args.out_dir / "phase_b_meta_cache.npz",
        df_eval, all_splits_for_cache,
        args.cohort_patents_file, args.emb_file, group_map, logger,
    )

    # Step 4A & 4B: OOF Permutation Importance & Pruning on B4
    pruned_b5_cols = run_oof_permutation_and_pruning(
        df_eval, eval_y, cv_splits, holdout_splits, meta_cache, args.out_dir, args.fig_dir, logger
    )

    # Step 4C: Controlled Ablation (B0 -> B6) across 3 models x 3 protocols
    stages = [
        ("B0_PhaseA_A4_Anchor", B0_COLS),
        ("B1_A4_plus_Velocity", B0_COLS + B1_COLS),
        ("B2_A4_plus_Structure", B0_COLS + B2_COLS),
        ("B3a_TextOnly_Probe", B3A_COLS),
        ("B3b_A4_plus_Text_Portable", B0_COLS + B3_PORTABLE_COLS),
        ("B3c_A4_plus_Text_and_SemCentroid", B0_COLS + B3_PORTABLE_COLS + B3_CORP_COLS),
        ("B4_Full_PhaseB", B4_ALL_COLS),
        ("B5_Full_PhaseB_Pruned", pruned_b5_cols),
        ("B6_Portable_Only_Reference", B6_PORTABLE_COLS),
    ]
    models_list = ["RandomForest", "LightGBM", "XGBoost"]

    ablation_rows = []
    decile_rows = []
    prior_shift_rows = []
    b0_ref: Dict[Tuple[str, str], Dict[str, float]] = {}

    for stage_name, feat_cols in stages:
        logger.info("=" * 80)
        logger.info(f"RUNNING STAGE: {stage_name} ({len(feat_cols)} features)")
        logger.info("=" * 80)

        for model_name in models_list:
            # 1) 10-Fold Stratified CV
            fold_m_mf1, fold_m_bal = [], []
            taus_mf1, taus_bal = [], []
            oof_y_all, oof_p_all = [], []
            oof_tr_means, oof_va_means = [], []
            tot_time = 0.0

            for f_idx, (split_key, tr_i, va_i) in enumerate(cv_splits):
                X_tr, X_va = build_split_feature_frames(
                    df_eval, tr_i, va_i, split_key, meta_cache, feat_cols
                )
                y_tr = eval_y[tr_i]
                y_va = eval_y[va_i]
                _, p_va, tau_mf1, tau_bal, dt = fit_and_predict_calibrated(
                    model_name, X_tr, X_va, y_tr, feat_cols, seed=42 + f_idx, n_jobs=6
                )
                tot_time += dt
                taus_mf1.append(tau_mf1)
                taus_bal.append(tau_bal)
                fold_m_mf1.append(compute_full_metrics(y_va, p_va, tau_mf1))
                fold_m_bal.append(compute_full_metrics(y_va, p_va, tau_bal))
                oof_y_all.append(y_va)
                oof_p_all.append(p_va)
                oof_tr_means.append(float(y_tr.mean()))
                oof_va_means.append(float(p_va.mean()))

            m_df_mf1 = pd.DataFrame(fold_m_mf1)
            m_df_bal = pd.DataFrame(fold_m_bal)
            mean_mf1 = m_df_mf1.mean().to_dict()
            std_mf1 = m_df_mf1.std().to_dict()
            mean_bal = m_df_bal.mean().to_dict()

            if stage_name == "B0_PhaseA_A4_Anchor":
                b0_ref[("10-Fold CV", model_name)] = mean_mf1

            y_oof_cat = np.concatenate(oof_y_all)
            p_oof_cat = np.concatenate(oof_p_all)
            tail = compute_tail_precision(y_oof_cat, p_oof_cat)
            decile_rows.append({
                "protocol": "10-Fold CV", "stage": stage_name, "model_name": model_name,
                **tail,
            })
            prior_shift_rows.append({
                "protocol": "10-Fold CV", "stage": stage_name, "model_name": model_name,
                "train_pos_rate": float(np.mean(oof_tr_means)),
                "test_pos_rate": float(y_oof_cat.mean()),
                "mean_pred_prob": float(p_oof_cat.mean()),
                "pred_minus_actual_prob": float(p_oof_cat.mean() - y_oof_cat.mean()),
                "tau_macro_f1": float(np.mean(taus_mf1)),
                "macro_f1_at_tau_mf1": mean_mf1["macro_f1"],
                "f1_class0_at_tau_mf1": mean_mf1["f1_class0"],
                "tau_f1_c0_balanced": float(np.mean(taus_bal)),
                "macro_f1_at_tau_bal": mean_bal["macro_f1"],
                "f1_class0_at_tau_bal": mean_bal["f1_class0"],
                "roc_auc": mean_mf1["roc_auc"],
                "brier_score": mean_mf1["brier_score"],
            })

            ablation_rows.append({
                "protocol": "10-Fold CV", "stage": stage_name, "num_features": len(feat_cols),
                "model_name": model_name, "split_type": "cv_mean",
                "avg_tau": float(np.mean(taus_mf1)), **mean_mf1,
                "tau_bal": float(np.mean(taus_bal)),
                "macro_f1_bal": mean_bal["macro_f1"],
                "f1_class0_bal": mean_bal["f1_class0"],
                "f1_class1_bal": mean_bal["f1_class1"],
                "train_time_sec": round(tot_time, 2),
            })
            ablation_rows.append({
                "protocol": "10-Fold CV", "stage": stage_name, "num_features": len(feat_cols),
                "model_name": model_name, "split_type": "cv_std",
                "avg_tau": float(np.std(taus_mf1)), **std_mf1,
                "tau_bal": float(np.std(taus_bal)),
                "macro_f1_bal": float(m_df_bal["macro_f1"].std()),
                "f1_class0_bal": float(m_df_bal["f1_class0"].std()),
                "f1_class1_bal": float(m_df_bal["f1_class1"].std()),
                "train_time_sec": 0.0,
            })

            logger.info(
                f"  [10-Fold CV] {model_name:<12} | tau={np.mean(taus_mf1):.3f} | "
                f"MacF1={mean_mf1['macro_f1']:.4f} | F1_C0={mean_mf1['f1_class0']:.4f} | "
                f"AUC={mean_mf1['roc_auc']:.4f} | PR={mean_mf1['pr_auc']:.4f} | "
                f"BalTau={np.mean(taus_bal):.3f} (F1_C0={mean_bal['f1_class0']:.4f}) | {tot_time:.1f}s"
            )

            # 2) Temporal Holdouts
            for proto_name, split_key, tr_i, va_i in holdout_splits:
                X_tr, X_va = build_split_feature_frames(
                    df_eval, tr_i, va_i, split_key, meta_cache, feat_cols
                )
                y_tr = eval_y[tr_i]
                y_va = eval_y[va_i]
                _, p_va, tau_mf1, tau_bal, dt = fit_and_predict_calibrated(
                    model_name, X_tr, X_va, y_tr, feat_cols, seed=42, n_jobs=6
                )
                m_mf1 = compute_full_metrics(y_va, p_va, tau_mf1)
                m_bal = compute_full_metrics(y_va, p_va, tau_bal)

                if stage_name == "B0_PhaseA_A4_Anchor":
                    b0_ref[(proto_name, model_name)] = m_mf1

                tail_h = compute_tail_precision(y_va, p_va)
                decile_rows.append({
                    "protocol": proto_name, "stage": stage_name, "model_name": model_name,
                    **tail_h,
                })
                prior_shift_rows.append({
                    "protocol": proto_name, "stage": stage_name, "model_name": model_name,
                    "train_pos_rate": float(y_tr.mean()),
                    "test_pos_rate": float(y_va.mean()),
                    "mean_pred_prob": float(p_va.mean()),
                    "pred_minus_actual_prob": float(p_va.mean() - y_va.mean()),
                    "tau_macro_f1": tau_mf1,
                    "macro_f1_at_tau_mf1": m_mf1["macro_f1"],
                    "f1_class0_at_tau_mf1": m_mf1["f1_class0"],
                    "tau_f1_c0_balanced": tau_bal,
                    "macro_f1_at_tau_bal": m_bal["macro_f1"],
                    "f1_class0_at_tau_bal": m_bal["f1_class0"],
                    "roc_auc": m_mf1["roc_auc"],
                    "brier_score": m_mf1["brier_score"],
                })
                ablation_rows.append({
                    "protocol": proto_name, "stage": stage_name, "num_features": len(feat_cols),
                    "model_name": model_name, "split_type": "holdout_test",
                    "avg_tau": tau_mf1, **m_mf1,
                    "tau_bal": tau_bal,
                    "macro_f1_bal": m_bal["macro_f1"],
                    "f1_class0_bal": m_bal["f1_class0"],
                    "f1_class1_bal": m_bal["f1_class1"],
                    "train_time_sec": round(dt, 2),
                })
                logger.info(
                    f"  [{proto_name:<10}] {model_name:<12} | tau={tau_mf1:.3f} | "
                    f"MacF1={m_mf1['macro_f1']:.4f} | F1_C0={m_mf1['f1_class0']:.4f} | "
                    f"AUC={m_mf1['roc_auc']:.4f} | PR={m_mf1['pr_auc']:.4f} | "
                    f"BalTau={tau_bal:.3f} (F1_C0={m_bal['f1_class0']:.4f}) | {dt:.1f}s"
                )

            gc.collect()

    # Add delta columns vs B0_PhaseA_A4_Anchor
    ab_df = pd.DataFrame(ablation_rows)
    for m_key in ["macro_f1", "f1_class0", "roc_auc", "pr_auc"]:
        ab_df[f"{m_key}_b0"] = [
            b0_ref[(r["protocol"], r["model_name"])][m_key] for _, r in ab_df.iterrows()
        ]
        ab_df[f"delta_{m_key}_vs_b0"] = np.where(
            ab_df["split_type"] != "cv_std",
            ab_df[m_key] - ab_df[f"{m_key}_b0"],
            np.nan,
        )

    ab_path = args.out_dir / "phase_b_ablation_results.csv"
    ab_df.to_csv(ab_path, index=False)
    dec_df = pd.DataFrame(decile_rows)
    dec_path = args.out_dir / "phase_b_decile_precision.csv"
    dec_df.to_csv(dec_path, index=False)
    ps_df = pd.DataFrame(prior_shift_rows)
    ps_path = args.out_dir / "phase_b_prior_shift_diagnostic.csv"
    ps_df.to_csv(ps_path, index=False)

    logger.info(f"Saved {ab_path}, {dec_path}, {ps_path}")

    # Step 4D: PCA-32 vs PCA-16 quick sensitivity check on B3b
    logger.info("Running PCA-16 vs PCA-32 sensitivity check on B3b ...")
    b3b_pca32_cols = B0_COLS + B3_SEM_STATIC_COLS + ["oof_text_logreg_prob"] + PCA_32_COLS
    sens_lines = ["PCA-16 vs PCA-32 Sensitivity Check on B3b_A4_plus_Text_Portable", ""]
    for model_name in models_list:
        aucs32, mf1s32 = [], []
        for f_idx, (split_key, tr_i, va_i) in enumerate(cv_splits):
            X_tr, X_va = build_split_feature_frames(
                df_eval, tr_i, va_i, split_key, meta_cache, b3b_pca32_cols
            )
            _, p_va, tau_m, _, _ = fit_and_predict_calibrated(
                model_name, X_tr, X_va, eval_y[tr_i], b3b_pca32_cols, seed=42 + f_idx, n_jobs=6
            )
            m = compute_full_metrics(eval_y[va_i], p_va, tau_m)
            aucs32.append(m["roc_auc"])
            mf1s32.append(m["macro_f1"])
        b16_row = ab_df[
            (ab_df["stage"] == "B3b_A4_plus_Text_Portable")
            & (ab_df["protocol"] == "10-Fold CV")
            & (ab_df["split_type"] == "cv_mean")
            & (ab_df["model_name"] == model_name)
        ].iloc[0]
        sens_lines.append(
            f"10-Fold CV | {model_name:<12} | PCA-16: AUC={b16_row['roc_auc']:.4f}, MacF1={b16_row['macro_f1']:.4f} | "
            f"PCA-32: AUC={np.mean(aucs32):.4f}, MacF1={np.mean(mf1s32):.4f} "
            f"(dAUC={np.mean(aucs32) - b16_row['roc_auc']:+.4f}, dF1={np.mean(mf1s32) - b16_row['macro_f1']:+.4f})"
        )
    sens_path = args.out_dir / "pca32_sensitivity.txt"
    with open(sens_path, "w") as f:
        f.write("\n".join(sens_lines) + "\n")
    logger.info("\n" + "\n".join(sens_lines))

    # -------------------------------------------------------------------------
    # Figures (4 required Phase B PNGs)
    # -------------------------------------------------------------------------
    # 1) phase_b_ablation_comparison.png
    stage_order = [s[0] for s in stages]
    short_labels = {
        "B0_PhaseA_A4_Anchor": "B0\n(A4)",
        "B1_A4_plus_Velocity": "B1\n(+Vel)",
        "B2_A4_plus_Structure": "B2\n(+Str)",
        "B3a_TextOnly_Probe": "B3a\n(Text)",
        "B3b_A4_plus_Text_Portable": "B3b\n(+TxtP)",
        "B3c_A4_plus_Text_and_SemCentroid": "B3c\n(+TxtC)",
        "B4_Full_PhaseB": "B4\n(Full)",
        "B5_Full_PhaseB_Pruned": f"B5\n(Pruned {len(pruned_b5_cols)})",
        "B6_Portable_Only_Reference": "B6\n(Port)",
    }
    cv_sub = ab_df[(ab_df["protocol"] == "10-Fold CV") & (ab_df["split_type"] == "cv_mean")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    metrics_plot = [("roc_auc", "10-Fold CV ROC-AUC"), ("macro_f1", "10-Fold CV Macro F1"), ("f1_class0", "10-Fold CV F1 (Abandoned)")]
    x = np.arange(len(stage_order))
    w = 0.25
    for ax, (m_col, m_title) in zip(axes, metrics_plot):
        for i, m_name in enumerate(models_list):
            vals = []
            for st in stage_order:
                sub = cv_sub[(cv_sub["stage"] == st) & (cv_sub["model_name"] == m_name)]
                vals.append(float(sub.iloc[0][m_col]))
            ax.bar(x + (i - 1) * w, vals, width=w, label=m_name)
        ax.set_xticks(x)
        ax.set_xticklabels([short_labels[s] for s in stage_order], fontsize=8)
        ax.set_title(m_title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if m_col == "roc_auc":
            ax.set_ylim(0.55, 0.85)
        else:
            ax.set_ylim(0.45, 0.76)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Phase B Controlled Ablation Ladder (10-Fold Stratified CV, N=40,381)", fontsize=13)
    plt.tight_layout()
    fig.savefig(args.fig_dir / "phase_b_ablation_comparison.png", dpi=180)
    plt.close(fig)

    # 2) phase_b_decile_precision.png
    dec_cv = dec_df[(dec_df["protocol"] == "10-Fold CV") & (dec_df["model_name"] == "RandomForest")]
    dec_stages = ["B0_PhaseA_A4_Anchor", "B1_A4_plus_Velocity", "B2_A4_plus_Structure", "B3c_A4_plus_Text_and_SemCentroid", "B4_Full_PhaseB", "B6_Portable_Only_Reference"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    xd = np.arange(len(dec_stages))
    wd = 0.25
    for idx_b, pct in enumerate([5, 10, 20]):
        b_vals = [float(dec_cv[dec_cv["stage"] == st].iloc[0][f"bottom_{pct}pct_aband_prec"]) for st in dec_stages]
        t_vals = [float(dec_cv[dec_cv["stage"] == st].iloc[0][f"top_{pct}pct_maint_prec"]) for st in dec_stages]
        axes[0].bar(xd + (idx_b - 1) * wd, b_vals, width=wd, label=f"Bottom {pct}%")
        axes[1].bar(xd + (idx_b - 1) * wd, t_vals, width=wd, label=f"Top {pct}%")
    axes[0].set_title("Abandonment Precision P(Y3=0) in Lowest-Prob Tails (RF, CV)")
    axes[1].set_title("Maintenance Precision P(Y3=1) in Highest-Prob Tails (RF, CV)")
    for ax in axes:
        ax.set_xticks(xd)
        ax.set_xticklabels([short_labels[s] for s in dec_stages], fontsize=8)
        ax.set_ylim(0.5, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(args.fig_dir / "phase_b_decile_precision.png", dpi=180)
    plt.close(fig)

    # 3) phase_b_threshold_shift_diagnostic.png
    ps_b4 = ps_df[ps_df["stage"] == "B4_Full_PhaseB"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    protos_p = ["10-Fold CV", "2011->2012", "2012->2013"]
    xp = np.arange(len(protos_p))
    # Left panel: Actual positive rate vs Predicted mean prob (RandomForest & LightGBM)
    act_rates = [float(ps_b4[(ps_b4["protocol"] == p) & (ps_b4["model_name"] == "RandomForest")].iloc[0]["test_pos_rate"]) for p in protos_p]
    rf_pred = [float(ps_b4[(ps_b4["protocol"] == p) & (ps_b4["model_name"] == "RandomForest")].iloc[0]["mean_pred_prob"]) for p in protos_p]
    lgb_pred = [float(ps_b4[(ps_b4["protocol"] == p) & (ps_b4["model_name"] == "LightGBM")].iloc[0]["mean_pred_prob"]) for p in protos_p]
    xgb_pred = [float(ps_b4[(ps_b4["protocol"] == p) & (ps_b4["model_name"] == "XGBoost")].iloc[0]["mean_pred_prob"]) for p in protos_p]
    axes[0].bar(xp - 0.27, act_rates, width=0.18, label="Actual Y3=1 Rate", color="#333333")
    axes[0].bar(xp - 0.09, rf_pred, width=0.18, label="RF Mean Pred P(Y3=1)")
    axes[0].bar(xp + 0.09, lgb_pred, width=0.18, label="LGBM Mean Pred P(Y3=1)")
    axes[0].bar(xp + 0.27, xgb_pred, width=0.18, label="XGB Mean Pred P(Y3=1)")
    axes[0].set_title("Prior Shift Check (B4 Full): Actual vs Predicted Mean P(Y3=1)")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(protos_p)
    axes[0].set_ylim(0.5, 0.78)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    # Right panel: Dual-threshold comparison for F1_C0 and Macro F1 on RF & XGB
    rf_mf1_c0 = [float(ps_b4[(ps_b4["protocol"] == p) & (ps_b4["model_name"] == "RandomForest")].iloc[0]["f1_class0_at_tau_mf1"]) for p in protos_p]
    rf_bal_c0 = [float(ps_b4[(ps_b4["protocol"] == p) & (ps_b4["model_name"] == "RandomForest")].iloc[0]["f1_class0_at_tau_bal"]) for p in protos_p]
    xgb_mf1_c0 = [float(ps_b4[(ps_b4["protocol"] == p) & (ps_b4["model_name"] == "XGBoost")].iloc[0]["f1_class0_at_tau_mf1"]) for p in protos_p]
    xgb_bal_c0 = [float(ps_b4[(ps_b4["protocol"] == p) & (ps_b4["model_name"] == "XGBoost")].iloc[0]["f1_class0_at_tau_bal"]) for p in protos_p]
    axes[1].bar(xp - 0.27, rf_mf1_c0, width=0.18, label="RF F1_C0 (tau_mf1)")
    axes[1].bar(xp - 0.09, rf_bal_c0, width=0.18, label="RF F1_C0 (tau_bal)")
    axes[1].bar(xp + 0.09, xgb_mf1_c0, width=0.18, label="XGB F1_C0 (tau_mf1)")
    axes[1].bar(xp + 0.27, xgb_bal_c0, width=0.18, label="XGB F1_C0 (tau_bal)")
    axes[1].set_title("Dual-Threshold Diagnostic (B4 Full): F1 (Abandoned C0)")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(protos_p)
    axes[1].set_ylim(0.45, 0.70)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(args.fig_dir / "phase_b_threshold_shift_diagnostic.png", dpi=180)
    plt.close(fig)

    logger.info(f"Phase B Step 4 completed in {(time.time() - t_all) / 60.0:.2f} min.")


if __name__ == "__main__":
    main()
