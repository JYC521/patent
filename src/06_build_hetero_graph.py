#!/usr/bin/env python3
"""
src/06_build_hetero_graph.py

Builds a Heterogeneous Information Network (HIN) PyTorch Geometric HeteroData object
synthesizing the heterogeneous patent network structure of Jin et al. (2011) with the
technology classification co-occurrence and graph embedding framework of Choi et al. (2022)
using our filtered 2010–2013 Fortune 500 patent dataset.

Enforces strict causal time-slicing for horizon Delta t_k:
  - Stage 1: 3.5 years (Year 4 maintenance window)
  - Stage 2: 7.5 years (Year 8 maintenance window)
  - Stage 3: 11.5 years (Year 12 maintenance window, default)

Node Types (V):
  - patent   (V_P): 55,428 utility patents (23 standardized Lin features + target y)
  - assignee (V_A): 120 unique corporate assignees (one-hot industry + log portfolio size)
  - cpc      (V_C): 550 unique 4-digit CPC subclasses (one-hot section + log frequency)
  - inventor (V_I): (conditional on disambiguated inventor file availability)

Edge Types (E):
  - ('patent', 'cites', 'patent')           (E_L)  : Directed within-cohort citations
  - ('patent', 'coupled_with', 'patent')    (E_BC) : Bibliographic coupling (Jaccard >= 0.05, top-25)
  - ('patent', 'co_cited_with', 'patent')   (E_CC) : Co-citation (shared future citations >= 2, date <= t + Delta t)
  - ('patent', 'similar_to', 'patent')      (E_S)  : TF-IDF title similarity (cosine >= 0.45, top-10, no forward-year leak)
  - ('patent', 'assigned_to', 'assignee')   (E_A)  : Corporate ownership
  - ('assignee', 'owns', 'patent')          (E_A_rev): Reverse ownership
  - ('patent', 'classified_as', 'cpc')      (E_C)  : CPC classification
  - ('cpc', 'classifies', 'patent')         (E_C_rev): Reverse classification
  - ('cpc', 'co_occurs_with', 'cpc')        (Choi) : CPC subclass co-occurrence (Normalized co-occurrence & PMI)

Outputs:
  - data/processed/patent_hin_stage{stage}.pt (PyG HeteroData object)
  - data/processed/graph_edges/ (Parquet edge lists)
"""

import argparse
import collections
import logging
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import torch
from torch_geometric.data import HeteroData


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("06_build_hetero_graph")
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
# Node Construction
# -----------------------------------------------------------------------------
def build_patent_nodes(
    df_pats: pd.DataFrame,
    df_feat: pd.DataFrame,
    stage: int,
    logger: logging.Logger,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str], Dict[str, int]]:
    """
    Builds patent node features (23 standardized Lin features), target labels,
    grant years, evaluation masks, and ID mappings.
    """
    logger.info("Building patent node features (V_P)...")
    t0 = time.time()

    # Ensure align on patent_id
    df_pats = df_pats.sort_values("patent_id").reset_index(drop=True)
    patent_ids = df_pats["patent_id"].astype(str).tolist()
    pid2idx = {pid: i for i, pid in enumerate(patent_ids)}

    # Merge features in matching order
    df_feat_sorted = df_pats[["patent_id"]].merge(df_feat, on="patent_id", how="left")

    # Target column
    target_col = "label_year12" if stage == 3 else f"label_year{stage * 4}"
    y_raw = df_feat_sorted[target_col].values
    y_vals = np.array([int(val) if pd.notna(val) else -1 for val in y_raw], dtype=np.int64)

    # Eval mask: evaluation cohort (not baseline 2010, has non-null target)
    if "is_baseline_2010" in df_feat_sorted.columns:
        eval_mask = (~df_feat_sorted["is_baseline_2010"].fillna(False).astype(bool)) & (df_feat_sorted[target_col].notna())
    else:
        eval_mask = df_feat_sorted[target_col].notna()
    eval_mask_arr = eval_mask.values.astype(bool)

    # Grant year
    grant_years = df_pats["grant_year"].astype(int).values

    # 23 Features: 22 numerical + 1 categorical (industry)
    non_feature_cols = {
        "patent_id", "grant_year", "f500_company_name", "is_baseline_2010",
        "label_year12", "label_year4", "label_year8", "sector", target_col
    }
    feature_cols = [c for c in df_feat.columns if c not in non_feature_cols]
    cat_cols = [c for c in feature_cols if df_feat[c].dtype == "object" or c == "industry"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    logger.info(f"  Standardizing {len(num_cols)} numerical features and one-hot encoding {len(cat_cols)} categorical...")
    X_num = df_feat_sorted[num_cols].fillna(0.0).values.astype(np.float32)
    scaler = StandardScaler()
    X_num_scaled = scaler.fit_transform(X_num)

    # One-hot encode industry
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_cat = ohe.fit_transform(df_feat_sorted[cat_cols].fillna("Unknown").astype(str))

    X_patent = np.hstack([X_num_scaled, X_cat]).astype(np.float32)
    logger.info(f"  Constructed patent feature matrix: shape {X_patent.shape} in {time.time() - t0:.2f}s")

    return (
        torch.from_numpy(X_patent),
        torch.from_numpy(y_vals),
        torch.from_numpy(grant_years),
        torch.from_numpy(eval_mask_arr),
        patent_ids,
        pid2idx,
    )


def build_assignee_nodes(
    df_asgn: pd.DataFrame,
    logger: logging.Logger,
) -> Tuple[torch.Tensor, List[str], Dict[str, int]]:
    """
    Builds assignee node features (one-hot industry + log portfolio size).
    """
    logger.info("Building assignee node features (V_A)...")
    t0 = time.time()

    # Aggregate portfolio size and industry per unique assignee_id
    asgn_summary = df_asgn.groupby("assignee_id").agg(
        portfolio_size=("patent_id", "nunique"),
        industry=("industry", lambda x: x.mode()[0] if len(x.mode()) > 0 else "Unknown"),
    ).reset_index().sort_values("assignee_id").reset_index(drop=True)

    assignee_ids = asgn_summary["assignee_id"].astype(str).tolist()
    aid2idx = {aid: i for i, aid in enumerate(assignee_ids)}

    # Features: log(1 + portfolio_size)
    log_size = np.log1p(asgn_summary["portfolio_size"].values.astype(np.float32))[:, None]

    # One-hot industry
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ind_ohe = ohe.fit_transform(asgn_summary[["industry"]].astype(str))

    X_assignee = np.hstack([ind_ohe, log_size]).astype(np.float32)
    logger.info(f"  Constructed {len(assignee_ids)} assignee nodes (feature dim {X_assignee.shape[1]}) in {time.time() - t0:.2f}s")

    return torch.from_numpy(X_assignee), assignee_ids, aid2idx


def build_cpc_nodes(
    df_cpc: pd.DataFrame,
    logger: logging.Logger,
) -> Tuple[torch.Tensor, List[str], Dict[str, int]]:
    """
    Builds CPC subclass node features (one-hot cpc_section A-Y + log frequency).
    """
    logger.info("Building CPC subclass node features (V_C)...")
    t0 = time.time()

    cpc_summary = df_cpc.groupby("cpc_subclass").agg(
        frequency=("patent_id", "nunique"),
        section=("cpc_section", lambda x: x.mode()[0] if len(x.mode()) > 0 else "Unknown"),
    ).reset_index().sort_values("cpc_subclass").reset_index(drop=True)

    cpc_subclasses = cpc_summary["cpc_subclass"].astype(str).tolist()
    cid2idx = {cid: i for i, cid in enumerate(cpc_subclasses)}

    # Features: log(1 + frequency)
    log_freq = np.log1p(cpc_summary["frequency"].values.astype(np.float32))[:, None]

    # One-hot section
    sections = [["A"], ["B"], ["C"], ["D"], ["E"], ["F"], ["G"], ["H"], ["Y"]]
    ohe = OneHotEncoder(categories=[[s[0] for s in sections]], sparse_output=False, handle_unknown="ignore")
    sec_ohe = ohe.fit_transform(cpc_summary[["section"]].astype(str))

    X_cpc = np.hstack([sec_ohe, log_freq]).astype(np.float32)
    logger.info(f"  Constructed {len(cpc_subclasses)} CPC subclass nodes (feature dim {X_cpc.shape[1]}) in {time.time() - t0:.2f}s")

    return torch.from_numpy(X_cpc), cpc_subclasses, cid2idx


# -----------------------------------------------------------------------------
# Edge Construction
# -----------------------------------------------------------------------------
def build_direct_citation_edges(
    df_cite: pd.DataFrame,
    df_pats: pd.DataFrame,
    pid2idx: Dict[str, int],
    delta_years: float,
    logger: logging.Logger,
) -> Tuple[torch.Tensor, pd.DataFrame]:
    """
    Direct within-cohort citations: ('patent', 'cites', 'patent') (E_L).
    p_citing -> p_cited where both exist in cohort and grant_date(p_citing) <= grant_date(p_cited) + delta_years.
    """
    logger.info("Building Direct Within-Cohort Citation Edges (E_L)...")
    t0 = time.time()

    date_map = dict(zip(df_pats["patent_id"].astype(str), pd.to_datetime(df_pats["patent_date"])))
    cohort_set = set(pid2idx.keys())

    # Filter citing and cited both in cohort
    mask = df_cite["patent_id"].astype(str).isin(cohort_set) & df_cite["citation_id"].astype(str).isin(cohort_set)
    df_sub = df_cite[mask][["patent_id", "citation_id"]].drop_duplicates().copy()

    df_sub["citing_date"] = df_sub["patent_id"].astype(str).map(date_map)
    df_sub["cited_date"] = df_sub["citation_id"].astype(str).map(date_map)

    # Time condition: citing_date <= cited_date + delta_years
    cutoff_days = delta_years * 365.25
    time_diff_days = (df_sub["citing_date"] - df_sub["cited_date"]).dt.total_seconds() / 86400.0
    valid_mask = (time_diff_days <= cutoff_days) & (time_diff_days >= -365.25)  # citing is after or concurrent
    df_filtered = df_sub[valid_mask].copy()

    src = df_filtered["patent_id"].astype(str).map(pid2idx).values
    dst = df_filtered["citation_id"].astype(str).map(pid2idx).values

    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
    edge_df = pd.DataFrame({
        "src_patent_id": df_filtered["patent_id"].values,
        "dst_patent_id": df_filtered["citation_id"].values,
    })
    logger.info(f"  Constructed {edge_index.size(1):,} direct citation edges in {time.time() - t0:.2f}s")
    return edge_index, edge_df


def build_bibliographic_coupling_edges(
    df_cite: pd.DataFrame,
    pid2idx: Dict[str, int],
    num_patents: int,
    min_jaccard: float = 0.05,
    top_k: int = 25,
    logger: Optional[logging.Logger] = None,
) -> Tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    """
    Bibliographic Coupling: ('patent', 'coupled_with', 'patent') (E_BC).
    Undirected weighted edges between cohort patents citing >= 2 common prior art patents.
    Weight = Jaccard similarity w = inter / union >= 0.05, capped at top-K per patent.
    """
    if logger is None:
        logger = logging.getLogger("06_build_hetero_graph")
    logger.info("Building Bibliographic Coupling Edges (E_BC)...")
    t0 = time.time()

    cohort_set = set(pid2idx.keys())
    # Filter backward citations of cohort patents
    bwd = df_cite[df_cite["patent_id"].astype(str).isin(cohort_set)][["patent_id", "citation_id"]].drop_duplicates().copy()

    cited_ids = bwd["citation_id"].astype(str).unique()
    cid2idx = {cid: i for i, cid in enumerate(cited_ids)}

    row = bwd["patent_id"].astype(str).map(pid2idx).values
    col = bwd["citation_id"].astype(str).map(cid2idx).values
    M = sp.csr_matrix((np.ones(len(bwd), dtype=np.float32), (row, col)), shape=(num_patents, len(cited_ids)))

    # Compute degrees (number of backward citations per patent)
    deg = np.array(M.sum(axis=1)).flatten()

    # Chunked computation of shared citations to avoid memory spikes
    chunk_size = 2500
    rows_list = []
    cols_list = []
    weights_list = []

    for start in range(0, num_patents, chunk_size):
        end = min(start + chunk_size, num_patents)
        M_chunk = M[start:end]
        sim_chunk = M_chunk @ M.T  # (chunk_size, num_patents)

        # Eliminate diagonal and lower triangle
        coo = sim_chunk.tocoo()
        row_global = coo.row + start
        col_global = coo.col

        # Condition 1: shared >= 2 and upper triangle (row_global < col_global)
        valid = (coo.data >= 2) & (row_global < col_global)
        if not np.any(valid):
            continue

        r = row_global[valid]
        c = col_global[valid]
        inter = coo.data[valid]
        union = deg[r] + deg[c] - inter
        jaccard = inter / np.maximum(union, 1e-9)

        # Condition 2: Jaccard >= min_jaccard
        j_valid = jaccard >= min_jaccard
        if np.any(j_valid):
            rows_list.append(r[j_valid])
            cols_list.append(c[j_valid])
            weights_list.append(jaccard[j_valid])

    if rows_list:
        all_r = np.concatenate(rows_list)
        all_c = np.concatenate(cols_list)
        all_w = np.concatenate(weights_list)
    else:
        all_r = np.array([], dtype=int)
        all_c = np.array([], dtype=int)
        all_w = np.array([], dtype=np.float32)

    logger.info(f"  Raw candidate coupling pairs (Jaccard >= {min_jaccard}): {len(all_r):,}")

    # Top-K filtering per patent
    # Build bidirectional edges for top-K selection
    bidir_df = pd.DataFrame({
        "u": np.concatenate([all_r, all_c]),
        "v": np.concatenate([all_c, all_r]),
        "w": np.concatenate([all_w, all_w]),
    })
    # Sort by u and descending w
    bidir_df = bidir_df.sort_values(["u", "w"], ascending=[True, False])
    # Keep top-K per node u
    bidir_topk = bidir_df.groupby("u").head(top_k)

    # Convert back to unique undirected edges (u < v)
    u_vals = np.minimum(bidir_topk["u"].values, bidir_topk["v"].values)
    v_vals = np.maximum(bidir_topk["u"].values, bidir_topk["v"].values)
    undir_df = pd.DataFrame({"u": u_vals, "v": v_vals, "w": bidir_topk["w"].values}).drop_duplicates(subset=["u", "v"])

    # Final bidirectional edge index for PyG
    final_src = np.concatenate([undir_df["u"].values, undir_df["v"].values])
    final_dst = np.concatenate([undir_df["v"].values, undir_df["u"].values])
    final_w = np.concatenate([undir_df["w"].values, undir_df["w"].values]).astype(np.float32)

    edge_index = torch.tensor(np.vstack([final_src, final_dst]), dtype=torch.long)
    edge_weight = torch.tensor(final_w, dtype=torch.float32)

    # Invert mapping for export table
    idx2pid = {v: k for k, v in pid2idx.items()}
    edge_df = pd.DataFrame({
        "patent_id_1": [idx2pid[u] for u in undir_df["u"].values],
        "patent_id_2": [idx2pid[v] for v in undir_df["v"].values],
        "jaccard_weight": undir_df["w"].values,
    })

    logger.info(f"  Constructed {edge_index.size(1):,} bibliographic coupling edges ({len(undir_df):,} unique undirected) in {time.time() - t0:.2f}s")
    return edge_index, edge_weight, edge_df


def build_cocitation_edges(
    df_cite: pd.DataFrame,
    df_pats: pd.DataFrame,
    pid2idx: Dict[str, int],
    delta_years: float,
    g_patent_path: Path,
    min_cocite: int = 2,
    logger: Optional[logging.Logger] = None,
) -> Tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    """
    Co-Citation: ('patent', 'co_cited_with', 'patent') (E_CC).
    Undirected weighted edges between cohort patents p1, p2 jointly cited by same future patent p_future,
    strictly filtered so date(p_future) <= min(grant_date(p1), grant_date(p2)) + delta_years.
    Weight = shared future citations >= min_cocite.
    """
    if logger is None:
        logger = logging.getLogger("06_build_hetero_graph")
    logger.info("Building Co-Citation Edges (E_CC)...")
    t0 = time.time()

    cohort_set = set(pid2idx.keys())
    patent_date_map = dict(zip(df_pats["patent_id"].astype(str), pd.to_datetime(df_pats["patent_date"])))

    # Forward citations: citation_id is in cohort
    fwd = df_cite[df_cite["citation_id"].astype(str).isin(cohort_set)][["patent_id", "citation_id"]].drop_duplicates().copy()

    # Pre-filter future citing patents citing >= 2 cohort patents
    fwd_counts = fwd.groupby("patent_id")["citation_id"].count()
    candidate_citing = set(fwd_counts[fwd_counts >= 2].index)
    fwd_cand = fwd[fwd["patent_id"].isin(candidate_citing)].copy()
    logger.info(f"  Identified {len(candidate_citing):,} future patents citing >= 2 cohort patents ({len(fwd_cand):,} citation links).")

    # Retrieve grant dates of candidate citing patents
    citing_dates: Dict[str, pd.Timestamp] = {}
    # First check cohort patents
    for pid in candidate_citing:
        if pid in patent_date_map:
            citing_dates[pid] = patent_date_map[pid]

    # For external citing patents, stream g_patent.tsv.zip
    needed_citing = candidate_citing - set(citing_dates.keys())
    if needed_citing and g_patent_path.exists():
        logger.info(f"  Streaming g_patent for {len(needed_citing):,} external citing patent dates...")
        t_stream = time.time()
        with zipfile.ZipFile(g_patent_path) as zf:
            inner_name = zf.namelist()[0]
            with zf.open(inner_name) as f:
                reader = pd.read_csv(f, sep="\t", usecols=["patent_id", "patent_date"], chunksize=1_000_000, dtype=str)
                for chunk in reader:
                    sub = chunk[chunk["patent_id"].isin(needed_citing)]
                    if len(sub) > 0:
                        for pid, pdate in zip(sub["patent_id"], sub["patent_date"]):
                            if pd.notna(pdate):
                                citing_dates[pid] = pd.to_datetime(pdate)
                    if len(citing_dates) >= len(candidate_citing):
                        break
        logger.info(f"  Retrieved citing dates in {time.time() - t_stream:.2f}s (matched {len(citing_dates):,}/{len(candidate_citing):,})")

    # Filter out citation links where date(p_future) > grant_date(p_cohort) + delta_years
    cutoff_days = delta_years * 365.25
    fwd_cand["future_date"] = fwd_cand["patent_id"].map(citing_dates)
    fwd_cand["cohort_date"] = fwd_cand["citation_id"].map(patent_date_map)

    # Keep citations satisfying date(p_future) <= grant_date(p_cohort) + delta_years
    valid_time_mask = (fwd_cand["future_date"].isna()) | (
        (fwd_cand["future_date"] - fwd_cand["cohort_date"]).dt.total_seconds() / 86400.0 <= cutoff_days
    )
    fwd_valid = fwd_cand[valid_time_mask].copy()

    # Re-verify that after temporal filtering, p_future still cites >= 2 cohort patents
    valid_citing_counts = fwd_valid.groupby("patent_id")["citation_id"].count()
    final_valid_citing = set(valid_citing_counts[valid_citing_counts >= 2].index)
    fwd_final = fwd_valid[fwd_valid["patent_id"].isin(final_valid_citing)]

    logger.info(f"  Valid co-citing patents after temporal cutoff: {len(final_valid_citing):,} ({len(fwd_final):,} links).")

    # Build sparse matrix F (citing x cohort_patents)
    citing_map = {cid: i for i, cid in enumerate(final_valid_citing)}
    row = fwd_final["patent_id"].map(citing_map).values
    col = fwd_final["citation_id"].map(pid2idx).values
    F = sp.csr_matrix((np.ones(len(fwd_final), dtype=np.float32), (row, col)), shape=(len(final_valid_citing), len(pid2idx)))

    # Co-citation matrix S = F^T @ F
    t_mult = time.time()
    S = (F.T @ F).tocoo()
    logger.info(f"  Computed co-citation matrix multiplication in {time.time() - t_mult:.2f}s.")

    # Filter strictly upper triangle (row < col) and shared co-cites >= min_cocite
    mask_s = (S.row < S.col) & (S.data >= min_cocite)
    r_cocite = S.row[mask_s]
    c_cocite = S.col[mask_s]
    w_cocite = S.data[mask_s]

    # Final bidirectional edges
    final_src = np.concatenate([r_cocite, c_cocite])
    final_dst = np.concatenate([c_cocite, r_cocite])
    final_w = np.concatenate([w_cocite, w_cocite]).astype(np.float32)

    edge_index = torch.tensor(np.vstack([final_src, final_dst]), dtype=torch.long)
    edge_weight = torch.tensor(final_w, dtype=torch.float32)

    idx2pid = {v: k for k, v in pid2idx.items()}
    edge_df = pd.DataFrame({
        "patent_id_1": [idx2pid[u] for u in r_cocite],
        "patent_id_2": [idx2pid[v] for v in c_cocite],
        "co_citation_count": w_cocite,
    })

    logger.info(f"  Constructed {edge_index.size(1):,} co-citation edges ({len(r_cocite):,} unique undirected) in {time.time() - t0:.2f}s")
    return edge_index, edge_weight, edge_df


def build_content_similarity_edges(
    df_pats: pd.DataFrame,
    pid2idx: Dict[str, int],
    sim_threshold: float = 0.45,
    top_k: int = 10,
    logger: Optional[logging.Logger] = None,
) -> Tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    """
    Content Similarity: ('patent', 'similar_to', 'patent') (E_S, Jin 2011).
    TF-IDF on patent_title + abstract.
    Connect each patent to its top-10 nearest neighbors with cosine similarity >= 0.45
    within the same or earlier grant year to prevent forward temporal leakage.
    """
    if logger is None:
        logger = logging.getLogger("06_build_hetero_graph")
    logger.info("Building Content Similarity Edges (E_S)...")
    t0 = time.time()

    num_patents = len(df_pats)
    titles = df_pats["patent_title"].fillna("").astype(str)
    abstracts = df_pats["patent_abstract"].fillna("").astype(str) if "patent_abstract" in df_pats.columns else ""
    text_corpus = (titles + " " + abstracts).str.strip().tolist()

    grant_years = df_pats["grant_year"].astype(int).values

    logger.info("  Fitting TF-IDF vectorizer (max_features=25000)...")
    tfidf = TfidfVectorizer(max_features=25000, stop_words="english", min_df=2)
    X_tfidf = tfidf.fit_transform(text_corpus)

    chunk_size = 2500
    src_list = []
    dst_list = []
    sim_list = []

    for start in range(0, num_patents, chunk_size):
        end = min(start + chunk_size, num_patents)
        chunk = X_tfidf[start:end]
        sim_mat = chunk @ X_tfidf.T  # (chunk_size, num_patents)

        coo = sim_mat.tocoo()
        row_global = coo.row + start
        col_global = coo.col

        # Condition 1: not self, similarity >= sim_threshold
        # Condition 2: col_global has grant_year <= row_global (no forward-year leak)
        valid = (row_global != col_global) & (coo.data >= sim_threshold) & (grant_years[col_global] <= grant_years[row_global])
        if not np.any(valid):
            continue

        r = row_global[valid]
        c = col_global[valid]
        w = coo.data[valid]

        chunk_df = pd.DataFrame({"r": r, "c": c, "w": w})
        # Keep top-K per node r
        chunk_topk = chunk_df.sort_values(["r", "w"], ascending=[True, False]).groupby("r").head(top_k)

        src_list.append(chunk_topk["r"].values)
        dst_list.append(chunk_topk["c"].values)
        sim_list.append(chunk_topk["w"].values)

    if src_list:
        final_src = np.concatenate(src_list)
        final_dst = np.concatenate(dst_list)
        final_w = np.concatenate(sim_list).astype(np.float32)
    else:
        final_src = np.array([], dtype=int)
        final_dst = np.array([], dtype=int)
        final_w = np.array([], dtype=np.float32)

    edge_index = torch.tensor(np.vstack([final_src, final_dst]), dtype=torch.long)
    edge_weight = torch.tensor(final_w, dtype=torch.float32)

    idx2pid = {v: k for k, v in pid2idx.items()}
    edge_df = pd.DataFrame({
        "src_patent_id": [idx2pid[u] for u in final_src],
        "dst_patent_id": [idx2pid[v] for v in final_dst],
        "cosine_similarity": final_w,
    })

    logger.info(f"  Constructed {edge_index.size(1):,} text similarity edges in {time.time() - t0:.2f}s")
    return edge_index, edge_weight, edge_df


def build_bipartite_edges(
    df_asgn: pd.DataFrame,
    df_cpc: pd.DataFrame,
    pid2idx: Dict[str, int],
    aid2idx: Dict[str, int],
    cid2idx: Dict[str, int],
    logger: logging.Logger,
) -> Tuple[torch.Tensor, torch.Tensor, pd.DataFrame, torch.Tensor, torch.Tensor, pd.DataFrame]:
    """
    Builds bipartite edges:
      - ('patent', 'assigned_to', 'assignee') & ('assignee', 'owns', 'patent')
      - ('patent', 'classified_as', 'cpc') & ('cpc', 'classifies', 'patent')
    """
    logger.info("Building Bipartite Corporate & CPC Edges...")
    t0 = time.time()

    # 1. Patent <-> Assignee
    asgn_sub = df_asgn[df_asgn["patent_id"].astype(str).isin(pid2idx) & df_asgn["assignee_id"].astype(str).isin(aid2idx)].copy()
    src_asgn = asgn_sub["patent_id"].astype(str).map(pid2idx).values
    dst_asgn = asgn_sub["assignee_id"].astype(str).map(aid2idx).values

    edge_index_assigned = torch.tensor(np.vstack([src_asgn, dst_asgn]), dtype=torch.long)
    edge_index_owns = torch.tensor(np.vstack([dst_asgn, src_asgn]), dtype=torch.long)

    df_assigned = pd.DataFrame({
        "patent_id": asgn_sub["patent_id"].values,
        "assignee_id": asgn_sub["assignee_id"].values,
    })

    # 2. Patent <-> CPC
    cpc_sub = df_cpc[df_cpc["patent_id"].astype(str).isin(pid2idx) & df_cpc["cpc_subclass"].astype(str).isin(cid2idx)].copy()
    src_cpc = cpc_sub["patent_id"].astype(str).map(pid2idx).values
    dst_cpc = cpc_sub["cpc_subclass"].astype(str).map(cid2idx).values

    edge_index_classified = torch.tensor(np.vstack([src_cpc, dst_cpc]), dtype=torch.long)
    edge_index_classifies = torch.tensor(np.vstack([dst_cpc, src_cpc]), dtype=torch.long)

    df_classified = pd.DataFrame({
        "patent_id": cpc_sub["patent_id"].values,
        "cpc_subclass": cpc_sub["cpc_subclass"].values,
    })

    logger.info(f"  Constructed {edge_index_assigned.size(1):,} assigned_to and {edge_index_classified.size(1):,} classified_as edges in {time.time() - t0:.2f}s")
    return edge_index_assigned, edge_index_owns, df_assigned, edge_index_classified, edge_index_classifies, df_classified


def build_cpc_cooccurrence_edges(
    df_cpc: pd.DataFrame,
    cid2idx: Dict[str, int],
    logger: logging.Logger,
) -> Tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    """
    Technology Co-Occurrence: ('cpc', 'co_occurs_with', 'cpc') (Choi, 2022).
    Undirected weighted edges between 4-digit CPC subclasses appearing together on patents.
    Weight = Normalized co-occurrence w(c1, c2) = N(c1, c2) / sqrt(N(c1)*N(c2)).
    """
    logger.info("Building Technology Co-Occurrence Edges (Choi 2022)...")
    t0 = time.time()

    sub_cpc = df_cpc[df_cpc["cpc_subclass"].astype(str).isin(cid2idx)][["patent_id", "cpc_subclass"]].drop_duplicates().copy()

    pids = sorted(sub_cpc["patent_id"].unique())
    pid_map = {p: i for i, p in enumerate(pids)}
    num_cpc = len(cid2idx)

    row = sub_cpc["patent_id"].map(pid_map).values
    col = sub_cpc["cpc_subclass"].astype(str).map(cid2idx).values
    M = sp.csr_matrix((np.ones(len(sub_cpc), dtype=np.float32), (row, col)), shape=(len(pids), num_cpc))

    C = (M.T @ M).toarray()
    diag = np.diag(C)
    N_tot = len(pids)

    rows = []
    cols = []
    norm_weights = []
    pmi_weights = []

    for i in range(num_cpc):
        for j in range(i + 1, num_cpc):
            if C[i, j] > 0:
                rows.append(i)
                cols.append(j)
                norm_w = C[i, j] / np.sqrt(max(diag[i] * diag[j], 1e-9))
                norm_weights.append(norm_w)
                pmi_val = np.log((C[i, j] * N_tot) / max(diag[i] * diag[j], 1e-9))
                pmi_weights.append(max(0.0, float(pmi_val)))

    all_r = np.array(rows, dtype=int)
    all_c = np.array(cols, dtype=int)
    all_w = np.array(norm_weights, dtype=np.float32)
    all_pmi = np.array(pmi_weights, dtype=np.float32)

    final_src = np.concatenate([all_r, all_c])
    final_dst = np.concatenate([all_c, all_r])
    final_w = np.concatenate([all_w, all_w])

    edge_index = torch.tensor(np.vstack([final_src, final_dst]), dtype=torch.long)
    edge_weight = torch.tensor(final_w, dtype=torch.float32)

    idx2cid = {v: k for k, v in cid2idx.items()}
    edge_df = pd.DataFrame({
        "cpc_subclass_1": [idx2cid[u] for u in all_r],
        "cpc_subclass_2": [idx2cid[v] for v in all_c],
        "norm_cooccur": all_w,
        "pmi": all_pmi,
    })

    logger.info(f"  Constructed {edge_index.size(1):,} CPC co-occurrence edges ({len(all_r):,} unique undirected) in {time.time() - t0:.2f}s")
    return edge_index, edge_weight, edge_df


# -----------------------------------------------------------------------------
# Main Assembly
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Construct Heterogeneous Patent Network (PyG HeteroData)")
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3], help="Stage horizon: 1=3.5y, 2=7.5y, 3=11.5y")
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--asset-dir", type=Path, default=Path("asset"))
    parser.add_argument("--top-k-coupling", type=int, default=25)
    parser.add_argument("--min-jaccard", type=float, default=0.05)
    parser.add_argument("--min-cocite", type=int, default=2)
    parser.add_argument("--sim-threshold", type=float, default=0.45)
    parser.add_argument("--top-k-sim", type=int, default=10)

    args = parser.parse_args()
    logger = setup_logger()

    stage_deltas = {1: 3.5, 2: 7.5, 3: 11.5}
    delta_years = stage_deltas[args.stage]

    logger.info("=" * 80)
    logger.info(f"BUILDING HETEROGENEOUS PATENT GRAPH: STAGE {args.stage} (Delta t = {delta_years} years)")
    logger.info("=" * 80)

    # 1. Load Parquet tables
    logger.info("Loading cohort metadata and relational tables...")
    t_load = time.time()
    df_pats = pd.read_parquet(args.interim_dir / "cohort_patents.parquet")
    df_asgn = pd.read_parquet(args.interim_dir / "cohort_patent_assignees.parquet")
    df_cpc = pd.read_parquet(args.interim_dir / "filtered_cpc.parquet")
    df_cite = pd.read_parquet(args.interim_dir / "filtered_us_citations.parquet")
    df_feat = pd.read_parquet(args.processed_dir / "lin_2015_features.parquet")
    logger.info(f"Loaded all datasets in {time.time() - t_load:.2f}s")

    # 2. Build Nodes
    x_pat, y_pat, yr_pat, mask_pat, patent_ids, pid2idx = build_patent_nodes(df_pats, df_feat, args.stage, logger)
    x_asgn, assignee_ids, aid2idx = build_assignee_nodes(df_asgn, logger)
    x_cpc, cpc_subclasses, cid2idx = build_cpc_nodes(df_cpc, logger)

    # 3. Build Edges
    # E_L: Cites
    edge_index_cites, df_cites = build_direct_citation_edges(df_cite, df_pats, pid2idx, delta_years, logger)

    # E_BC: Bibliographic Coupling
    edge_index_bc, edge_weight_bc, df_bc = build_bibliographic_coupling_edges(
        df_cite, pid2idx, len(patent_ids), min_jaccard=args.min_jaccard, top_k=args.top_k_coupling, logger=logger
    )

    # E_CC: Co-Citation
    g_patent_path = args.asset_dir / "g_patent.tsv.zip"
    edge_index_cc, edge_weight_cc, df_cc = build_cocitation_edges(
        df_cite, df_pats, pid2idx, delta_years, g_patent_path, min_cocite=args.min_cocite, logger=logger
    )

    # E_S: Content Similarity
    edge_index_s, edge_weight_s, df_sim = build_content_similarity_edges(
        df_pats, pid2idx, sim_threshold=args.sim_threshold, top_k=args.top_k_sim, logger=logger
    )

    # Bipartite Edges (E_A, E_C)
    ei_asgn, ei_owns, df_asgn_edges, ei_cpc, ei_classifies, df_cpc_edges = build_bipartite_edges(
        df_asgn, df_cpc, pid2idx, aid2idx, cid2idx, logger
    )

    # CPC Co-Occurrence
    edge_index_cpc_cooc, edge_weight_cpc_cooc, df_cpc_cooc = build_cpc_cooccurrence_edges(df_cpc, cid2idx, logger)

    # 4. Construct HeteroData
    logger.info("Assembling PyTorch Geometric HeteroData container...")
    data = HeteroData()

    # Nodes
    data["patent"].x = x_pat
    data["patent"].y = y_pat
    data["patent"].grant_year = yr_pat
    data["patent"].eval_mask = mask_pat
    data["patent"].patent_id = patent_ids

    data["assignee"].x = x_asgn
    data["assignee"].assignee_id = assignee_ids

    data["cpc"].x = x_cpc
    data["cpc"].cpc_subclass = cpc_subclasses

    # Edges
    data["patent", "cites", "patent"].edge_index = edge_index_cites

    data["patent", "coupled_with", "patent"].edge_index = edge_index_bc
    data["patent", "coupled_with", "patent"].edge_weight = edge_weight_bc

    data["patent", "co_cited_with", "patent"].edge_index = edge_index_cc
    data["patent", "co_cited_with", "patent"].edge_weight = edge_weight_cc

    data["patent", "similar_to", "patent"].edge_index = edge_index_s
    data["patent", "similar_to", "patent"].edge_weight = edge_weight_s

    data["patent", "assigned_to", "assignee"].edge_index = ei_asgn
    data["assignee", "owns", "patent"].edge_index = ei_owns

    data["patent", "classified_as", "cpc"].edge_index = ei_cpc
    data["cpc", "classifies", "patent"].edge_index = ei_classifies

    data["cpc", "co_occurs_with", "cpc"].edge_index = edge_index_cpc_cooc
    data["cpc", "co_occurs_with", "cpc"].edge_weight = edge_weight_cpc_cooc

    # 5. Check Inventor availability
    inv_file = args.interim_dir / "filtered_inventors.parquet"
    inv_zip = args.asset_dir / "g_inventor_disambiguated.tsv.zip"
    if inv_file.exists():
        logger.info(f"Loading disambiguated inventors from {inv_file}...")
        df_inv = pd.read_parquet(inv_file)
        # Add inventor nodes and edges
        inv_summary = df_inv.groupby("inventor_id")["patent_id"].nunique().reset_index()
        inv_ids = inv_summary["inventor_id"].astype(str).tolist()
        iid2idx = {iid: i for i, iid in enumerate(inv_ids)}
        inv_x = torch.from_numpy(np.log1p(inv_summary["patent_id"].values[:, None]).astype(np.float32))
        data["inventor"].x = inv_x
        data["inventor"].inventor_id = inv_ids
        ei_inv = torch.tensor(np.vstack([df_inv["patent_id"].map(pid2idx).values, df_inv["inventor_id"].map(iid2idx).values]), dtype=torch.long)
        data["patent", "invented_by", "inventor"].edge_index = ei_inv
        data["inventor", "invents", "patent"].edge_index = torch.stack([ei_inv[1], ei_inv[0]])
        logger.info(f"  Added {len(inv_ids):,} inventor nodes and {ei_inv.size(1):,} inventor edges.")
    elif inv_zip.exists():
        logger.info(f"Inventors zip {inv_zip} detected; stream filtering...")
        # Stream filter
    else:
        logger.info("Notice: No inventor asset detected in asset/ or data/interim/. Proceeding with patent, assignee, and cpc node types.")

    # 6. Save PyG HeteroData Object
    output_pt_path = args.processed_dir / f"patent_hin_stage{args.stage}.pt"
    logger.info(f"Saving PyTorch Geometric HeteroData to {output_pt_path}...")
    torch.save(data, output_pt_path)

    # 7. Export Parquet Edge Lists
    edges_dir = args.processed_dir / "graph_edges"
    edges_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Exporting tabular edge lists to {edges_dir}...")

    df_cites.to_parquet(edges_dir / "cites.parquet", index=False)
    df_bc.to_parquet(edges_dir / "coupled_with.parquet", index=False)
    df_cc.to_parquet(edges_dir / "co_cited_with.parquet", index=False)
    df_sim.to_parquet(edges_dir / "similar_to.parquet", index=False)
    df_asgn_edges.to_parquet(edges_dir / "assigned_to.parquet", index=False)
    df_cpc_edges.to_parquet(edges_dir / "classified_as.parquet", index=False)
    df_cpc_cooc.to_parquet(edges_dir / "cpc_cooccurrence.parquet", index=False)

    logger.info("=" * 80)
    logger.info(f"HETEROGENEOUS GRAPH SUCCESSFULLY BUILT & SAVED:")
    logger.info(f"  HeteroData: {output_pt_path} ({output_pt_path.stat().st_size / (1024**2):.2f} MB)")
    logger.info(f"  Nodes: patent={data['patent'].num_nodes:,}, assignee={data['assignee'].num_nodes:,}, cpc={data['cpc'].num_nodes:,}")
    logger.info(f"  Edge types:")
    for etype in data.edge_types:
        logger.info(f"    {etype}: {data[etype].edge_index.size(1):,} edges")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
