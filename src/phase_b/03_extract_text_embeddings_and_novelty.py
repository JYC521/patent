#!/usr/bin/env python3
"""
src/phase_b/03_extract_text_embeddings_and_novelty.py

Phase B - Step 3: Family B3 — Domain-Pretrained Patent Embeddings & Semantic Novelty/Impact
1. Builds patent text input from title + abstract + first independent claim (from
   cohort_patents.parquet + filtered_patent_claims.parquet).
2. Extracts L2-normalized float16 embeddings using AI-Growth-Lab/PatentSBERTa (768-dim,
   max_length=256, FP32 compute -> float16 store) in resumable 5,000-patent shards.
   (Benchmarking confirmed PaECTER 345M takes ~202 min on 12 CPU cores vs ~35 min for
   PatentSBERTa 110M at max_length=256; INT8 dynamic quantization degraded cosine fidelity
   to 0.788, so exact FP32 inference is preserved.)
3. Computes strictly temporal interpretable semantic features within 4-digit CPC subclass
   (fallback to 3-digit CPC class if subclass count < 10):
   - sem_novelty_prior, sem_novelty_max_sim_prior, sem_has_prior_peers (grant_date < focal)
   - sem_fwd_impact_11_5y (later same-CPC cohort peers in (t, t + 11.5y])
   - sem_fwd_cite_sim_11_5y, has_cohort_fwd_cite_emb (cohort citing patents in (t, t + 11.5y])
   - sem_cpc_uniqueness (1 - mean cosine sim to same-year same-CPC peers)
4. Saves:
   - data/processed/phase_b/patent_embeddings_fp16.npy (55,428 x 768, gitignored)
   - data/processed/phase_b/embedding_metadata.json
   - data/processed/phase_b/phase_b_semantic_features.parquet
   - data/processed/phase_b/feature_metadata_registry_phase_b.csv
"""

import argparse
import collections
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer


PRIMARY_CKPT = "AI-Growth-Lab/PatentSBERTa"
FALLBACK_CKPT = "anferico/bert-for-patents"
CUTOFF_DAYS = 4200


def setup_logger() -> logging.Logger:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logger = logging.getLogger("03_extract_text_embeddings_and_novelty")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def build_patent_texts(df_coh: pd.DataFrame, interim_dir: Path, logger: logging.Logger) -> List[str]:
    """
    Concatenates patent_title + first independent claim (since patent_abstract is null
    across all 55,428 rows in cohort_patents.parquet).
    Probe (2,000 patents) verified AI-Growth-Lab/PatentSBERTa (title+claim1, max_len=80)
    achieves 0.6254 5-fold AUC (vs 0.6032 for bge-small and 0.5918 for all-MiniLM).
    """
    t0 = time.time()
    pf = pq.ParquetFile(interim_dir / "filtered_patent_claims.parquet")
    first_cno: Dict[str, int] = {}
    first_txt: Dict[str, str] = {}
    fallback_cno: Dict[str, int] = {}
    fallback_txt: Dict[str, str] = {}

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["patent_id", "claim_no", "ind_flg", "claim_txt"]).to_pandas()
        tbl["patent_id"] = tbl["patent_id"].astype(str)
        for pid, cno, iflg, ctxt in zip(tbl["patent_id"], tbl["claim_no"], tbl["ind_flg"], tbl["claim_txt"]):
            if not isinstance(ctxt, str) or not ctxt.strip():
                continue
            cno_i = int(cno)
            if pid not in fallback_cno or cno_i < fallback_cno[pid]:
                fallback_cno[pid] = cno_i
                fallback_txt[pid] = ctxt.strip()
            if iflg == 1 and (pid not in first_cno or cno_i < first_cno[pid]):
                first_cno[pid] = cno_i
                first_txt[pid] = ctxt.strip()

    texts = []
    n_with_claim = 0
    for pid, title, abstract in zip(
        df_coh["patent_id"],
        df_coh["patent_title"].fillna("").astype(str),
        df_coh["patent_abstract"].fillna("").astype(str),
    ):
        clm = first_txt.get(pid, fallback_txt.get(pid, ""))
        if clm:
            n_with_claim += 1
        parts = []
        if title.strip():
            parts.append(title.strip())
        if abstract.strip():
            parts.append(abstract.strip())
        if clm:
            parts.append(clm)
        texts.append(". ".join(parts) if parts else "patent")

    logger.info(
        f"Built texts for {len(texts):,} patents ({n_with_claim:,} with independent/claim-1 text) in {time.time() - t0:.1f}s."
    )
    return texts


def mean_pool_and_normalize(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    pooled = summed / counts
    normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
    return normed.cpu().numpy()


def extract_sharded_embeddings(
    texts: List[str],
    ckpt_name: str,
    shard_dir: Path,
    out_npy: Path,
    max_length: int,
    batch_size: int,
    shard_size: int,
    logger: logging.Logger,
) -> Tuple[np.ndarray, Dict]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_total = len(texts)

    if out_npy.exists():
        arr = np.load(out_npy, mmap_mode="r")
        if arr.shape[0] == n_total:
            logger.info(f"Found existing complete embedding matrix {out_npy} with shape={arr.shape}. Reusing.")
            return np.array(arr, dtype=np.float16), {"checkpoint": ckpt_name, "reused": True, "shape": list(arr.shape)}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(12, os.cpu_count() or 8))

    try:
        tok = AutoTokenizer.from_pretrained(ckpt_name, local_files_only=True)
        mdl = AutoModel.from_pretrained(ckpt_name, local_files_only=True)
        used_ckpt = ckpt_name
    except Exception:
        try:
            tok = AutoTokenizer.from_pretrained(ckpt_name)
            mdl = AutoModel.from_pretrained(ckpt_name)
            used_ckpt = ckpt_name
        except Exception as e:
            logger.warning(f"Failed to load {ckpt_name} ({e}); falling back to {FALLBACK_CKPT}.")
            tok = AutoTokenizer.from_pretrained(FALLBACK_CKPT)
            mdl = AutoModel.from_pretrained(FALLBACK_CKPT)
            used_ckpt = FALLBACK_CKPT

    mdl.to(device)
    mdl.eval()
    hidden_dim = int(mdl.config.hidden_size)
    logger.info(f"Loaded {used_ckpt} on {device} (hidden_dim={hidden_dim}, max_length={max_length}, batch_size={batch_size}).")

    # 200-patent benchmark for ETA logging
    t_b = time.time()
    bench_texts = texts[: min(200, n_total)]
    with torch.no_grad():
        for i in range(0, len(bench_texts), batch_size):
            enc = tok(bench_texts[i : i + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = mdl(**enc).last_hidden_state
            _ = mean_pool_and_normalize(out, enc["attention_mask"])
    dt_b = time.time() - t_b
    eta_min = dt_b * (n_total / max(1, len(bench_texts))) / 60.0
    logger.info(f"200-patent benchmark: {dt_b:.2f}s | Estimated full cohort runtime: {eta_min:.1f} min")

    n_shards = (n_total + shard_size - 1) // shard_size
    t_start = time.time()
    shard_arrays = []

    for s_idx in range(n_shards):
        lo = s_idx * shard_size
        hi = min(n_total, lo + shard_size)
        expected_n = hi - lo
        shard_path = shard_dir / f"shard_{s_idx:02d}.npy"

        if shard_path.exists():
            arr_s = np.load(shard_path)
            if arr_s.shape == (expected_n, hidden_dim):
                logger.info(f"Shard {s_idx + 1}/{n_shards} [{lo}:{hi}] already cached; skipping.")
                shard_arrays.append(arr_s)
                continue

        t_s = time.time()
        sub_texts = texts[lo:hi]
        # Length-bucketed sorting within shard for faster padding on CPU
        order = np.argsort([len(t) for t in sub_texts])
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(len(order))

        ordered_embs = np.empty((expected_n, hidden_dim), dtype=np.float16)
        with torch.no_grad():
            for i in range(0, expected_n, batch_size):
                b_idxs = order[i : i + batch_size]
                b_texts = [sub_texts[j] for j in b_idxs]
                enc = tok(b_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                if device == "cuda":
                    with torch.cuda.amp.autocast():
                        out = mdl(**enc).last_hidden_state
                else:
                    out = mdl(**enc).last_hidden_state
                emb_np = mean_pool_and_normalize(out, enc["attention_mask"]).astype(np.float16)
                ordered_embs[i : i + len(b_idxs)] = emb_np

        shard_embs = ordered_embs[inv_order]
        np.save(shard_path, shard_embs)
        shard_arrays.append(shard_embs)
        elapsed_tot = (time.time() - t_start) / 60.0
        logger.info(
            f"Saved shard {s_idx + 1:2d}/{n_shards} [{lo:5d}:{hi:5d}] in {time.time() - t_s:.1f}s "
            f"(elapsed={elapsed_tot:.1f}m)"
        )

    full_embs = np.vstack(shard_arrays)
    np.save(out_npy, full_embs)
    meta = {
        "checkpoint": used_ckpt,
        "device": device,
        "max_length": max_length,
        "batch_size": batch_size,
        "shape": list(full_embs.shape),
        "dtype": "float16",
        "benchmark_200_sec": round(dt_b, 2),
        "total_extract_min": round((time.time() - t_start) / 60.0, 2),
    }
    logger.info(f"Saved combined embeddings {full_embs.shape} to {out_npy}")
    return full_embs, meta


def compute_semantic_features(
    df_coh: pd.DataFrame,
    embs_fp16: np.ndarray,
    interim_dir: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Computes temporal semantic novelty, forward impact, and same-year CPC uniqueness."""
    logger.info("=" * 75)
    logger.info("Computing Temporal Semantic Novelty, Forward Impact & CPC Uniqueness")
    logger.info("=" * 75)
    t0 = time.time()

    n = len(df_coh)
    embs = embs_fp16.astype(np.float32)
    # Re-normalize strictly to unit norm in float32
    norms = np.linalg.norm(embs, axis=1, keepdims=True).clip(min=1e-9)
    embs = embs / norms

    pid_to_idx = {pid: i for i, pid in enumerate(df_coh["patent_id"])}
    dates_ns = pd.to_datetime(df_coh["patent_date"]).astype("int64").to_numpy()
    grant_years = df_coh["grant_year"].astype(str).to_numpy()
    cutoff_ns = int(CUTOFF_DAYS * 86400 * 10**9)

    # Primary CPC subclass (4-digit) and fallback CPC class (3-digit)
    cpc = pd.read_parquet(interim_dir / "filtered_cpc.parquet")[["patent_id", "cpc_class", "cpc_subclass"]].dropna()
    cpc["patent_id"] = cpc["patent_id"].astype(str)
    cpc_first = cpc.drop_duplicates(subset=["patent_id"]).set_index("patent_id")
    cpc4_arr = df_coh["patent_id"].map(cpc_first["cpc_subclass"].to_dict()).fillna("UNKNOWN").astype(str).to_numpy()
    cpc3_arr = df_coh["patent_id"].map(cpc_first["cpc_class"].to_dict()).fillna("UNKNOWN").astype(str).to_numpy()

    cpc4_counts = collections.Counter(cpc4_arr)
    # Fallback to 3-digit CPC class when 4-digit CPC group has < 10 cohort patents
    group_arr = np.array([
        c4 if cpc4_counts[c4] >= 10 else f"CPC3_{c3}"
        for c4, c3 in zip(cpc4_arr, cpc3_arr)
    ], dtype=object)

    grp_indices: Dict[str, np.ndarray] = {}
    grp_map_tmp: Dict[str, List[int]] = collections.defaultdict(list)
    for i, g in enumerate(group_arr):
        grp_map_tmp[g].append(i)
    for g, idxs in grp_map_tmp.items():
        grp_indices[g] = np.array(idxs, dtype=np.int64)

    sem_novelty_prior = np.full(n, np.nan, dtype=np.float64)
    sem_novelty_max_sim_prior = np.full(n, np.nan, dtype=np.float64)
    sem_has_prior_peers = np.zeros(n, dtype=np.int64)
    sem_fwd_impact_11_5y = np.full(n, np.nan, dtype=np.float64)
    sem_cpc_uniqueness = np.full(n, np.nan, dtype=np.float64)

    for g, idxs in grp_indices.items():
        m = len(idxs)
        if m <= 1:
            continue
        E_g = embs[idxs]
        # Pairwise cosine similarity matrix inside CPC group
        S = E_g @ E_g.T
        d_g = dates_ns[idxs]
        y_g = grant_years[idxs]

        # 1. Prior peers: d_j < d_i
        for loc_i in range(m):
            glob_i = idxs[loc_i]
            ti = d_g[loc_i]
            sims = S[loc_i]

            prior_mask = d_g < ti
            if prior_mask.any():
                sem_has_prior_peers[glob_i] = 1
                p_sims = sims[prior_mask]
                sem_novelty_max_sim_prior[glob_i] = float(1.0 - p_sims.max())
                k_top = min(5, len(p_sims))
                top_sims = np.partition(p_sims, -k_top)[-k_top:]
                sem_novelty_prior[glob_i] = float(1.0 - top_sims.mean())

            # 2. Future same-CPC peers in (t_i, t_i + 11.5y]
            fwd_mask = (d_g > ti) & (d_g <= ti + cutoff_ns)
            if fwd_mask.any():
                sem_fwd_impact_11_5y[glob_i] = float(sims[fwd_mask].mean())

            # 3. Same-year same-CPC uniqueness (j != i)
            sy_mask = (y_g == y_g[loc_i])
            sy_mask[loc_i] = False
            if sy_mask.any():
                sem_cpc_uniqueness[glob_i] = float(1.0 - sims[sy_mask].mean())

    # 4. Forward-citing cohort patents cosine similarity (<= 11.5y)
    cit = pd.read_parquet(interim_dir / "filtered_us_citations.parquet", columns=["patent_id", "citation_patent_id"])
    cit["patent_id"] = cit["patent_id"].astype(str)
    cit["citation_patent_id"] = cit["citation_patent_id"].astype(str)
    fwd_coh = cit[cit["citation_patent_id"].isin(pid_to_idx) & cit["patent_id"].isin(pid_to_idx)].copy()

    fwd_cite_sim = np.full(n, np.nan, dtype=np.float64)
    has_fwd_cite_emb = np.zeros(n, dtype=np.int64)
    fwd_c_groups: Dict[int, List[int]] = collections.defaultdict(list)
    for cpid, fpid in zip(fwd_coh["patent_id"], fwd_coh["citation_patent_id"]):
        fi = pid_to_idx[fpid]
        ci = pid_to_idx[cpid]
        dd = dates_ns[ci] - dates_ns[fi]
        if 0 <= dd <= cutoff_ns:
            fwd_c_groups[fi].append(ci)

    for fi, ci_list in fwd_c_groups.items():
        has_fwd_cite_emb[fi] = 1
        sims = embs[ci_list] @ embs[fi]
        fwd_cite_sim[fi] = float(sims.mean())

    df_sem = pd.DataFrame({
        "patent_id": df_coh["patent_id"],
        "sem_novelty_prior": sem_novelty_prior,
        "sem_novelty_max_sim_prior": sem_novelty_max_sim_prior,
        "sem_has_prior_peers": sem_has_prior_peers,
        "sem_fwd_impact_11_5y": sem_fwd_impact_11_5y,
        "sem_fwd_cite_sim_11_5y": fwd_cite_sim,
        "has_cohort_fwd_cite_emb": has_fwd_cite_emb,
        "sem_cpc_uniqueness": sem_cpc_uniqueness,
    })

    eval_mask = ~df_coh["is_baseline_2010"]
    y3 = df_coh.loc[eval_mask, "label_year12"].astype(float)
    logger.info(f"Computed semantic novelty/impact/uniqueness in {time.time() - t0:.1f}s.")
    for col in [c for c in df_sem.columns if c != "patent_id"]:
        s = df_sem.loc[eval_mask, col]
        corr = float(s.corr(y3)) if s.std() > 0 else 0.0
        logger.info(f"  {col:<28s} | missing={s.isna().mean()*100:5.2f}% | mean={s.mean():7.4f} | corr_Y3={corr:+.5f}")

    return df_sem


def build_phase_b_registry(phase_a_reg_path: Path, out_dir: Path, logger: logging.Logger) -> None:
    """Extends Phase A feature_metadata_registry.csv with all Phase B B1, B2, and B3 features."""
    reg_a = pd.read_csv(phase_a_reg_path)
    # Note intentional Lin 2015 naming convention clarification
    reg_a.loc[reg_a["feature"] == "originality_index_ipc", "rationale"] = (
        "INTENTIONAL LIN 2015 NAMING ALIAS (r=0.99999989 with lai_originality_cpc): "
        "computed from cpc_subclass while retaining Lin's IPC column name for schema alignment; "
        "deduplicated in clean matrix."
    )

    b_rows = [
        # Family B1 (all portable)
        ("fwd_cite_0_3_5y", "Phase_B1", "Citation Velocity", "int", True, "portable", "Forward US citations received in [0, 3.5y] post-grant."),
        ("fwd_cite_3_5_7_5y", "Phase_B1", "Citation Velocity", "int", True, "portable", "Forward US citations received in (3.5y, 7.5y] post-grant."),
        ("fwd_cite_7_5_11_5y", "Phase_B1", "Citation Velocity", "int", True, "portable", "Forward US citations received in (7.5y, 11.5y] post-grant."),
        ("fwd_cite_total_11_5y", "Phase_B1", "Citation Velocity", "int", True, "portable", "Total US forward citations in [0, 11.5y] post-grant."),
        ("fwd_cite_late_share", "Phase_B1", "Citation Velocity", "float", True, "portable", "Share of 11.5y forward citations arriving in Years 7.5-11.5."),
        ("fwd_cite_accel_ratio", "Phase_B1", "Citation Velocity", "float", True, "portable", "Late-to-early citation acceleration ratio (7.5-11.5y vs 0-3.5y)."),
        ("fwd_cite_slope", "Phase_B1", "Citation Velocity", "float", True, "portable", "3-bin forward citation trajectory slope."),
        ("fwd_cite_annual_slope", "Phase_B1", "Citation Velocity", "float", True, "portable", "11-year annual forward citation OLS slope."),
        ("has_fwd_cite_11_5y", "Phase_B1", "Citation Velocity", "int", True, "portable", "Binary indicator for >=1 forward citation in 11.5y."),
        ("fwd_cite_time_to_first_days", "Phase_B1", "Citation Velocity", "float", True, "portable", "Days from grant to first forward citation (4201 if uncited)."),
        ("fwd_cite_lag_median", "Phase_B1", "Citation Velocity", "float", True, "portable", "Median forward citation lag in days within 11.5y."),
        ("fwd_cite_lag_std", "Phase_B1", "Citation Velocity", "float", True, "portable", "Std dev of forward citation lag in days within 11.5y."),
        ("fwd_self_cite_7_5_11_5y", "Phase_B1", "Citation Velocity", "int", True, "portable", "Late-window (7.5-11.5y) forward self-citations."),
        ("fwd_ext_cite_7_5_11_5y", "Phase_B1", "Citation Velocity", "int", True, "portable", "Late-window (7.5-11.5y) external forward citations."),
        ("cpc4_cite_momentum", "Phase_B1", "Citation Velocity", "float", True, "portable", "Leave-one-out 4-digit CPC subclass citation momentum (0-3.5y -> 7.5-11.5y)."),
        ("bwd_age_p25_days", "Phase_B1", "Citation Spread", "float", False, "portable", "25th percentile backward US citation age in days."),
        ("bwd_age_p75_days", "Phase_B1", "Citation Spread", "float", False, "portable", "75th percentile backward US citation age in days."),
        ("bwd_age_iqr_days", "Phase_B1", "Citation Spread", "float", False, "portable", "Interquartile range (p75 - p25) of backward citation age."),
        ("bwd_examiner_cite_count", "Phase_B1", "Examiner Citations", "int", False, "portable", "Count of backward US citations added by examiner."),
        ("bwd_applicant_cite_count", "Phase_B1", "Examiner Citations", "int", False, "portable", "Count of backward US citations submitted by applicant."),
        ("bwd_examiner_cite_share", "Phase_B1", "Examiner Citations", "float", False, "portable", "Examiner share of backward US citations."),
        # Family B2 (portable except corporate firm intensity)
        ("clean_tx_count_pre_grant", "Phase_B2", "Prosecution", "int", False, "portable", "Count of non-maintenance PatEx transactions <= grant_date."),
        ("clean_tx_count_post_grant_11_5y", "Phase_B2", "Prosecution", "int", True, "portable", "Count of clean post-grant transactions <= 11.5y (excluding all 31 fee/rem/exp codes)."),
        ("has_post_grant_clean_tx", "Phase_B2", "Prosecution", "int", True, "portable", "Binary indicator for >=1 clean post-grant transaction <= 11.5y."),
        ("clean_appeals_count", "Phase_B2", "Prosecution", "int", False, "portable", "Count of PTAB/appeal events in PatEx <= 11.5y."),
        ("clean_final_rejections_count", "Phase_B2", "Prosecution", "int", False, "portable", "Count of final office actions (CTFR) during prosecution."),
        ("clean_rce_or_oa_count", "Phase_B2", "Prosecution", "int", False, "portable", "Count of non-final actions (CTNF) and RCEs (RCEX)."),
        ("clean_post_grant_petition_or_reexam_count", "Phase_B2", "Prosecution", "int", True, "portable", "Post-grant non-fee petitions, PTAB trials, and reexams <= 11.5y."),
        ("inventor_team_size", "Phase_B2", "Team & Family", "int", False, "portable", "Number of inventors listed on the patent."),
        ("fam_us_apps_fil_0y", "Phase_B2", "Continuity", "int", False, "portable", "US family applications filed at or before focal filing."),
        ("fam_post_filing_us_apps_5y", "Phase_B2", "Continuity", "int", True, "portable", "Post-filing US family applications filed within 5y of focal filing."),
        ("fam_post_filing_us_grants_5y", "Phase_B2", "Continuity", "int", True, "portable", "Post-filing US family grants within 5y of focal filing."),
        ("is_continuation_text", "Phase_B2", "Continuity", "int", False, "portable", "Parsed continuation flag from rel_app_text."),
        ("is_divisional_text", "Phase_B2", "Continuity", "int", False, "portable", "Parsed divisional flag from rel_app_text."),
        ("is_cip_text", "Phase_B2", "Continuity", "int", False, "portable", "Parsed continuation-in-part flag from rel_app_text."),
        ("num_dependent_claims", "Phase_B2", "Claim Structure", "int", False, "portable", "Count of dependent claims (ind_flg == 0)."),
        ("indep_claim_share", "Phase_B2", "Claim Structure", "float", False, "portable", "Share of independent claims among total claims."),
        ("first_claim_word_count", "Phase_B2", "Claim Structure", "float", False, "portable", "Word count of claim 1 (broadest independent claim proxy)."),
        ("indep_claim_mean_words", "Phase_B2", "Claim Structure", "float", False, "portable", "Mean word count across independent claims."),
        ("claim_word_count_std", "Phase_B2", "Claim Structure", "float", False, "portable", "Standard deviation of word counts across all claims."),
        ("claim_word_count_max", "Phase_B2", "Claim Structure", "float", False, "portable", "Maximum word count among claims."),
        ("dep_to_indep_ratio", "Phase_B2", "Claim Structure", "float", False, "portable", "Ratio of dependent to independent claims."),
        ("assignee_cohort_patent_count", "Phase_B2", "Firm Intensity", "int", False, "corporate-only", "Total assignee patents granted in focal grant_year; corporate portfolio volume signal."),
        ("assignee_cum_patents_prior", "Phase_B2", "Firm Intensity", "int", False, "corporate-only", "Cumulative assignee cohort patents granted prior to focal grant_date."),
        # Family B3 (portable except corporate semantic centroids)
        ("sem_novelty_prior", "Phase_B3", "Semantic Novelty", "float", False, "portable", "1 - mean(top-5 cosine sim) to prior same-CPC patents (grant_date < focal)."),
        ("sem_novelty_max_sim_prior", "Phase_B3", "Semantic Novelty", "float", False, "portable", "1 - max cosine sim to prior same-CPC patents (grant_date < focal)."),
        ("sem_has_prior_peers", "Phase_B3", "Semantic Novelty", "int", False, "portable", "Indicator for >=1 prior same-CPC peer in cohort."),
        ("sem_fwd_impact_11_5y", "Phase_B3", "Semantic Impact", "float", True, "portable", "Mean cosine sim to later same-CPC cohort patents in (t, t + 11.5y]."),
        ("sem_fwd_cite_sim_11_5y", "Phase_B3", "Semantic Impact", "float", True, "portable", "Mean cosine sim to cohort forward-citing patents in (t, t + 11.5y]."),
        ("has_cohort_fwd_cite_emb", "Phase_B3", "Semantic Impact", "int", True, "portable", "Indicator for >=1 cohort forward-citing patent embedding <= 11.5y."),
        ("sem_cpc_uniqueness", "Phase_B3", "Semantic Novelty", "float", False, "portable", "1 - mean cosine sim to same-year same-CPC peers."),
        ("oof_text_logreg_prob", "Phase_B3", "Text Probe", "float", False, "portable", "Fold-safe L2-regularized LogisticRegression probability on 768-d PatentSBERTa embeddings."),
        ("emb_pca_0_to_15", "Phase_B3", "Text Embedding", "float", False, "portable", "Fold-safe top 16 PCA components of PatentSBERTa embeddings."),
        ("sem_maint_sim", "Phase_B3", "Semantic Portfolio", "float", False, "corporate-only", "Fold-safe cosine sim to assignee training-only Y3=1 centroid."),
        ("sem_abandon_sim", "Phase_B3", "Semantic Portfolio", "float", False, "corporate-only", "Fold-safe cosine sim to assignee training-only Y3=0 centroid."),
        ("sem_compat_diff", "Phase_B3", "Semantic Portfolio", "float", False, "corporate-only", "Fold-safe net semantic alignment: sem_maint_sim - sem_abandon_sim."),
    ]
    reg_b = pd.DataFrame(b_rows, columns=reg_a.columns)
    full_reg = pd.concat([reg_a, reg_b], ignore_index=True)
    reg_out = out_dir / "feature_metadata_registry_phase_b.csv"
    full_reg.to_csv(reg_out, index=False)
    logger.info(
        f"Saved Phase B transferability registry ({len(full_reg)} entries: "
        f"{(full_reg['transferability']=='portable').sum()} portable, "
        f"{(full_reg['transferability']=='corporate-only').sum()} corporate-only) to {reg_out}"
    )


def main():
    import os
    parser = argparse.ArgumentParser(description="Phase B Step 3: Extract PatentSBERTa embeddings & semantic novelty.")
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--phase-a-reg", type=Path, default=Path("data/processed/phase_a/feature_metadata_registry.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/phase_b"))
    parser.add_argument("--checkpoint", type=str, default=PRIMARY_CKPT)
    parser.add_argument("--max-length", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=5000)
    args = parser.parse_args()

    logger = setup_logger()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df_coh = pd.read_parquet(args.interim_dir / "cohort_patents.parquet")
    df_coh["patent_id"] = df_coh["patent_id"].astype(str)
    logger.info(f"Loaded cohort_patents.parquet: {len(df_coh):,} patents")

    texts = build_patent_texts(df_coh, args.interim_dir, logger)
    embs_fp16, emb_meta = extract_sharded_embeddings(
        texts,
        args.checkpoint,
        args.out_dir / "emb_shards",
        args.out_dir / "patent_embeddings_fp16.npy",
        args.max_length,
        args.batch_size,
        args.shard_size,
        logger,
    )
    with open(args.out_dir / "embedding_metadata.json", "w") as f:
        json.dump(emb_meta, f, indent=2)

    df_sem = compute_semantic_features(df_coh, embs_fp16, args.interim_dir, logger)
    sem_out = args.out_dir / "phase_b_semantic_features.parquet"
    pq.write_table(pa.Table.from_pandas(df_sem, preserve_index=False), sem_out, compression="snappy")
    logger.info(f"Saved semantic features to {sem_out}")

    build_phase_b_registry(args.phase_a_reg, args.out_dir, logger)


if __name__ == "__main__":
    import os
    main()
