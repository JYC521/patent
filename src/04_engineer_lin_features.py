#!/usr/bin/env python3
"""
src/04_engineer_lin_features.py

Reconstructed Feature Engineering Pipeline (v2)
Extracts all 23 features across the 7 dimensions defined by Pei-Yu Lin (2015)
for the filtered Fortune 500 patent cohort (55,428 patents; 40,381 evaluation patents),
incorporating raw BigQuery and USPTO PatentsView bulk data assets:

Dimension 1: Business Strategy (2 features)
  1. maint_compat_ipc: Cosine similarity between focal patent's IPC vector and
     maintained patents of the same assignee in year t-1.
  2. abandon_compat_ipc: Cosine similarity between focal patent's IPC vector and
     abandoned patents of the same assignee in year t-1.

Dimension 2: Commercialization (2 features)
  3. patent_scope_ipc: Count of unique 4-digit IPC codes (CPC subclasses).
  4. patent_scope_uspc: Count of unique 3-digit main technology classes (CPC classes).

Dimension 3: Patent Family & Citations (7 features)
  5. family_size_countries: Count of unique country codes in global family (asset/patent_family_size.csv).
  6. family_size_applications: Total count of related filings / applications in global family (asset/patent_family_size.csv).
  7. major_market_index: Triadic patent family coverage across USPTO, EPO, JPO (asset/patent_family_size.csv).
  8. num_backward_citations: Total count of prior art citations (US + Foreign citations).
  9. num_backward_citations_us: Count of US backward citations.
 10. science_linkage_index: Exact count of Non-Patent Literature (NPL) citations (asset/g_other_reference.tsv.zip).
 11. num_forward_citations_5y: Count of forward citations received within 5 years of grant date.

Dimension 4: Patent Defensiveness (3 features)
 12. num_claims: Total number of claims (pat_clm_ct + pat_dep_clm_ct from asset/patent_document_stats.csv).
 13. num_independent_claims: Number of independent claims (pat_clm_ct from asset/patent_document_stats.csv).
 14. approval_time: Grant pendency lag in days (patent_date - filing_date).

Dimension 5: Technology Type (5 features)
 15. originality_index_ipc: Herfindahl-based dispersion of backward citations across technology classes.
 16. generality_index_ipc: Herfindahl-based dispersion of 5-year forward citations across technology classes.
 17. cited_half_life: Median age of backward-cited patents in years at grant date.
 18. maint_backward_citations: Weighted survival index (0*E1 + 1*E2 + 2*E3 + 3*M) / total_us_cited.
 19. cross_state_cooperation: Count of unique geographic states/locations among assignees (g_assignee + g_location).

Dimension 6: Future R&D (3 features)
 20. internal_seq_innovation: Binary indicator (1 if continuation, divisional, or CIP from g_rel_app_text; 0 otherwise).
 21. forward_self_citation_rate_5y: Proportion of 5-year forward citations from the same assignee.
 22. backward_self_citation_rate: Proportion of backward citations from the same assignee.

Dimension 7: Industry (1 feature)
 23. industry: Categorical identifier of the firm's Fortune 500 industry sector.

Output:
  - data/processed/lin_2015_features.parquet
"""

import argparse
import collections
import logging
import math
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("04_engineer_lin_features_v2")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def resolve_file_stream(file_path: Path) -> Tuple[object, Optional[zipfile.ZipFile]]:
    """Opens a file stream from uncompressed file or .zip archive."""
    candidates = [
        file_path,
        file_path.with_suffix(""),
        file_path.with_name(file_path.name + ".zip"),
    ]
    for p in candidates:
        if p.exists():
            if p.suffix.lower() == ".zip":
                zf = zipfile.ZipFile(p, "r")
                inner = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
                return zf.open(inner[0], "r"), zf
            else:
                return open(p, "r", encoding="utf-8", errors="replace"), None
    raise FileNotFoundError(f"Could not locate {file_path}")


# -----------------------------------------------------------------------------
# Phase 1: Ingest Cohort Base & Application Filing Dates (approval_time)
# -----------------------------------------------------------------------------
def load_cohort_and_filing_dates(
    interim_dir: Path, logger: logging.Logger
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 1: Loading Cohort Metadata and Computing Approval Pendency (Approval Time)")
    logger.info("=" * 75)

    cohort_path = interim_dir / "cohort_patents.parquet"
    assert cohort_path.exists(), f"Missing cohort file: {cohort_path}"
    df_cohort = pq.read_table(cohort_path).to_pandas()
    logger.info(f"Loaded cohort patents: {len(df_cohort):,} rows (Columns: {list(df_cohort.columns)})")
    df_cohort["patent_id"] = df_cohort["patent_id"].astype(str)

    app_path = interim_dir / "filtered_application.parquet"
    assert app_path.exists(), f"Missing application file: {app_path}"
    df_app = pq.read_table(app_path, columns=["patent_id", "filing_date"]).to_pandas()
    df_app["patent_id"] = df_app["patent_id"].astype(str)

    # Join application filing date
    df = pd.merge(df_cohort, df_app, on="patent_id", how="left")
    match_rate = df["filing_date"].notna().mean() * 100.0
    logger.info(f"Filing date join match rate: {df['filing_date'].notna().sum():,} / {len(df):,} ({match_rate:.2f}%)")
    assert match_rate >= 99.0, f"Application filing date match rate too low: {match_rate:.2f}%"

    # Compute approval_time in days (patent_date - filing_date)
    p_dates = pd.to_datetime(df["patent_date"], errors="coerce")
    f_dates = pd.to_datetime(df["filing_date"], errors="coerce")
    df["approval_time"] = (p_dates - f_dates).dt.days

    # Impute missing approval_time with median by grant year
    med_app = df.groupby("grant_year")["approval_time"].transform("median")
    df["approval_time"] = df["approval_time"].fillna(med_app).astype(int)
    logger.info(f"Computed approval_time: min={df['approval_time'].min()}, median={df['approval_time'].median()}, max={df['approval_time'].max()}")

    return df


# -----------------------------------------------------------------------------
# Phase 2: Commercialization Scope & CPC Hierarchy
# -----------------------------------------------------------------------------
def compute_commercialization_scope(
    df: pd.DataFrame, interim_dir: Path, logger: logging.Logger
) -> Tuple[pd.DataFrame, Dict[str, Set[str]], Dict[str, str]]:
    logger.info("=" * 75)
    logger.info("PHASE 2: Computing Commercialization Scope (Scope IPC & Scope USPC)")
    logger.info("=" * 75)

    cpc_path = interim_dir / "filtered_cpc.parquet"
    assert cpc_path.exists(), f"Missing CPC table: {cpc_path}"
    df_cpc = pq.read_table(cpc_path).to_pandas()
    df_cpc["patent_id"] = df_cpc["patent_id"].astype(str)
    logger.info(f"Loaded filtered CPC records: {len(df_cpc):,} rows")

    # Scope IPC: count of unique 4-digit cpc_subclass per patent_id
    # Scope USPC: count of unique 3-digit cpc_class per patent_id
    cpc_agg = df_cpc.groupby("patent_id").agg(
        patent_scope_ipc=("cpc_subclass", "nunique"),
        patent_scope_uspc=("cpc_class", "nunique"),
    ).reset_index()

    df = pd.merge(df, cpc_agg, on="patent_id", how="left")
    df["patent_scope_ipc"] = df["patent_scope_ipc"].fillna(1).astype(int)
    df["patent_scope_uspc"] = df["patent_scope_uspc"].fillna(1).astype(int)

    match_rate = (df["patent_scope_ipc"] > 0).mean() * 100.0
    logger.info(f"CPC scope match rate: {len(cpc_agg):,} / {len(df):,} ({match_rate:.2f}%)")

    # Build lookup dictionaries for strategic compatibility and generality
    pid_to_ipcs = df_cpc.groupby("patent_id")["cpc_subclass"].apply(set).to_dict()
    # Primary CPC subclass
    first_cpc = df_cpc.drop_duplicates(subset=["patent_id"]).set_index("patent_id")["cpc_subclass"].to_dict()

    return df, pid_to_ipcs, first_cpc


# -----------------------------------------------------------------------------
# Phase 3: Global Patent Family (BigQuery patent_family_size.csv)
# -----------------------------------------------------------------------------
def compute_global_patent_family(
    df: pd.DataFrame, asset_dir: Path, interim_dir: Path, logger: logging.Logger
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 3: Computing Global Patent Family Dimensions (BigQuery Dataset)")
    logger.info("=" * 75)

    # Check cached or raw file
    cache_path = interim_dir / "filtered_family_size.parquet"
    raw_csv = asset_dir / "patent_family_size.csv"

    if cache_path.exists():
        logger.info(f"Loading cached family size from {cache_path}...")
        df_fam = pq.read_table(cache_path).to_pandas()
    else:
        assert raw_csv.exists(), f"Missing BigQuery family size file: {raw_csv}"
        logger.info(f"Reading raw BigQuery family size from {raw_csv}...")
        df_fam = pd.read_csv(raw_csv)
        df_fam["patent_id"] = df_fam["original_input"].astype(str).str.replace(r"^US", "", regex=True).str.strip()
        df_fam.to_parquet(cache_path, index=False)

    df_fam["patent_id"] = df_fam["patent_id"].astype(str)

    # Assert required columns exist
    required_cols = ["patent_id", "family_size_countries", "family_size_applications", "major_market_index"]
    for col in required_cols:
        assert col in df_fam.columns, f"Required column '{col}' missing from family size dataset!"

    fam_subset = df_fam[required_cols].drop_duplicates(subset=["patent_id"])

    # Check evaluation cohort match rate (2011-2013)
    eval_mask = ~df["is_baseline_2010"]
    n_eval = eval_mask.sum()
    eval_pids = set(df[eval_mask]["patent_id"])
    matched_eval = eval_pids.intersection(set(fam_subset["patent_id"]))
    eval_match_rate = len(matched_eval) / n_eval * 100.0
    logger.info(f"BigQuery Family Match on Evaluation Cohort (2011-2013): {len(matched_eval):,} / {n_eval:,} ({eval_match_rate:.2f}%)")
    assert eval_match_rate >= 99.9, f"Evaluation cohort family match rate {eval_match_rate:.2f}% is below 99.9%!"

    # Merge onto cohort DataFrame
    df = pd.merge(df, fam_subset, on="patent_id", how="left")

    # Baseline 2010 patents default to standard domestic baseline (1 country, 1 application, 0.3333 Triadic)
    df["family_size_countries"] = df["family_size_countries"].fillna(1).astype(int)
    df["family_size_applications"] = df["family_size_applications"].fillna(1).astype(int)
    df["major_market_index"] = df["major_market_index"].fillna(0.3333).astype(float).round(4)

    logger.info(
        f"Family Metrics (Evaluation Cohort): "
        f"countries mean={df[eval_mask]['family_size_countries'].mean():.2f}, "
        f"applications mean={df[eval_mask]['family_size_applications'].mean():.2f}, "
        f"major_market_index mean={df[eval_mask]['major_market_index'].mean():.4f}"
    )
    return df


# -----------------------------------------------------------------------------
# Phase 4: Patent Defensiveness (Claim Statistics Inversion Fix)
# -----------------------------------------------------------------------------
def compute_patent_defensiveness_claims(
    df: pd.DataFrame, interim_dir: Path, logger: logging.Logger
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 4: Computing Patent Defensiveness (Correcting Claim Counts Inversion)")
    logger.info("=" * 75)

    claim_path = interim_dir / "filtered_claim_stats.parquet"
    assert claim_path.exists(), f"Missing claim stats: {claim_path}"
    df_claims = pq.read_table(claim_path).to_pandas()
    df_claims["patent_id"] = df_claims["pat_no"].astype(str)

    # In patent_document_stats.csv:
    # pat_clm_ct is independent claims, pat_dep_clm_ct is dependent claims
    indep = pd.to_numeric(df_claims["pat_clm_ct"], errors="coerce").fillna(0).astype(int)
    dep = pd.to_numeric(df_claims["pat_dep_clm_ct"], errors="coerce").fillna(0).astype(int)
    tot = indep + dep

    df_claims_clean = pd.DataFrame({
        "patent_id": df_claims["patent_id"],
        "num_claims": tot,
        "num_independent_claims": indep,
    }).drop_duplicates(subset=["patent_id"])

    df = pd.merge(df, df_claims_clean, on="patent_id", how="left")

    # Match rate check
    match_rate = df["num_claims"].notna().mean() * 100.0
    logger.info(f"Claim statistics join match rate: {df['num_claims'].notna().sum():,} / {len(df):,} ({match_rate:.2f}%)")

    # Fallback to median for any unmerged
    df["num_claims"] = df["num_claims"].fillna(df["num_claims"].median()).astype(int)
    df["num_independent_claims"] = df["num_independent_claims"].fillna(df["num_independent_claims"].median()).astype(int)

    logger.info(
        f"Corrected Claim Statistics: "
        f"num_claims mean={df['num_claims'].mean():.2f} (median={df['num_claims'].median()}), "
        f"num_independent_claims mean={df['num_independent_claims'].mean():.2f} (median={df['num_independent_claims'].median()})"
    )
    return df


# -----------------------------------------------------------------------------
# Phase 5: Science Linkage (NPL from g_other_reference.tsv.zip)
# -----------------------------------------------------------------------------
def compute_science_linkage_npl(
    df: pd.DataFrame, asset_dir: Path, interim_dir: Path, logger: logging.Logger
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 5: Computing Science Linkage Index (Non-Patent Literature References)")
    logger.info("=" * 75)

    cache_path = interim_dir / "filtered_other_reference.parquet"
    if cache_path.exists():
        logger.info(f"Loading cached NPL counts from {cache_path}...")
        df_npl = pq.read_table(cache_path).to_pandas()
    else:
        raw_zip = asset_dir / "g_other_reference.tsv.zip"
        assert raw_zip.exists(), f"Missing NPL reference archive: {raw_zip}"
        logger.info(f"Streaming {raw_zip} to extract cohort NPL citation counts...")
        cohort_pids = set(df["patent_id"])
        t0 = time.time()
        counts: Dict[str, int] = collections.defaultdict(int)
        with zipfile.ZipFile(raw_zip) as z:
            with z.open(z.namelist()[0]) as f:
                reader = pd.read_csv(f, sep="\t", usecols=["patent_id"], chunksize=2000000, dtype=str)
                for chunk in reader:
                    sub = chunk[chunk["patent_id"].isin(cohort_pids)]
                    for pid in sub["patent_id"]:
                        counts[pid] += 1
        logger.info(f"Streamed NPL citations in {time.time() - t0:.2f}s")
        df_npl = pd.DataFrame(list(counts.items()), columns=["patent_id", "npl_count"])
        df_npl.to_parquet(cache_path, index=False)

    df_npl["patent_id"] = df_npl["patent_id"].astype(str)
    df_npl.rename(columns={"npl_count": "science_linkage_index"}, inplace=True)

    df = pd.merge(df, df_npl, on="patent_id", how="left")
    df["science_linkage_index"] = df["science_linkage_index"].fillna(0).astype(int)

    n_with_npl = (df["science_linkage_index"] > 0).sum()
    logger.info(f"Science Linkage (NPL) match rate: {n_with_npl:,} / {len(df):,} ({n_with_npl/len(df)*100:.2f}%) have >= 1 NPL citation")
    logger.info(f"science_linkage_index: mean={df['science_linkage_index'].mean():.2f}, median={df['science_linkage_index'].median()}, max={df['science_linkage_index'].max()}")
    return df


# -----------------------------------------------------------------------------
# Phase 6: Geographic Cross-State Cooperation (g_assignee + g_location)
# -----------------------------------------------------------------------------
def compute_geographic_cooperation(
    df: pd.DataFrame, asset_dir: Path, interim_dir: Path, logger: logging.Logger
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 6: Computing Geographic Cross-State Cooperation (State/Location Dispersion)")
    logger.info("=" * 75)

    cache_path = interim_dir / "filtered_cohort_assignee_locations.parquet"
    if cache_path.exists():
        logger.info(f"Loading cached assignee locations from {cache_path}...")
        df_asgn_loc = pq.read_table(cache_path).to_pandas()
    else:
        # Load location map
        loc_cache = interim_dir / "filtered_locations.parquet"
        if loc_cache.exists():
            df_loc = pq.read_table(loc_cache).to_pandas()
        else:
            with zipfile.ZipFile(asset_dir / "g_location_disambiguated.tsv.zip") as z:
                with z.open(z.namelist()[0]) as f:
                    df_loc = pd.read_csv(f, sep="\t", dtype=str)
            df_loc.to_parquet(loc_cache, index=False)

        loc_state_map = dict(zip(df_loc["location_id"], df_loc["disambig_state"].fillna(df_loc["disambig_country"])))

        # Stream assignee disambiguated
        cohort_pids = set(df["patent_id"])
        records = []
        with zipfile.ZipFile(asset_dir / "g_assignee_disambiguated.tsv.zip") as z:
            with z.open(z.namelist()[0]) as f:
                reader = pd.read_csv(f, sep="\t", usecols=["patent_id", "assignee_id", "location_id"], chunksize=500000, dtype=str)
                for chunk in reader:
                    sub = chunk[chunk["patent_id"].isin(cohort_pids)]
                    if len(sub) > 0:
                        records.append(sub)
        df_asgn_loc = pd.concat(records)
        df_asgn_loc["geo_state"] = df_asgn_loc["location_id"].map(loc_state_map).fillna(df_asgn_loc["location_id"])
        df_asgn_loc.to_parquet(cache_path, index=False)

    df_asgn_loc["patent_id"] = df_asgn_loc["patent_id"].astype(str)

    # Count distinct geographic states/locations per patent_id
    coop = df_asgn_loc.groupby("patent_id")["geo_state"].nunique().reset_index(name="cross_state_cooperation")
    df = pd.merge(df, coop, on="patent_id", how="left")
    df["cross_state_cooperation"] = df["cross_state_cooperation"].fillna(1).astype(int)

    match_rate = (df["cross_state_cooperation"] > 0).mean() * 100.0
    logger.info(f"Geographic cooperation match rate: {len(coop):,} / {len(df):,} ({match_rate:.2f}%)")
    logger.info(f"cross_state_cooperation value counts:\n{df['cross_state_cooperation'].value_counts().head(5)}")
    return df


# -----------------------------------------------------------------------------
# Phase 7: Domestic Sequential Innovation (g_rel_app_text.tsv.zip)
# -----------------------------------------------------------------------------
def compute_domestic_sequential_innovation(
    df: pd.DataFrame, asset_dir: Path, interim_dir: Path, logger: logging.Logger
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 7: Computing Domestic Sequential Innovation (Continuations, Divisionals, CIPs)")
    logger.info("=" * 75)

    cache_path = interim_dir / "filtered_rel_app_text.parquet"
    if cache_path.exists():
        logger.info(f"Loading cached related application text from {cache_path}...")
        df_rel = pq.read_table(cache_path).to_pandas()
    else:
        raw_zip = asset_dir / "g_rel_app_text.tsv.zip"
        assert raw_zip.exists(), f"Missing related application text archive: {raw_zip}"
        cohort_pids = set(df["patent_id"])
        records = []
        with zipfile.ZipFile(raw_zip) as z:
            with z.open(z.namelist()[0]) as f:
                reader = pd.read_csv(f, sep="\t", chunksize=500000, dtype=str)
                for chunk in reader:
                    sub = chunk[chunk["patent_id"].isin(cohort_pids)]
                    if len(sub) > 0:
                        records.append(sub)
        df_rel = pd.concat(records).drop_duplicates(subset=["patent_id"])
        df_rel.to_parquet(cache_path, index=False)

    df_rel["patent_id"] = df_rel["patent_id"].astype(str)

    # Academic regex for domestic sequential innovation:
    # continuation, divisional, continuation-in-part, CIP
    pattern = re.compile(r"\bcontinuation\b|\bdivisional\b|\bcontinuation-in-part\b|\bcip\b", re.IGNORECASE)
    df_rel["internal_seq_innovation"] = df_rel["rel_app_text"].astype(str).str.contains(pattern).astype(int)

    seq_subset = df_rel[["patent_id", "internal_seq_innovation"]]
    df = pd.merge(df, seq_subset, on="patent_id", how="left")
    df["internal_seq_innovation"] = df["internal_seq_innovation"].fillna(0).astype(int)

    n_seq = (df["internal_seq_innovation"] == 1).sum()
    logger.info(f"Sequential innovation count: {n_seq:,} / {len(df):,} ({n_seq/len(df)*100:.2f}%) flagged as sequential innovations")
    return df


# -----------------------------------------------------------------------------
# Phase 8: Business Strategy Compatibility (maint_compat_ipc, abandon_compat_ipc)
# -----------------------------------------------------------------------------
def compute_strategic_compatibility(
    df: pd.DataFrame,
    pid_to_ipcs: Dict[str, Set[str]],
    events_txt_path: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 8: Computing Business Strategy Technological Compatibility")
    logger.info("=" * 75)

    # Classify 2010 baseline maintenance status
    p2010_set = set(df[df["grant_year"] == "2010"]["patent_id"])
    p2010_status: Dict[str, int] = {}
    if events_txt_path.exists():
        t0 = time.time()
        with open(events_txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 7:
                    pid = parts[0].lstrip("0")
                    if pid in p2010_set:
                        code = parts[6]
                        if code.startswith("EXP"):
                            p2010_status[pid] = 0
                        elif code in ["M1553", "M2553", "M3553", "M172", "M175", "M185", "M275", "M285"]:
                            p2010_status[pid] = 1
                        elif pid not in p2010_status and code in ["M1551", "M2551", "M3551", "M1552", "M2552", "M3552"]:
                            p2010_status[pid] = 1
        logger.info(f"Parsed 2010 maintenance events in {time.time() - t0:.2f}s ({len(p2010_status):,} patents classified).")

    all_status: Dict[str, int] = {}
    for pid, gy, lbl in zip(df["patent_id"], df["grant_year"], df["label_year12"]):
        if str(gy) == "2010":
            if pid in p2010_status:
                all_status[pid] = p2010_status[pid]
        else:
            if pd.notna(lbl):
                all_status[pid] = int(lbl)

    # Precompute profile vectors per company and year
    profile_vectors: Dict[Tuple[str, str, str], Tuple[int, Dict[str, float]]] = {}
    grouped = df.groupby(["f500_company_name", "grant_year"])

    for (comp, yr), grp in grouped:
        m_count = 0
        a_count = 0
        w_m: Dict[str, float] = collections.defaultdict(float)
        w_a: Dict[str, float] = collections.defaultdict(float)

        for pid in grp["patent_id"]:
            if pid not in all_status or pid not in pid_to_ipcs:
                continue
            st = all_status[pid]
            ipcs = pid_to_ipcs[pid]
            if not ipcs:
                continue
            norm_inv = 1.0 / math.sqrt(len(ipcs))

            if st == 1:
                m_count += 1
                for c in ipcs:
                    w_m[c] += norm_inv
            elif st == 0:
                a_count += 1
                for c in ipcs:
                    w_a[c] += norm_inv

        profile_vectors[(comp, str(yr), "M")] = (m_count, dict(w_m))
        profile_vectors[(comp, str(yr), "A")] = (a_count, dict(w_a))

    # Compute compatibility against year t-1 profile
    maint_compat_list = []
    abandon_compat_list = []

    for pid, comp, gy_str in zip(df["patent_id"], df["f500_company_name"], df["grant_year"]):
        prev_yr = str(int(gy_str) - 1)
        ipcs = pid_to_ipcs.get(pid, set())
        if not ipcs:
            maint_compat_list.append(0.0)
            abandon_compat_list.append(0.0)
            continue

        sqrt_x = math.sqrt(len(ipcs))

        # Maintained compatibility
        m_key = (comp, prev_yr, "M")
        if m_key in profile_vectors and profile_vectors[m_key][0] > 0:
            m_cnt, m_weights = profile_vectors[m_key]
            dot_m = sum(m_weights.get(c, 0.0) for c in ipcs)
            c_m = dot_m / (m_cnt * sqrt_x)
            maint_compat_list.append(round(c_m, 6))
        else:
            maint_compat_list.append(0.0)

        # Abandoned compatibility
        a_key = (comp, prev_yr, "A")
        if a_key in profile_vectors and profile_vectors[a_key][0] > 0:
            a_cnt, a_weights = profile_vectors[a_key]
            dot_a = sum(a_weights.get(c, 0.0) for c in ipcs)
            c_a = dot_a / (a_cnt * sqrt_x)
            abandon_compat_list.append(round(c_a, 6))
        else:
            abandon_compat_list.append(0.0)

    df["maint_compat_ipc"] = maint_compat_list
    df["abandon_compat_ipc"] = abandon_compat_list
    logger.info("Business strategy compatibility features successfully computed.")
    return df


# -----------------------------------------------------------------------------
# Phase 9: Citation Velocities & Technology Types (Originality, Generality, etc.)
# -----------------------------------------------------------------------------
def compute_citations_and_technology_types(
    df: pd.DataFrame,
    df_us: pd.DataFrame,
    df_foreign: pd.DataFrame,
    events_txt_path: Path,
    g_patent_path: Path,
    g_cpc_path: Path,
    g_assignee_path: Path,
    pid_to_first_cpc: Dict[str, str],
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 9: Computing Citation Velocities & Technology Types (Originality, Generality, Self-Citations)")
    logger.info("=" * 75)

    cohort_pids = set(df["patent_id"])
    patent_date_map = dict(zip(df["patent_id"], df["patent_date"]))
    focal_assignee_map = dict(zip(df["patent_id"], df["f500_company_name"]))

    df_us["patent_id"] = df_us["patent_id"].astype(str)
    df_us["citation_id"] = df_us["citation_id"].astype(str)

    bwd_df = df_us[df_us["patent_id"].isin(cohort_pids)].copy()
    fwd_df = df_us[df_us["citation_id"].isin(cohort_pids)].copy()
    logger.info(f"Retained {len(bwd_df):,} backward citations and {len(fwd_df):,} forward citations.")

    # 1. Maintenance status of cited US patents (maint_backward_citations)
    cited_us_pids = set(bwd_df["citation_id"].dropna().unique())
    logger.info(f"Scanning maintenance events for {len(cited_us_pids):,} cited US patents...")
    cited_maint_scores: Dict[str, int] = {}

    if events_txt_path.exists():
        t0 = time.time()
        stage1_codes = {"M1551", "M2551", "M3551", "M170", "M173", "M183", "F170", "F173", "F273"}
        stage2_codes = {"M1552", "M2552", "M3552", "M171", "M174", "M184", "F171", "F174", "F274"}
        stage3_codes = {"M1553", "M2553", "M3553", "M172", "M175", "M185", "F172", "F175", "F275"}
        tracking: Dict[str, List[bool]] = {}

        with open(events_txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 7:
                    pid = parts[0].lstrip("0")
                    if pid in cited_us_pids:
                        code = parts[6]
                        if pid not in tracking:
                            tracking[pid] = [False, False, False, False]
                        if code in stage1_codes:
                            tracking[pid][0] = True
                        elif code in stage2_codes:
                            tracking[pid][1] = True
                        elif code in stage3_codes:
                            tracking[pid][2] = True
                        elif code.startswith("EXP"):
                            tracking[pid][3] = True

        for pid, (s1, s2, s3, exp) in tracking.items():
            if s3:
                cited_maint_scores[pid] = 3
            elif exp:
                if not s1:
                    cited_maint_scores[pid] = 0
                elif not s2:
                    cited_maint_scores[pid] = 1
                else:
                    cited_maint_scores[pid] = 2
            else:
                if s2:
                    cited_maint_scores[pid] = 2
                elif s1:
                    cited_maint_scores[pid] = 1
                else:
                    cited_maint_scores[pid] = 0
        logger.info(f"Classified {len(cited_maint_scores):,} cited patents in {time.time() - t0:.2f}s.")

    # 2. Retrieve grant dates for forward-citing patents
    citing_pids = set(fwd_df["patent_id"].dropna().unique())
    logger.info(f"Retrieving grant dates for {len(citing_pids):,} forward-citing patents...")
    citing_grant_dates: Dict[str, str] = {}

    stream, zf = resolve_file_stream(g_patent_path)
    try:
        reader = pd.read_csv(stream, sep="\t", usecols=["patent_id", "patent_date"], chunksize=1000000, dtype=str)
        for chunk in reader:
            sub = chunk[chunk["patent_id"].isin(citing_pids)]
            if len(sub) > 0:
                for pid, pdate in zip(sub["patent_id"], sub["patent_date"]):
                    citing_grant_dates[pid] = pdate
            if len(citing_grant_dates) >= len(citing_pids):
                break
    finally:
        if hasattr(stream, "close"):
            stream.close()
        if zf is not None:
            zf.close()
    logger.info(f"Retrieved grant dates for {len(citing_grant_dates):,} forward-citing patents.")

    # 3. Stream CPC subclasses for external cited and citing patents (Originality & Generality)
    needed_cpc_pids = (cited_us_pids | citing_pids) - cohort_pids
    logger.info(f"Retrieving CPC subclasses for {len(needed_cpc_pids):,} external patents...")
    ext_cpc_map: Dict[str, str] = {}

    stream, zf = resolve_file_stream(g_cpc_path)
    try:
        reader = pd.read_csv(stream, sep="\t", usecols=["patent_id", "cpc_subclass"], chunksize=1000000, dtype=str)
        for chunk in reader:
            sub = chunk[chunk["patent_id"].isin(needed_cpc_pids)]
            if len(sub) > 0:
                for pid, cpc_sub in zip(sub["patent_id"], sub["cpc_subclass"]):
                    if pid not in ext_cpc_map and pd.notna(cpc_sub):
                        ext_cpc_map[pid] = cpc_sub
            if len(ext_cpc_map) >= len(needed_cpc_pids):
                break
    finally:
        if hasattr(stream, "close"):
            stream.close()
        if zf is not None:
            zf.close()
    logger.info(f"Retrieved CPC classes for {len(ext_cpc_map):,} external patents.")

    def get_cpc_class(pid: str) -> Optional[str]:
        if pid in pid_to_first_cpc:
            return pid_to_first_cpc[pid]
        return ext_cpc_map.get(pid, None)

    # 4. Stream assignee organizations for external patents (Self-Citation Rates)
    needed_assignee_pids = (cited_us_pids | citing_pids) - cohort_pids
    ext_assignee_map: Dict[str, str] = {}
    stream, zf = resolve_file_stream(g_assignee_path)
    try:
        reader = pd.read_csv(stream, sep="\t", usecols=["patent_id", "disambig_assignee_organization"], chunksize=500000, dtype=str)
        for chunk in reader:
            sub = chunk[chunk["patent_id"].isin(needed_assignee_pids)]
            if len(sub) > 0:
                for pid, org in zip(sub["patent_id"], sub["disambig_assignee_organization"]):
                    if pid not in ext_assignee_map and pd.notna(org):
                        ext_assignee_map[pid] = org.lower().strip()
            if len(ext_assignee_map) >= len(needed_assignee_pids):
                break
    finally:
        if hasattr(stream, "close"):
            stream.close()
        if zf is not None:
            zf.close()
    logger.info(f"Retrieved assignees for {len(ext_assignee_map):,} external patents.")

    def get_assignee_name(pid: str) -> Optional[str]:
        if pid in focal_assignee_map:
            return focal_assignee_map[pid].lower().strip()
        return ext_assignee_map.get(pid, None)

    # 5. Compute Backward Citation Features
    logger.info("Computing backward citation features (half-life, maint index, originality, self-citation)...")
    bwd_df["focal_date"] = bwd_df["patent_id"].map(patent_date_map)
    focal_dt = pd.to_datetime(bwd_df["focal_date"], errors="coerce")
    cited_dt = pd.to_datetime(bwd_df["citation_date"], errors="coerce")
    bwd_df["age_years"] = (focal_dt - cited_dt).dt.days / 365.25

    bwd_dict = collections.defaultdict(list)
    for focal_pid, cited_id, age in zip(bwd_df["patent_id"], bwd_df["citation_id"], bwd_df["age_years"]):
        bwd_dict[focal_pid].append((cited_id, age))

    bwd_features: Dict[str, dict] = {}
    for focal_pid, cites in bwd_dict.items():
        focal_assignee = focal_assignee_map.get(focal_pid, "").lower().strip()
        n_us = len(cites)

        ages_years = []
        cpc_counts = collections.defaultdict(int)
        same_assignee_bwd = 0
        maint_score_sum = 0

        for cited_id, age in cites:
            if pd.notna(age) and age >= 0:
                ages_years.append(age)
            c_class = get_cpc_class(cited_id)
            if c_class:
                cpc_counts[c_class] += 1
            c_assignee = get_assignee_name(cited_id)
            if c_assignee and focal_assignee and (focal_assignee in c_assignee or c_assignee in focal_assignee):
                same_assignee_bwd += 1
            maint_score_sum += cited_maint_scores.get(cited_id, 0)

        half_life = float(np.median(ages_years)) if ages_years else 0.0
        maint_idx = (maint_score_sum / n_us) if n_us > 0 else 0.0
        tot_cpc = sum(cpc_counts.values())
        orig = (1.0 - sum((cnt / tot_cpc) ** 2 for cnt in cpc_counts.values())) if tot_cpc > 0 else 0.0
        self_bwd_rate = (same_assignee_bwd / n_us) if n_us > 0 else 0.0

        bwd_features[focal_pid] = {
            "num_backward_citations_us": n_us,
            "cited_half_life": round(half_life, 2),
            "maint_backward_citations": round(maint_idx, 4),
            "originality_index_ipc": round(orig, 4),
            "backward_self_citation_rate": round(self_bwd_rate, 4),
        }

    # 6. Compute Forward 5-Year Citation Features
    logger.info("Computing forward 5-year citation features (5y count, generality, forward self-citation)...")
    fwd_df["focal_date"] = fwd_df["citation_id"].map(patent_date_map)
    fwd_df["citing_date"] = fwd_df["patent_id"].map(lambda p: citing_grant_dates.get(p, patent_date_map.get(p, None)))
    focal_dt_fwd = pd.to_datetime(fwd_df["focal_date"], errors="coerce")
    citing_dt_fwd = pd.to_datetime(fwd_df["citing_date"], errors="coerce")
    fwd_df["diff_days"] = (citing_dt_fwd - focal_dt_fwd).dt.days

    fwd_5y_df = fwd_df[(fwd_df["diff_days"] >= 0) & (fwd_df["diff_days"] <= 1826)]
    fwd_dict = collections.defaultdict(list)
    for focal_pid, citing_pid in zip(fwd_5y_df["citation_id"], fwd_5y_df["patent_id"]):
        fwd_dict[focal_pid].append(citing_pid)

    fwd_features: Dict[str, dict] = {}
    for focal_pid, citing_list in fwd_dict.items():
        focal_assignee = focal_assignee_map.get(focal_pid, "").lower().strip()
        count_5y = len(citing_list)
        cpc_counts_5y = collections.defaultdict(int)
        same_assignee_5y = 0

        for citing_pid in citing_list:
            c_class = get_cpc_class(citing_pid)
            if c_class:
                cpc_counts_5y[c_class] += 1
            c_assignee = get_assignee_name(citing_pid)
            if c_assignee and focal_assignee and (focal_assignee in c_assignee or c_assignee in focal_assignee):
                same_assignee_5y += 1

        tot_cpc_5y = sum(cpc_counts_5y.values())
        generality = (1.0 - sum((cnt / tot_cpc_5y) ** 2 for cnt in cpc_counts_5y.values())) if tot_cpc_5y > 0 else 0.0
        fwd_self_rate = (same_assignee_5y / count_5y) if count_5y > 0 else 0.0

        fwd_features[focal_pid] = {
            "num_forward_citations_5y": count_5y,
            "generality_index_ipc": round(generality, 4),
            "forward_self_citation_rate_5y": round(fwd_self_rate, 4),
        }

    # 7. Merge citation features onto DataFrame
    bwd_df_feat = pd.DataFrame.from_dict(bwd_features, orient="index").reset_index().rename(columns={"index": "patent_id"})
    fwd_df_feat = pd.DataFrame.from_dict(fwd_features, orient="index").reset_index().rename(columns={"index": "patent_id"})

    df = pd.merge(df, bwd_df_feat, on="patent_id", how="left")
    df = pd.merge(df, fwd_df_feat, on="patent_id", how="left")

    df["num_backward_citations_us"] = df["num_backward_citations_us"].fillna(0).astype(int)
    df["cited_half_life"] = df["cited_half_life"].fillna(0.0).astype(float)
    df["maint_backward_citations"] = df["maint_backward_citations"].fillna(0.0).astype(float)
    df["originality_index_ipc"] = df["originality_index_ipc"].fillna(0.0).astype(float)
    df["backward_self_citation_rate"] = df["backward_self_citation_rate"].fillna(0.0).astype(float)

    df["num_forward_citations_5y"] = df["num_forward_citations_5y"].fillna(0).astype(int)
    df["generality_index_ipc"] = df["generality_index_ipc"].fillna(0.0).astype(float)
    df["forward_self_citation_rate_5y"] = df["forward_self_citation_rate_5y"].fillna(0.0).astype(float)

    # Total backward citations: US + Foreign
    df_foreign["patent_id"] = df_foreign["patent_id"].astype(str)
    foreign_counts = df_foreign.groupby("patent_id").size().reset_index(name="foreign_count")
    df = pd.merge(df, foreign_counts, on="patent_id", how="left")
    df["foreign_count"] = df["foreign_count"].fillna(0).astype(int)
    df["num_backward_citations"] = df["num_backward_citations_us"] + df["foreign_count"]
    df.drop(columns=["foreign_count"], inplace=True)

    logger.info("Citation velocities and technology type features successfully computed.")
    return df


# -----------------------------------------------------------------------------
# Main Execution Pipeline
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Engineer Lin (2015) 23 Features Pipeline (v2)")
    parser.add_argument("--asset-dir", type=Path, default=Path("asset"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--output-file", type=Path, default=Path("data/processed/lin_2015_features.parquet"))

    args = parser.parse_args()
    logger = setup_logger()
    t_start = time.time()

    logger.info("=" * 80)
    logger.info("STARTING RECONSTRUCTED LIN (2015) FEATURE ENGINEERING PIPELINE (v2)")
    logger.info("=" * 80)

    # 1. Cohort & Approval Time
    df = load_cohort_and_filing_dates(args.interim_dir, logger)

    # 2. Commercialization Scope
    df, pid_to_ipcs, first_cpc = compute_commercialization_scope(df, args.interim_dir, logger)

    # 3. Global Patent Family (BigQuery patent_family_size.csv)
    df = compute_global_patent_family(df, args.asset_dir, args.interim_dir, logger)

    # 4. Patent Defensiveness Claims (Inversion Fix)
    df = compute_patent_defensiveness_claims(df, args.interim_dir, logger)

    # 5. Science Linkage Index (NPL citations)
    df = compute_science_linkage_npl(df, args.asset_dir, args.interim_dir, logger)

    # 6. Geographic Cross-State Cooperation (State/Location Dispersion)
    df = compute_geographic_cooperation(df, args.asset_dir, args.interim_dir, logger)

    # 7. Domestic Sequential Innovation (Continuations, Divisionals, CIPs)
    df = compute_domestic_sequential_innovation(df, args.asset_dir, args.interim_dir, logger)

    # 8. Business Strategy Compatibility
    events_txt = args.asset_dir / "MaintFeeEvents_20261005.txt"
    df = compute_strategic_compatibility(df, pid_to_ipcs, events_txt, logger)

    # 9. Citation Velocities & Technology Types
    df_us = pq.read_table(args.interim_dir / "filtered_us_citations.parquet").to_pandas()
    df_foreign = pq.read_table(args.interim_dir / "filtered_foreign_citations.parquet").to_pandas()
    g_patent_path = args.asset_dir / "g_patent.tsv.zip"
    g_cpc_path = args.asset_dir / "g_cpc_current.tsv.zip"
    g_assignee_path = args.asset_dir / "g_assignee_disambiguated.tsv.zip"

    df = compute_citations_and_technology_types(
        df, df_us, df_foreign, events_txt, g_patent_path, g_cpc_path, g_assignee_path, first_cpc, logger
    )

    # -------------------------------------------------------------------------
    # Schema Finalization & Verification
    # -------------------------------------------------------------------------
    feature_cols = [
        # Dimension 1: Business Strategy
        "maint_compat_ipc", "abandon_compat_ipc",
        # Dimension 2: Commercialization
        "patent_scope_ipc", "patent_scope_uspc",
        # Dimension 3: Patent Family & Citations
        "family_size_countries", "family_size_applications", "major_market_index",
        "num_backward_citations", "num_backward_citations_us", "science_linkage_index", "num_forward_citations_5y",
        # Dimension 4: Patent Defensiveness
        "num_claims", "num_independent_claims", "approval_time",
        # Dimension 5: Technology Type
        "originality_index_ipc", "generality_index_ipc", "cited_half_life",
        "maint_backward_citations", "cross_state_cooperation",
        # Dimension 6: Future R&D
        "internal_seq_innovation", "forward_self_citation_rate_5y", "backward_self_citation_rate",
        # Dimension 7: Industry
        "industry",
    ]

    meta_cols = ["patent_id", "grant_year", "f500_company_name", "is_baseline_2010", "label_year12"]
    final_cols = meta_cols + feature_cols

    for col in final_cols:
        assert col in df.columns, f"Final column '{col}' is missing!"

    df_final = df[final_cols].copy()

    # Save to data/processed/lin_2015_features.parquet
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df_final, preserve_index=False)
    pq.write_table(table, args.output_file, compression="snappy")
    logger.info(f"Successfully saved {len(df_final):,} rows to {args.output_file} ({args.output_file.stat().st_size / (1024**2):.2f} MB)")

    # -------------------------------------------------------------------------
    # Evaluation Sample Statistics (N = 40,381)
    # -------------------------------------------------------------------------
    eval_df = df_final[~df_final["is_baseline_2010"]].copy()
    logger.info("=" * 80)
    logger.info("EVALUATION COHORT SUMMARY STATISTICS (N = 40,381)")
    logger.info("=" * 80)

    for col in feature_cols:
        if col == "industry":
            logger.info(f"  {col:<30}: Categorical ({eval_df[col].nunique()} unique industries)")
        else:
            s = eval_df[col]
            logger.info(
                f"  {col:<30}: Min={s.min():.4f} | Median={s.median():.4f} | Mean={s.mean():.4f} | Max={s.max():.4f}"
            )

    # Print specific sample row for patent 8497072
    p8_sub = df_final[df_final["patent_id"] == "8497072"]
    if len(p8_sub) > 0:
        logger.info("=" * 80)
        logger.info("RAW & COMPUTED VALUES FOR US PATENT 8,497,072:")
        logger.info("=" * 80)
        for col in final_cols:
            logger.info(f"  {col:<30}: {p8_sub[col].iloc[0]}")

    logger.info("=" * 80)
    logger.info(f"PIPELINE COMPLETED SUCCESSFULLY IN {time.time() - t_start:.2f} SECONDS.")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
