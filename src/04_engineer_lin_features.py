#!/usr/bin/env python3
"""
src/04_engineer_lin_features.py

Extracts all 23 features across the 7 dimensions defined by Pei-Yu Lin (2015)
for the filtered Fortune 500 patent cohort:

Dimension 1: Business Strategy (2 features)
  1. maint_compat_ipc: Cosine similarity between focal patent's IPC vector and
     maintained patents of the same assignee in year t-1.
  2. abandon_compat_ipc: Cosine similarity between focal patent's IPC vector and
     abandoned patents of the same assignee in year t-1.

Dimension 2: Commercialization (2 features)
  3. patent_scope_ipc: Count of unique 4-digit IPC codes (CPC subclasses).
  4. patent_scope_uspc: Count of unique 3-digit main technology classes (CPC classes).

Dimension 3: Patent Family & Citations (7 features)
  5. family_size_countries: Count of unique country codes in family (foreign + US).
  6. family_size_applications: Total count of related filings / applications.
  7. major_market_index: Proportion of filings across USPTO, EPO, JPO (/ 3.0).
  8. num_backward_citations: Total count of prior art citations (US + Foreign).
  9. num_backward_citations_us: Count of US backward citations.
 10. science_linkage_index: Count of non-patent literature / other citations.
 11. num_forward_citations_5y: Count of forward citations received within 5 years of grant.

Dimension 4: Patent Defensiveness (3 features)
 12. num_claims: Total number of claims.
 13. num_independent_claims: Number of independent claims (total - dependent).
 14. approval_time: Grant pendency lag in days (patent_date - filing_date).

Dimension 5: Technology Type (5 features)
 15. originality_index_ipc: Herfindahl-based dispersion of backward citations across technology classes.
 16. generality_index_ipc: Herfindahl-based dispersion of 5-year forward citations across technology classes.
 17. cited_half_life: Median age of backward-cited patents in years.
 18. maint_backward_citations: Weighted survival index (0*E1 + 1*E2 + 2*E3 + 3*M) / total_us_cited.
 19. cross_state_cooperation: Count of unique states/countries/locations among assignees/inventors.

Dimension 6: Future R&D (3 features)
 20. internal_seq_innovation: Binary indicator (1 if continuation, divisional, or CIP; 0 otherwise).
 21. forward_self_citation_rate_5y: Proportion of 5-year forward citations from the same assignee.
 22. backward_self_citation_rate: Proportion of backward citations from the same assignee.

Dimension 7: Industry (1 feature)
 23. industry: Categorical identifier of the firm's industry sector.

Output:
  - data/processed/lin_2015_features.parquet
"""

import argparse
import collections
import logging
import math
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
    logger = logging.getLogger("04_engineer_lin_features")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def format_markdown_table(df: pd.DataFrame) -> str:
    """Generates clean GitHub-flavored Markdown table from DataFrame."""
    headers = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        row_str = []
        for val in row:
            if isinstance(val, (int, float)):
                if isinstance(val, float):
                    row_str.append(f"{val:,.4f}")
                else:
                    row_str.append(f"{val:,}")
            else:
                row_str.append(str(val))
        lines.append("| " + " | ".join(row_str) + " |")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Phase 1: Load Cohort & Core Relational Data
# -----------------------------------------------------------------------------

def load_cohort_and_relational(
    interim_dir: Path, logger: logging.Logger
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logger.info("=" * 70)
    logger.info("PHASE 1: Loading Cohort and Intermediary Relational Tables")
    logger.info("=" * 70)

    patents_file = interim_dir / "cohort_patents.parquet"
    logger.info(f"Loading {patents_file}...")
    df_patents = pq.read_table(patents_file).to_pandas()
    logger.info(f"Loaded {len(df_patents):,} cohort patents.")

    assignees_file = interim_dir / "cohort_patent_assignees.parquet"
    logger.info(f"Loading {assignees_file}...")
    df_assignees = pq.read_table(assignees_file).to_pandas()

    app_file = interim_dir / "filtered_application.parquet"
    logger.info(f"Loading {app_file}...")
    df_app = pq.read_table(app_file).to_pandas()

    cpc_file = interim_dir / "filtered_cpc.parquet"
    logger.info(f"Loading {cpc_file}...")
    df_cpc = pq.read_table(cpc_file).to_pandas()

    claim_file = interim_dir / "filtered_claim_stats.parquet"
    logger.info(f"Loading {claim_file}...")
    df_claims = pq.read_table(claim_file).to_pandas()

    foreign_file = interim_dir / "filtered_foreign_citations.parquet"
    logger.info(f"Loading {foreign_file}...")
    df_foreign = pq.read_table(foreign_file).to_pandas()

    us_file = interim_dir / "filtered_us_citations.parquet"
    logger.info(f"Loading {us_file}...")
    df_us = pq.read_table(us_file).to_pandas()

    return df_patents, df_assignees, df_app, df_cpc, df_claims, df_foreign, df_us


# -----------------------------------------------------------------------------
# Phase 2: Compute Dimensions 2, 4, 7 (Commercialization, Defensiveness, Industry)
# -----------------------------------------------------------------------------

def compute_commercialization_and_defensiveness(
    df_patents: pd.DataFrame,
    df_cpc: pd.DataFrame,
    df_app: pd.DataFrame,
    df_claims: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("PHASE 2: Computing Commercialization, Defensiveness, and Industry")
    logger.info("=" * 70)

    # 1. CPC scopes: patent_scope_ipc (4-digit subclass), patent_scope_uspc (3-digit class)
    logger.info("Aggregating CPC subclass & class scopes...")
    cpc_subclass_dict = collections.defaultdict(set)
    cpc_class_dict = collections.defaultdict(set)
    for pid, sc, cl in zip(df_cpc["patent_id"], df_cpc["cpc_subclass"], df_cpc["cpc_class"]):
        if pd.notna(sc):
            cpc_subclass_dict[pid].add(sc)
        if pd.notna(cl):
            cpc_class_dict[pid].add(cl)

    # 2. Approval time (patent_date - filing_date in days)
    logger.info("Computing grant pendency lag (approval_time)...")
    app_dates = dict(zip(df_app["patent_id"], df_app["filing_date"]))

    merged = df_patents.copy()
    merged["filing_date"] = [app_dates.get(pid, None) for pid in merged["patent_id"]]

    p_dates = pd.to_datetime(merged["patent_date"], errors="coerce")
    f_dates = pd.to_datetime(merged["filing_date"], errors="coerce")
    approval_days = (p_dates - f_dates).dt.days.fillna(0).clip(lower=0).astype(int)
    merged["approval_time"] = approval_days

    # 3. Claims & Independent claims from claims stats
    logger.info("Merging claim counts and computing independent claims...")
    clm_total_map = dict(zip(df_claims["patent_id"], df_claims["pat_clm_ct"]))
    clm_dep_map = dict(zip(df_claims["patent_id"], df_claims["pat_dep_clm_ct"]))

    total_claims = []
    indep_claims = []
    scope_ipc = []
    scope_uspc = []

    for pid in merged["patent_id"]:
        tot = clm_total_map.get(pid, 1)
        tot = 1 if (pd.isna(tot) or tot is None or tot < 1) else int(tot)
        dep = clm_dep_map.get(pid, 0)
        dep = 0 if (pd.isna(dep) or dep is None or dep < 0) else int(dep)
        indep = max(1, tot - dep)

        total_claims.append(tot)
        indep_claims.append(indep)
        scope_ipc.append(max(1, len(cpc_subclass_dict.get(pid, set()))))
        scope_uspc.append(max(1, len(cpc_class_dict.get(pid, set()))))

    merged["num_claims"] = total_claims
    merged["num_independent_claims"] = indep_claims
    merged["patent_scope_ipc"] = scope_ipc
    merged["patent_scope_uspc"] = scope_uspc

    logger.info("Commercialization and Defensiveness features computed.")
    return merged


# -----------------------------------------------------------------------------
# Phase 3: Compute Dimension 3 (Patent Family & Foreign Citations)
# -----------------------------------------------------------------------------

def compute_family_and_foreign_citations(
    df: pd.DataFrame,
    df_foreign: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("PHASE 3: Computing Patent Family & Foreign Citation Features")
    logger.info("=" * 70)

    # Clean foreign citations
    logger.info("Aggregating foreign countries and citation applications...")
    f_countries_map = collections.defaultdict(set)
    f_count_map = collections.defaultdict(int)
    f_npl_map = collections.defaultdict(int)

    for pid, ctry, cat in zip(
        df_foreign["patent_id"], df_foreign["citation_country"], df_foreign["citation_category"]
    ):
        if pd.isna(pid):
            continue
        f_count_map[pid] += 1
        if pd.notna(ctry):
            c_str = str(ctry).strip().upper()
            if len(c_str) == 2:
                f_countries_map[pid].add(c_str)
        if pd.notna(cat) and str(cat).strip().lower() == "cited by other":
            f_npl_map[pid] += 1

    family_countries = []
    family_apps = []
    major_market = []
    foreign_counts = []
    npl_foreigns = []

    for pid in df["patent_id"]:
        c_set = f_countries_map.get(pid, set())
        cnt = f_count_map.get(pid, 0)
        npl = f_npl_map.get(pid, 0)

        # Include US (since focal patent is a US grant)
        all_c = c_set | {"US"}
        has_ep = 1 if "EP" in c_set else 0
        has_jp = 1 if "JP" in c_set else 0
        mkt = round((1 + has_ep + has_jp) / 3.0, 4)

        family_countries.append(len(all_c))
        family_apps.append(cnt + 1)  # foreign priority/cites + 1 for US app
        major_market.append(mkt)
        foreign_counts.append(cnt)
        npl_foreigns.append(npl)

    merged = df.copy()
    merged["family_size_countries"] = family_countries
    merged["family_size_applications"] = family_apps
    merged["major_market_index"] = major_market
    merged["foreign_count"] = foreign_counts
    merged["npl_foreign"] = npl_foreigns

    logger.info("Patent Family features computed.")
    return merged


# -----------------------------------------------------------------------------
# Phase 4: Compute Dimension 1 (Business Strategy: Compatibility)
# -----------------------------------------------------------------------------

def compute_business_strategy_compatibility(
    df: pd.DataFrame,
    df_cpc: pd.DataFrame,
    events_txt_path: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("PHASE 4: Computing Business Strategy Compatibility (maint_compat_ipc & abandon_compat_ipc)")
    logger.info("=" * 70)

    # 1. Map patent_id to its 4-digit IPC codes (set of cpc_subclass)
    logger.info("Mapping patent_id to IPC (CPC subclass) sets...")
    pid_to_ipcs = collections.defaultdict(set)
    for pid, sc in zip(df_cpc["patent_id"], df_cpc["cpc_subclass"]):
        if pd.notna(sc):
            pid_to_ipcs[pid].add(str(sc).strip())

    # 2. Get maintenance status for all cohort patents
    # For 2011-2013, we have label_year12
    # For 2010 baseline patents, parse maintenance events from MaintFeeEvents_20261005.txt
    logger.info("Determining maintenance/abandonment status for 2010 baseline patents...")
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

    # Combine maintenance status for all cohort patents: patent_id -> 1 (maintained) or 0 (abandoned)
    all_status: Dict[str, int] = {}
    for pid, gy, lbl in zip(df["patent_id"], df["grant_year"], df["label_year12"]):
        if gy == "2010":
            if pid in p2010_status:
                all_status[pid] = p2010_status[pid]
        else:
            if pd.notna(lbl):
                all_status[pid] = int(lbl)

    # 3. For each company and year, precompute IPC frequency / weight vector for maintained (M) and abandoned (A) patents
    # Compatibility formula: (1/m) * sum_{i=1}^m (|X intersect M_i| / (sqrt(|X|) * sqrt(|M_i|)))
    # Notice: sum_i |X intersect M_i| / sqrt(|M_i|) = sum_{c in X} [ sum_{i: c in M_i} (1 / sqrt(|M_i|)) ]
    # Let W_M[c] = sum_{i in M, c in M_i} (1 / sqrt(|M_i|))
    # Then sum_i (|X intersect M_i| / sqrt(|M_i|)) = sum_{c in X} W_M[c] !
    logger.info("Precomputing company-year IPC profile vectors...")
    
    # Store: (company, year, 'M') -> (count m, dict: class c -> weight)
    # Store: (company, year, 'A') -> (count a, dict: class c -> weight)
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

        profile_vectors[(comp, yr, "M")] = (m_count, dict(w_m))
        profile_vectors[(comp, yr, "A")] = (a_count, dict(w_a))

    # 4. Compute compatibility for each focal patent against year t-1 profile
    logger.info("Computing maint_compat_ipc and abandon_compat_ipc for all focal patents...")
    maint_compat_list = []
    abandon_compat_list = []

    for pid, comp, gy_str in zip(df["patent_id"], df["f500_company_name"], df["grant_year"]):
        gy = int(gy_str)
        prev_yr = str(gy - 1)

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
    logger.info("Business strategy compatibility features computed.")
    return df


# -----------------------------------------------------------------------------
# Phase 5: Process US Citations (Backward & Forward 5-Year Features)
# -----------------------------------------------------------------------------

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


def process_us_citations_and_features(
    df: pd.DataFrame,
    df_us: pd.DataFrame,
    events_txt_path: Path,
    g_patent_path: Path,
    g_cpc_path: Path,
    g_assignee_path: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("PHASE 5: Computing Citation Velocities & Technology Type Dimensions")
    logger.info("=" * 70)

    cohort_pids = set(df["patent_id"])
    patent_date_map = dict(zip(df["patent_id"], df["patent_date"]))
    focal_assignee_map = dict(zip(df["patent_id"], df["f500_company_name"]))

    # 1. Separate Backward and Forward Citations
    logger.info("Separating backward and forward US citations...")
    df_us["patent_id"] = df_us["patent_id"].astype(str)
    df_us["citation_id"] = df_us["citation_id"].astype(str)

    bwd_df = df_us[df_us["patent_id"].isin(cohort_pids)].copy()
    fwd_df = df_us[df_us["citation_id"].isin(cohort_pids)].copy()
    logger.info(f"Retained {len(bwd_df):,} backward citations and {len(fwd_df):,} forward citations.")

    # 2. Precompute cited patent maintenance stages for maint_backward_citations
    # maint_backward_citations = (0*E1 + 1*E2 + 2*E3 + 3*M) / total_us_backward
    cited_us_pids = set(bwd_df["citation_id"].dropna().unique())
    logger.info(f"Scanning maintenance events for {len(cited_us_pids):,} unique cited US patents...")
    
    # Store: pid -> score in {0, 1, 2, 3}
    cited_maint_scores: Dict[str, int] = {}
    if events_txt_path.exists():
        t0 = time.time()
        stage1_codes = {"M1551", "M2551", "M3551", "M170", "M173", "M183", "F170", "F173", "F273"}
        stage2_codes = {"M1552", "M2552", "M3552", "M171", "M174", "M184", "F171", "F174", "F274"}
        stage3_codes = {"M1553", "M2553", "M3553", "M172", "M175", "M185", "F172", "F175", "F275"}

        # Track paid stages and expirations: pid -> (has_s1, has_s2, has_s3, is_expired)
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
                    cited_maint_scores[pid] = 0  # E1
                elif not s2:
                    cited_maint_scores[pid] = 1  # E2
                else:
                    cited_maint_scores[pid] = 2  # E3
            else:
                # Not expired; credit highest stage paid
                if s2:
                    cited_maint_scores[pid] = 2
                elif s1:
                    cited_maint_scores[pid] = 1
                else:
                    cited_maint_scores[pid] = 0
        logger.info(f"Classified {len(cited_maint_scores):,} cited patents in {time.time() - t0:.2f}s.")

    # 3. Stream g_patent to get grant dates for forward-citing patents
    citing_pids = set(fwd_df["patent_id"].dropna().unique())
    logger.info(f"Streaming g_patent to extract grant dates for {len(citing_pids):,} forward-citing patents...")
    citing_grant_dates: Dict[str, str] = {}
    
    stream, zf = resolve_file_stream(g_patent_path)
    try:
        reader = pd.read_csv(
            stream,
            sep="\t",
            usecols=["patent_id", "patent_date"],
            chunksize=500_000,
            dtype=str,
        )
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

    # 4. Stream g_cpc_current to get CPC subclasses for cited and citing patents (for Originality & Generality)
    needed_cpc_pids = (cited_us_pids | citing_pids) - cohort_pids
    logger.info(f"Streaming g_cpc_current for {len(needed_cpc_pids):,} external cited/citing patents...")
    ext_cpc_map: Dict[str, str] = {}  # pid -> first 4-digit cpc_subclass
    
    stream, zf = resolve_file_stream(g_cpc_path)
    try:
        reader = pd.read_csv(
            stream,
            sep="\t",
            usecols=["patent_id", "cpc_subclass"],
            chunksize=500_000,
            dtype=str,
        )
        for chunk in reader:
            sub = chunk[chunk["patent_id"].isin(needed_cpc_pids)]
            if len(sub) > 0:
                for pid, subclass in zip(sub["patent_id"], sub["cpc_subclass"]):
                    if pid not in ext_cpc_map and pd.notna(subclass):
                        ext_cpc_map[pid] = subclass
            if len(ext_cpc_map) >= len(needed_cpc_pids):
                break
    finally:
        if hasattr(stream, "close"):
            stream.close()
        if zf is not None:
            zf.close()
    logger.info(f"Mapped {len(ext_cpc_map):,} external patents to CPC subclasses.")

    # Also map cohort patents to their primary CPC subclass
    cpc_local = pq.read_table("data/interim/filtered_cpc.parquet", columns=["patent_id", "cpc_subclass"]).to_pandas()
    cpc_local_first = cpc_local.drop_duplicates(subset=["patent_id"]).set_index("patent_id")["cpc_subclass"].to_dict()

    def get_cpc_class(pid: str) -> Optional[str]:
        if pid in cpc_local_first:
            return cpc_local_first[pid]
        return ext_cpc_map.get(pid, None)

    # 5. Stream g_assignee_disambiguated to get company names for cited & citing patents (for Self-Citation Rates)
    needed_assignee_pids = (cited_us_pids | citing_pids) - cohort_pids
    logger.info(f"Streaming g_assignee_disambiguated for {len(needed_assignee_pids):,} external patents...")
    ext_assignee_map: Dict[str, str] = {}
    
    stream, zf = resolve_file_stream(g_assignee_path)
    try:
        reader = pd.read_csv(
            stream,
            sep="\t",
            usecols=["patent_id", "disambig_assignee_organization"],
            chunksize=500_000,
            dtype=str,
        )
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
    logger.info(f"Mapped {len(ext_assignee_map):,} external patents to assignees.")

    def get_assignee_name(pid: str) -> Optional[str]:
        if pid in focal_assignee_map:
            return focal_assignee_map[pid].lower().strip()
        return ext_assignee_map.get(pid, None)

    # 6. Backward Citation Features per Focal Patent
    logger.info("Computing backward citation features (counts, half-life, maint index, originality, self-citation)...")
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

            # Maintenance score
            maint_score_sum += cited_maint_scores.get(cited_id, 0)

            # Originality IPC
            c_class = get_cpc_class(cited_id)
            if c_class:
                cpc_counts[c_class] += 1

            # Self citation
            c_assignee = get_assignee_name(cited_id)
            if c_assignee and focal_assignee and (focal_assignee in c_assignee or c_assignee in focal_assignee):
                same_assignee_bwd += 1

        half_life = float(np.median(ages_years)) if ages_years else 0.0
        maint_idx = (maint_score_sum / n_us) if n_us > 0 else 0.0
        self_bwd_rate = (same_assignee_bwd / n_us) if n_us > 0 else 0.0

        tot_cpc = sum(cpc_counts.values())
        orig = (1.0 - sum((cnt / tot_cpc) ** 2 for cnt in cpc_counts.values())) if tot_cpc > 0 else 0.0

        bwd_features[focal_pid] = {
            "num_backward_citations_us": n_us,
            "cited_half_life": round(half_life, 2),
            "maint_backward_citations": round(maint_idx, 4),
            "originality_index_ipc": round(orig, 4),
            "backward_self_citation_rate": round(self_bwd_rate, 4),
        }

    # 7. Forward 5-Year Features per Focal Patent
    logger.info("Computing forward citation features (5y count, generality, self-citation)...")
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

    # 8. Merge Citation Features onto Cohort DataFrame
    logger.info("Merging citation features onto cohort DataFrame...")
    bwd_df_feat = pd.DataFrame.from_dict(bwd_features, orient="index").reset_index()
    bwd_df_feat.rename(columns={"index": "patent_id"}, inplace=True)

    fwd_df_feat = pd.DataFrame.from_dict(fwd_features, orient="index").reset_index()
    fwd_df_feat.rename(columns={"index": "patent_id"}, inplace=True)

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

    # Total backward citations = US + Foreign
    df["num_backward_citations"] = df["num_backward_citations_us"] + df["foreign_count"]
    # Science linkage index = npl_foreign
    df["science_linkage_index"] = df["npl_foreign"].fillna(0).astype(int)

    logger.info("Citation velocities and technology type features successfully computed.")
    return df


# -----------------------------------------------------------------------------
# Phase 6: Compute Cooperation & Sequential Innovation
# -----------------------------------------------------------------------------

def compute_cooperation_and_sequential_innovation(
    df: pd.DataFrame,
    df_us: pd.DataFrame,
    df_assignees: pd.DataFrame,
    interim_dir: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("PHASE 6: Computing Cross-State Cooperation & Sequential Innovation")
    logger.info("=" * 70)

    # 1. cross_state_cooperation from filtered_assignees.parquet (unique location_ids / assignees)
    assignees_raw_file = interim_dir / "filtered_assignees.parquet"
    if assignees_raw_file.exists():
        logger.info(f"Reading {assignees_raw_file} for location and cooperation counts...")
        df_asgn = pq.read_table(assignees_raw_file).to_pandas()
        loc_agg = df_asgn.groupby("patent_id").agg(
            cross_state_cooperation=("assignee_id", "nunique")
        ).reset_index()
    else:
        loc_agg = df_assignees.groupby("patent_id").agg(
            cross_state_cooperation=("assignee_id", "nunique")
        ).reset_index()

    df = pd.merge(df, loc_agg, on="patent_id", how="left")
    df["cross_state_cooperation"] = df["cross_state_cooperation"].fillna(1).clip(lower=1).astype(int)

    # 2. internal_seq_innovation (continuation, divisional, CIP)
    # Detected from citations categorized as "imported from a related application"
    logger.info("Detecting internal sequential innovation (continuation, divisional, CIP)...")
    cohort_pids = set(df["patent_id"])
    related_cites = df_us[
        df_us["citation_category"].str.lower().str.contains("related application", na=False)
    ]
    related_pids = (set(related_cites["patent_id"]).union(set(related_cites["citation_id"]))) & cohort_pids

    # Also check rule_47_flag from asset/g_application.tsv.zip
    g_app_path = Path("asset/g_application.tsv.zip")
    if g_app_path.exists():
        stream, zf = resolve_file_stream(g_app_path)
        try:
            reader = pd.read_csv(
                stream, sep="\t", usecols=["patent_id", "rule_47_flag"], chunksize=500_000, dtype=str
            )
            for chunk in reader:
                sub = chunk[(chunk["patent_id"].isin(cohort_pids)) & (chunk["rule_47_flag"] == "1")]
                if len(sub) > 0:
                    for pid in sub["patent_id"]:
                        related_pids.add(pid)
        finally:
            if hasattr(stream, "close"):
                stream.close()
            if zf is not None:
                zf.close()

    df["internal_seq_innovation"] = df["patent_id"].isin(related_pids).astype(int)
    logger.info(f"Identified {df['internal_seq_innovation'].sum():,} sequential innovation patents.")

    return df


# -----------------------------------------------------------------------------
# Phase 7: Assembly, Formatting, and Validation
# -----------------------------------------------------------------------------

def assemble_and_save_features(
    df: pd.DataFrame,
    output_path: Path,
    logger: logging.Logger,
) -> None:
    logger.info("=" * 70)
    logger.info("PHASE 7: Final Feature Assembly, Validation, and Storage")
    logger.info("=" * 70)

    # List of 23 Features across 7 Dimensions defined by Lin (2015)
    feature_columns = [
        # Dimension 1: Business Strategy
        "maint_compat_ipc",
        "abandon_compat_ipc",
        # Dimension 2: Commercialization
        "patent_scope_ipc",
        "patent_scope_uspc",
        # Dimension 3: Patent Family & Citations
        "family_size_countries",
        "family_size_applications",
        "major_market_index",
        "num_backward_citations",
        "num_backward_citations_us",
        "science_linkage_index",
        "num_forward_citations_5y",
        # Dimension 4: Patent Defensiveness
        "num_claims",
        "num_independent_claims",
        "approval_time",
        # Dimension 5: Technology Type
        "originality_index_ipc",
        "generality_index_ipc",
        "cited_half_life",
        "maint_backward_citations",
        "cross_state_cooperation",
        # Dimension 6: Future R&D
        "internal_seq_innovation",
        "forward_self_citation_rate_5y",
        "backward_self_citation_rate",
        # Dimension 7: Industry
        "industry",
    ]

    id_columns = [
        "patent_id",
        "grant_year",
        "f500_company_name",
        "is_baseline_2010",
        "label_year12",
    ]

    final_columns = id_columns + feature_columns
    df_out = df[final_columns].copy()

    # Types
    df_out["patent_id"] = df_out["patent_id"].astype("string")
    df_out["grant_year"] = df_out["grant_year"].astype("string")
    df_out["f500_company_name"] = df_out["f500_company_name"].astype("string")
    df_out["industry"] = df_out["industry"].astype("string")
    df_out["is_baseline_2010"] = df_out["is_baseline_2010"].astype("bool")
    df_out["label_year12"] = df_out["label_year12"].astype("Int64")

    # Write output Parquet
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrow_table = pa.Table.from_pandas(df_out, preserve_index=False)
    pq.write_table(arrow_table, output_path, compression="snappy")
    logger.info(f"Saved {len(df_out):,} rows to {output_path} ({output_path.stat().st_size / (1024**2):.2f} MB)")

    # Print Descriptive Statistics Table for the 23 Features
    logger.info("Generating feature summary statistics on evaluation sample (2011-2013)...")
    eval_df = df_out[~df_out["is_baseline_2010"]]

    stats_list = []
    numeric_feats = [col for col in feature_columns if col != "industry"]
    for feat in numeric_feats:
        s = eval_df[feat].dropna()
        stats_list.append({
            "feature": feat,
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "median": round(float(s.median()), 4),
            "max": round(float(s.max()), 4),
        })

    stats_df = pd.DataFrame(stats_list)

    print("\n" + "=" * 80)
    print("### LIN (2015) 23 FEATURES: DESCRIPTIVE STATISTICS (2011–2013 EVALUATION SAMPLE)")
    print("=" * 80)
    print(format_markdown_table(stats_df))
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Extract Lin (2015) 23 features across 7 dimensions")
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--asset-dir", type=Path, default=Path("asset"))
    parser.add_argument("--output-parquet", type=Path, default=Path("data/processed/lin_2015_features.parquet"))

    args = parser.parse_args()
    logger = setup_logger()
    t_start = time.time()

    # Paths
    events_txt = args.asset_dir / "MaintFeeEvents_20261005.txt"
    g_patent = args.asset_dir / "g_patent.tsv.zip"
    g_cpc = args.asset_dir / "g_cpc_current.tsv.zip"
    g_assignee = args.asset_dir / "g_assignee_disambiguated.tsv.zip"

    # Phase 1: Load cohort & relational data
    df_patents, df_assignees, df_app, df_cpc, df_claims, df_foreign, df_us = load_cohort_and_relational(
        args.interim_dir, logger
    )

    # Phase 2: Commercialization, Defensiveness, Industry
    df = compute_commercialization_and_defensiveness(
        df_patents, df_cpc, df_app, df_claims, logger
    )

    # Phase 3: Family & Citations
    df = compute_family_and_foreign_citations(df, df_foreign, logger)

    # Phase 4: Business Strategy Compatibility
    df = compute_business_strategy_compatibility(df, df_cpc, events_txt, logger)

    # Phase 5: US Citations & Technology Type
    df = process_us_citations_and_features(
        df, df_us, events_txt, g_patent, g_cpc, g_assignee, logger
    )

    # Phase 6: Cooperation & Sequential Innovation
    df = compute_cooperation_and_sequential_innovation(
        df, df_us, df_assignees, args.interim_dir, logger
    )

    # Phase 7: Assembly and Storage
    assemble_and_save_features(df, args.output_parquet, logger)

    elapsed = time.time() - t_start
    logger.info("-" * 60)
    logger.info(f"Feature engineering completed in {elapsed:.2f} seconds ({elapsed / 60:.2f} minutes).")
    logger.info("-" * 60 + "\n")


if __name__ == "__main__":
    main()
