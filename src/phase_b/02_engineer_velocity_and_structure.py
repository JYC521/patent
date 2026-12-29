#!/usr/bin/env python3
"""
src/phase_b/02_engineer_velocity_and_structure.py

Phase B - Step 2: Family B1 (Dynamic Citation Velocity) & Family B2 (Prosecution,
Continuation, & Claim Structure) Feature Engineering.

Enforces strict Stage 3 cutoff (event_date <= grant_date + 11.5 years = 4200 days)
on every dynamic feature and reuses Phase A's 27-code maintenance/reminder/expiration
blocklist from data/processed/phase_a/event_code_audit.csv.

Outputs:
  - data/processed/phase_b/phase_b_tabular_features.parquet
  - data/processed/phase_b/phase_b_b1_b2_stats.csv
"""

import argparse
import collections
import logging
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


CUTOFF_DAYS = 4200  # 11.5 * 365.25 = 4200.375 days (Stage 3 cutoff)
BIN1_DAYS = 1278    # 3.5 * 365.25
BIN2_DAYS = 2739    # 7.5 * 365.25

# Phase A blocklist regex & exact codes (never included in clean prosecution counts)
FLAGGED_CODE_REGEX = re.compile(
    r"^(M155\d*|M255\d*|M355\d*|R155\d*|R255\d*|F\d+|FPAY|EXP|REM|REIN|LAPS|MFEE|PMF|MPMF)"
)
FLAGGED_EXACT_CODES: Set[str] = {
    "REM.", "EXP.", "EXPX", "PMFP", "PMFG", "MPMFG", "PMFS", "MPMFS",
    "EABN", "IFEE", "VFEE", "REIN", "LAPS", "LAPSE",
}

APPEAL_CODES: Set[str] = {
    "N/AP", "AP.B", "APBR", "AP.C", "APWD", "APEA", "APAS", "MAPCR", "APCR",
    "APBI", "APBD", "APCP", "MAPCP", "MAPDR", "AP/A", "ARBP",
}
PG_PETITION_REEXAM_CODES: Set[str] = {
    "PET.", "PET2", "TRIALPET", "TRIALFWD", "TRIALDEN", "P026", "P028",
    "PTGR", "PTDE", "PTDI", "OPPT", "RXN.", "RXC.", "REX.",
}


def setup_logger() -> logging.Logger:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logger = logging.getLogger("02_engineer_velocity_and_structure")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def build_citing_assignee_map(
    citing_pids: Set[str],
    cohort_assignees: pd.DataFrame,
    asset_dir: Path,
    logger: logging.Logger,
) -> Dict[str, Tuple[str, str]]:
    """Maps citing patent_id -> (assignee_id, org_lower) using cohort cache + g_assignee_disambiguated."""
    cmap: Dict[str, Tuple[str, str]] = {}
    for pid, aid, fname in zip(
        cohort_assignees["patent_id"].astype(str),
        cohort_assignees["assignee_id"].fillna("").astype(str),
        cohort_assignees["f500_company_name"].fillna("").astype(str).str.lower().str.strip(),
    ):
        cmap[pid] = (aid, fname)

    needed = citing_pids - set(cmap.keys())
    g_asg_zip = asset_dir / "g_assignee_disambiguated.tsv.zip"
    if needed and g_asg_zip.exists():
        t0 = time.time()
        logger.info(f"Streaming {g_asg_zip.name} for {len(needed):,} external citing assignees...")
        with zipfile.ZipFile(g_asg_zip) as zf:
            inner = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")][0]
            with zf.open(inner) as f:
                reader = pd.read_csv(
                    f, sep="\t",
                    usecols=["patent_id", "assignee_id", "disambig_assignee_organization"],
                    chunksize=1_000_000, dtype=str,
                )
                for ch in reader:
                    sub = ch[ch["patent_id"].isin(needed)]
                    for pid, aid, org in zip(sub["patent_id"], sub["assignee_id"], sub["disambig_assignee_organization"]):
                        if pid not in cmap:
                            cmap[pid] = (str(aid or ""), str(org or "").lower().strip())
                    if len(cmap) >= len(citing_pids):
                        break
        logger.info(f"Resolved {len(cmap):,} citing patent assignees in {time.time() - t0:.1f}s.")
    return cmap


def engineer_family_b1(
    df_coh: pd.DataFrame,
    asset_dir: Path,
    interim_dir: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Computes Family B1: Dynamic Citation Trajectory, Velocity, Age Spread, Examiner Cites, and CPC Momentum."""
    logger.info("=" * 75)
    logger.info("FAMILY B1: Engineering Citation Velocity, Lag Spread & CPC Momentum")
    logger.info("=" * 75)

    coh_pids = set(df_coh["patent_id"])
    pdate_map = dict(zip(df_coh["patent_id"], pd.to_datetime(df_coh["patent_date"])))
    asg_map = dict(zip(df_coh["patent_id"], df_coh["assignee_id"].fillna("").astype(str)))
    f500_map = dict(zip(df_coh["patent_id"], df_coh["f500_company_name"].fillna("").astype(str).str.lower().str.strip()))

    cit = pd.read_parquet(interim_dir / "filtered_us_citations.parquet")
    cit["patent_id"] = cit["patent_id"].astype(str)
    cit["citation_patent_id"] = cit["citation_patent_id"].astype(str)

    citing_dates_df = pd.read_parquet(interim_dir / "filtered_citing_grant_dates.parquet")
    citing_date_map = dict(zip(citing_dates_df["patent_id"].astype(str), pd.to_datetime(citing_dates_df["citing_date"], errors="coerce")))
    for pid, dt in pdate_map.items():
        if pid not in citing_date_map:
            citing_date_map[pid] = dt

    # 1. Forward Citations (citation_patent_id in cohort, 0 <= diff_days <= 4200)
    fwd = cit[cit["citation_patent_id"].isin(coh_pids)][["patent_id", "citation_patent_id"]].copy()
    fwd.columns = ["citing_pid", "focal_pid"]
    fwd["focal_dt"] = fwd["focal_pid"].map(pdate_map)
    fwd["citing_dt"] = fwd["citing_pid"].map(citing_date_map)
    fwd["diff_days"] = (fwd["citing_dt"] - fwd["focal_dt"]).dt.days
    fwd = fwd[(fwd["diff_days"] >= 0) & (fwd["diff_days"] <= CUTOFF_DAYS)].copy()

    # Self vs external velocity
    coh_asg = pd.read_parquet(interim_dir / "cohort_patent_assignees.parquet")
    citing_asg_map = build_citing_assignee_map(set(fwd["citing_pid"]), coh_asg, asset_dir, logger)

    fwd_by_focal: Dict[str, List[Tuple[int, str]]] = collections.defaultdict(list)
    for fpid, cpid, dd in zip(fwd["focal_pid"], fwd["citing_pid"], fwd["diff_days"].astype(int)):
        fwd_by_focal[fpid].append((dd, cpid))

    b1_fwd_rows = []
    for pid in df_coh["patent_id"]:
        events = fwd_by_focal.get(pid, [])
        if not events:
            b1_fwd_rows.append({
                "patent_id": pid,
                "fwd_cite_0_3_5y": 0,
                "fwd_cite_3_5_7_5y": 0,
                "fwd_cite_7_5_11_5y": 0,
                "fwd_cite_total_11_5y": 0,
                "fwd_cite_late_share": 0.0,
                "fwd_cite_accel_ratio": 1.0,
                "fwd_cite_slope": 0.0,
                "fwd_cite_annual_slope": 0.0,
                "has_fwd_cite_11_5y": 0,
                "fwd_cite_time_to_first_days": float(CUTOFF_DAYS + 1),
                "fwd_cite_lag_median": 0.0,
                "fwd_cite_lag_std": 0.0,
                "fwd_self_cite_7_5_11_5y": 0,
                "fwd_ext_cite_7_5_11_5y": 0,
            })
            continue

        days_arr = np.array([e[0] for e in events], dtype=np.float64)
        b1 = int((days_arr <= BIN1_DAYS).sum())
        b2 = int(((days_arr > BIN1_DAYS) & (days_arr <= BIN2_DAYS)).sum())
        b3 = int((days_arr > BIN2_DAYS).sum())
        tot = b1 + b2 + b3

        # Annual bins y1..y11 OLS slope
        yr_bins = np.clip((days_arr / 365.25).astype(int), 0, 10)
        yr_counts = np.bincount(yr_bins, minlength=11).astype(np.float64)
        x_yr = np.arange(11, dtype=np.float64) - 5.0
        annual_slope = float((x_yr * yr_counts).sum() / (x_yr ** 2).sum())

        focal_aid = asg_map[pid]
        focal_fn = f500_map[pid]
        self_late = 0
        ext_late = 0
        for dd, cpid in events:
            if dd > BIN2_DAYS:
                caid, corg = citing_asg_map.get(cpid, ("", ""))
                is_self = (focal_aid != "" and caid == focal_aid) or (
                    focal_fn != "" and corg != "" and (focal_fn in corg or corg in focal_fn)
                )
                if is_self:
                    self_late += 1
                else:
                    ext_late += 1

        b1_fwd_rows.append({
            "patent_id": pid,
            "fwd_cite_0_3_5y": b1,
            "fwd_cite_3_5_7_5y": b2,
            "fwd_cite_7_5_11_5y": b3,
            "fwd_cite_total_11_5y": tot,
            "fwd_cite_late_share": float(b3 / (tot + 1.0)),
            "fwd_cite_accel_ratio": float((b3 + 0.5) / (b1 + 0.5)),
            "fwd_cite_slope": float((b3 - b1) / 2.0),
            "fwd_cite_annual_slope": annual_slope,
            "has_fwd_cite_11_5y": 1,
            "fwd_cite_time_to_first_days": float(days_arr.min()),
            "fwd_cite_lag_median": float(np.median(days_arr)),
            "fwd_cite_lag_std": float(np.std(days_arr)) if tot >= 2 else 0.0,
            "fwd_self_cite_7_5_11_5y": self_late,
            "fwd_ext_cite_7_5_11_5y": ext_late,
        })

    df_b1 = pd.DataFrame(b1_fwd_rows)
    logger.info(f"Computed forward citation velocity for {len(df_b1):,} patents.")

    # 2. CPC Technology-Level Momentum (leave-one-out 4-digit CPC growth Years 0-3.5 -> 7.5-11.5, zero labels)
    cpc = pd.read_parquet(interim_dir / "filtered_cpc.parquet")[["patent_id", "cpc_subclass"]].dropna()
    cpc["patent_id"] = cpc["patent_id"].astype(str)
    cpc_m = cpc.merge(df_b1[["patent_id", "fwd_cite_0_3_5y", "fwd_cite_7_5_11_5y"]], on="patent_id", how="inner")
    cpc_tot = cpc_m.groupby("cpc_subclass")[["fwd_cite_0_3_5y", "fwd_cite_7_5_11_5y"]].sum().to_dict(orient="index")

    pid_cpcs = cpc.groupby("patent_id")["cpc_subclass"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    early_map = dict(zip(df_b1["patent_id"], df_b1["fwd_cite_0_3_5y"]))
    late_map = dict(zip(df_b1["patent_id"], df_b1["fwd_cite_7_5_11_5y"]))

    cpc_mom = []
    for pid in df_b1["patent_id"]:
        sub_list = pid_cpcs.get(pid, [])
        if not sub_list:
            cpc_mom.append(0.0)
            continue
        vals = []
        s_e = early_map[pid]
        s_l = late_map[pid]
        for sub in sub_list:
            st = cpc_tot.get(sub)
            if st is None:
                continue
            e_loo = max(0.0, st["fwd_cite_0_3_5y"] - s_e)
            l_loo = max(0.0, st["fwd_cite_7_5_11_5y"] - s_l)
            vals.append((l_loo + 1.0) / (e_loo + 1.0) - 1.0)
        cpc_mom.append(float(np.mean(vals)) if vals else 0.0)
    df_b1["cpc4_cite_momentum"] = cpc_mom

    # 3. Backward Citation Age Spread & Examiner vs. Applicant Citations
    bwd = cit[cit["patent_id"].isin(coh_pids)][["patent_id", "citation_date", "citation_category"]].copy()
    bwd["focal_dt"] = bwd["patent_id"].map(pdate_map)
    bwd["cited_dt"] = pd.to_datetime(bwd["citation_date"], errors="coerce")
    bwd["age_days"] = (bwd["focal_dt"] - bwd["cited_dt"]).dt.days
    bwd["cat_low"] = bwd["citation_category"].fillna("").astype(str).str.lower()

    bwd_ages: Dict[str, List[float]] = collections.defaultdict(list)
    bwd_cats: Dict[str, List[int]] = collections.defaultdict(lambda: [0, 0, 0])  # [exam, app, other]
    for pid, age, cat in zip(bwd["patent_id"], bwd["age_days"], bwd["cat_low"]):
        if pd.notna(age) and age >= 0:
            bwd_ages[pid].append(float(age))
        if "examiner" in cat:
            bwd_cats[pid][0] += 1
        elif "applicant" in cat:
            bwd_cats[pid][1] += 1
        else:
            bwd_cats[pid][2] += 1

    bwd_rows = []
    for pid in df_coh["patent_id"]:
        ages = bwd_ages.get(pid, [])
        if ages:
            arr = np.array(ages, dtype=np.float64)
            p25 = float(np.percentile(arr, 25))
            p75 = float(np.percentile(arr, 75))
            iqr = p75 - p25
        else:
            p25, p75, iqr = 0.0, 0.0, 0.0
        ex_c, ap_c, ot_c = bwd_cats[pid]
        tot_c = ex_c + ap_c + ot_c
        bwd_rows.append({
            "patent_id": pid,
            "bwd_age_p25_days": p25,
            "bwd_age_p75_days": p75,
            "bwd_age_iqr_days": iqr,
            "bwd_examiner_cite_count": ex_c,
            "bwd_applicant_cite_count": ap_c,
            "bwd_examiner_cite_share": float(ex_c / (tot_c + 1e-6)),
        })
    df_bwd = pd.DataFrame(bwd_rows)
    df_b1 = df_b1.merge(df_bwd, on="patent_id", how="left")
    logger.info("Completed Family B1 feature engineering.")
    return df_b1


def engineer_family_b2(
    df_coh: pd.DataFrame,
    asset_dir: Path,
    interim_dir: Path,
    phase_a_dir: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Computes Family B2: Clean Prosecution, Continuation/Family Evolution, Claim Structure, Firm Intensity."""
    logger.info("=" * 75)
    logger.info("FAMILY B2: Engineering Prosecution, Continuity & Claim Structure")
    logger.info("=" * 75)

    # 1. Clean prosecution & post-grant activity using Phase A blocklist
    audit_csv = phase_a_dir / "event_code_audit.csv"
    blocked_codes: Set[str] = set(FLAGGED_EXACT_CODES)
    if audit_csv.exists():
        aud = pd.read_csv(audit_csv)
        for c in aud.loc[aud["flagged_leakage"].astype(bool), "event_code"].astype(str):
            blocked_codes.add(c.strip().upper())

    with zipfile.ZipFile(asset_dir / "event_codes.csv.zip") as zf:
        with zf.open(zf.namelist()[0]) as f:
            ec_df = pd.read_csv(f, dtype=str)
    ec_map = dict(zip(ec_df["event_cd"].fillna("").str.strip().str.upper(), ec_df["event_desc"].fillna("").str.strip()))

    tx = pd.read_parquet(interim_dir / "filtered_transactions.parquet")
    tx["application_number"] = tx["application_number"].astype(str).str.strip()
    tx["code_upper"] = tx["event_code"].fillna("").str.strip().str.upper()
    tx["rdate"] = pd.to_datetime(tx["recorded_date"], errors="coerce")

    for code in tx["code_upper"].unique():
        desc = ec_map.get(code, "")
        if FLAGGED_CODE_REGEX.match(code) or any(
            k in desc.lower() for k in ["maintenance fee", "surcharge", "late payment", "reminder mailed", "expire patent", "reinstate", "lapse", "express abandonment"]
        ):
            blocked_codes.add(code)

    logger.info(f"Reusing Phase A blocklist: excluding {len(blocked_codes)} maintenance/fee/reminder/expiration codes.")
    tx_clean = tx[(~tx["code_upper"].isin(blocked_codes)) & tx["rdate"].notna()].copy()

    app = pd.read_parquet(interim_dir / "filtered_cohort_app_numbers.parquet")[["patent_id", "application_number"]].copy()
    app["patent_id"] = app["patent_id"].astype(str)
    app["application_number"] = app["application_number"].astype(str).str.strip()

    meta = df_coh[["patent_id", "patent_date"]].merge(app, on="patent_id", how="inner")
    meta["patent_dt"] = pd.to_datetime(meta["patent_date"])
    meta["cutoff_dt"] = meta["patent_dt"] + pd.to_timedelta(CUTOFF_DAYS, unit="D")

    tx_m = tx_clean.merge(meta[["application_number", "patent_id", "patent_dt", "cutoff_dt"]], on="application_number", how="inner")
    tx_m = tx_m[tx_m["rdate"] <= tx_m["cutoff_dt"]].copy()
    tx_m["is_post"] = (tx_m["rdate"] > tx_m["patent_dt"]).astype(int)

    # Identify appeal / final rejection / RCE+OA / post-grant petition+reexam
    tx_m["is_appeal"] = tx_m["code_upper"].isin(APPEAL_CODES).astype(int)
    tx_m["is_ctfr"] = (tx_m["code_upper"] == "CTFR").astype(int)
    tx_m["is_rce_oa"] = tx_m["code_upper"].isin({"CTNF", "RCEX"}).astype(int)
    tx_m["is_pg_pet"] = ((tx_m["is_post"] == 1) & tx_m["code_upper"].isin(PG_PETITION_REEXAM_CODES)).astype(int)

    tx_agg = tx_m.groupby("patent_id").agg(
        clean_tx_count_pre_grant=("is_post", lambda s: int((s == 0).sum())),
        clean_tx_count_post_grant_11_5y=("is_post", "sum"),
        clean_appeals_count=("is_appeal", "sum"),
        clean_final_rejections_count=("is_ctfr", "sum"),
        clean_rce_or_oa_count=("is_rce_oa", "sum"),
        clean_post_grant_petition_or_reexam_count=("is_pg_pet", "sum"),
    ).reset_index()
    tx_agg["has_post_grant_clean_tx"] = (tx_agg["clean_tx_count_post_grant_11_5y"] > 0).astype(int)

    df_b2 = df_coh[["patent_id"]].merge(tx_agg, on="patent_id", how="left")
    for c in [
        "clean_tx_count_pre_grant", "clean_tx_count_post_grant_11_5y",
        "has_post_grant_clean_tx", "clean_appeals_count",
        "clean_final_rejections_count", "clean_rce_or_oa_count",
        "clean_post_grant_petition_or_reexam_count",
    ]:
        df_b2[c] = df_b2[c].fillna(0).astype(int)

    # 2. Continuation / Family Evolution (BigQuery fam_us_apps_fil_* & rel_app_text)
    bq_path = asset_dir / "patent_bigquery_lai_features.csv"
    if bq_path.exists():
        bq = pd.read_csv(
            bq_path,
            usecols=[
                "patent_id", "inventor_team_size", "inventor_harmonized_count",
                "fam_us_apps_fil_0y", "fam_us_apps_fil_2y", "fam_us_apps_fil_5y",
                "fam_us_grants_0y", "fam_us_grants_5y",
            ],
        )
        bq["patent_id"] = bq["patent_id"].astype(str)
        bq["fam_post_filing_us_apps_5y"] = (bq["fam_us_apps_fil_5y"] - bq["fam_us_apps_fil_0y"]).clip(lower=0)
        bq["fam_post_filing_us_grants_5y"] = (bq["fam_us_grants_5y"] - bq["fam_us_grants_0y"]).clip(lower=0)
        df_b2 = df_b2.merge(
            bq[[
                "patent_id", "inventor_team_size", "fam_us_apps_fil_0y",
                "fam_post_filing_us_apps_5y", "fam_post_filing_us_grants_5y",
            ]],
            on="patent_id", how="left",
        )
        logger.info("Joined BigQuery post-filing continuation/family growth & inventor_team_size (eval cohort 100%).")

    rel = pd.read_parquet(interim_dir / "filtered_rel_app_text.parquet")
    rel["patent_id"] = rel["patent_id"].astype(str)
    rel_agg = rel.groupby("patent_id")["rel_app_text"].apply(lambda s: " ".join(s.astype(str))).reset_index()
    txt_low = rel_agg["rel_app_text"].str.lower()
    rel_agg["is_continuation_text"] = txt_low.str.contains(r"\bcontinuation\b", regex=True).astype(int)
    rel_agg["is_divisional_text"] = txt_low.str.contains(r"\bdivisional\b|\bdivision of\b", regex=True).astype(int)
    rel_agg["is_cip_text"] = txt_low.str.contains(r"continuation-in-part", regex=True).astype(int)
    df_b2 = df_b2.merge(
        rel_agg[["patent_id", "is_continuation_text", "is_divisional_text", "is_cip_text"]],
        on="patent_id", how="left",
    )
    for c in ["is_continuation_text", "is_divisional_text", "is_cip_text"]:
        df_b2[c] = df_b2[c].fillna(0).astype(int)

    # 3. Claim Structure (streaming filtered_patent_claims.parquet row groups)
    t0 = time.time()
    claims_path = interim_dir / "filtered_patent_claims.parquet"
    pf = pq.ParquetFile(claims_path)
    claim_stats: Dict[str, List[float]] = {}
    # Accumulate per patent: indep_cnt, dep_cnt, first_ind_no, first_words, sum_ind_words, list of word counts
    ind_cnt = collections.defaultdict(int)
    dep_cnt = collections.defaultdict(int)
    first_cno = {}
    first_words = {}
    ind_words = collections.defaultdict(list)
    all_words = collections.defaultdict(list)

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["patent_id", "claim_no", "ind_flg", "claim_txt"]).to_pandas()
        tbl["patent_id"] = tbl["patent_id"].astype(str)
        tbl["wcount"] = tbl["claim_txt"].fillna("").str.split().str.len()
        for pid, cno, iflg, wc in zip(tbl["patent_id"], tbl["claim_no"], tbl["ind_flg"], tbl["wcount"]):
            all_words[pid].append(float(wc))
            if iflg == 1:
                ind_cnt[pid] += 1
                ind_words[pid].append(float(wc))
                if pid not in first_cno or cno < first_cno[pid]:
                    first_cno[pid] = cno
                    first_words[pid] = float(wc)
            else:
                dep_cnt[pid] += 1

    claim_rows = []
    for pid in df_coh["patent_id"]:
        ic = ind_cnt.get(pid, 0)
        dc = dep_cnt.get(pid, 0)
        aw = all_words.get(pid, [])
        iw = ind_words.get(pid, [])
        tot_cl = ic + dc
        claim_rows.append({
            "patent_id": pid,
            "num_dependent_claims": dc,
            "indep_claim_share": float(ic / (tot_cl + 1e-6)) if tot_cl > 0 else np.nan,
            "first_claim_word_count": float(first_words.get(pid, np.nan)),
            "indep_claim_mean_words": float(np.mean(iw)) if iw else np.nan,
            "claim_word_count_std": float(np.std(aw)) if len(aw) >= 2 else (0.0 if len(aw) == 1 else np.nan),
            "claim_word_count_max": float(np.max(aw)) if aw else np.nan,
            "dep_to_indep_ratio": float(dc / (ic + 1e-6)) if tot_cl > 0 else np.nan,
        })
    df_clm = pd.DataFrame(claim_rows)
    df_b2 = df_b2.merge(df_clm, on="patent_id", how="left")
    logger.info(f"Computed claim structure for {len(df_clm):,} patents in {time.time() - t0:.1f}s.")

    # 4. Temporal Firm Portfolio Intensity (corporate-only, zero label use)
    firm_yr = (
        df_coh.groupby(["assignee_id", "grant_year"])["patent_id"]
        .count()
        .reset_index()
        .rename(columns={"patent_id": "assignee_cohort_patent_count"})
    )
    df_firm = df_coh[["patent_id", "assignee_id", "grant_year", "patent_date"]].merge(
        firm_yr, on=["assignee_id", "grant_year"], how="left"
    )
    # Cumulative prior cohort patents strictly < focal_grant_date (note 2010 boundary)
    df_firm["patent_dt"] = pd.to_datetime(df_firm["patent_date"])
    df_firm = df_firm.sort_values(["assignee_id", "patent_dt", "patent_id"]).reset_index(drop=True)
    df_firm["assignee_cum_patents_prior"] = df_firm.groupby("assignee_id").cumcount()
    df_b2 = df_b2.merge(
        df_firm[["patent_id", "assignee_cohort_patent_count", "assignee_cum_patents_prior"]],
        on="patent_id", how="left",
    )
    logger.info("Completed Family B2 feature engineering.")
    return df_b2


def main():
    parser = argparse.ArgumentParser(description="Phase B Step 2: Engineer B1 velocity and B2 structure features.")
    parser.add_argument("--asset-dir", type=Path, default=Path("asset"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--phase-a-dir", type=Path, default=Path("data/processed/phase_a"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/phase_b"))
    args = parser.parse_args()

    logger = setup_logger()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df_coh = pd.read_parquet(args.interim_dir / "cohort_patents.parquet")
    df_coh["patent_id"] = df_coh["patent_id"].astype(str)
    logger.info(f"Loaded cohort_patents.parquet: {len(df_coh):,} patents")

    df_b1 = engineer_family_b1(df_coh, args.asset_dir, args.interim_dir, logger)
    df_b2 = engineer_family_b2(df_coh, args.asset_dir, args.interim_dir, args.phase_a_dir, logger)

    df_out = df_coh[["patent_id", "grant_year", "is_baseline_2010", "label_year12"]].merge(
        df_b1, on="patent_id", how="left"
    ).merge(
        df_b2, on="patent_id", how="left"
    )

    out_parquet = args.out_dir / "phase_b_tabular_features.parquet"
    pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), out_parquet, compression="snappy")
    logger.info(f"Saved Phase B B1+B2 features to {out_parquet}: shape={df_out.shape}")

    # Descriptive stats & correlation with Y3 on evaluation cohort (2011-2013)
    eval_df = df_out[~df_out["is_baseline_2010"]].copy()
    y3 = eval_df["label_year12"].astype(float)
    meta_cols = {"patent_id", "grant_year", "is_baseline_2010", "label_year12"}
    feat_cols = [c for c in df_out.columns if c not in meta_cols]

    stats_rows = []
    for col in feat_cols:
        s = eval_df[col].astype(float)
        corr = float(s.corr(y3)) if s.std() > 0 else 0.0
        stats_rows.append({
            "feature": col,
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "max": float(s.max()),
            "missing_pct": float(s.isna().mean() * 100.0),
            "corr_with_Y3": corr,
        })
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(args.out_dir / "phase_b_b1_b2_stats.csv", index=False)

    print("\n" + "=" * 96)
    print("FAMILY B1 & B2 DESCRIPTIVE STATS + CORRELATION WITH Y3 (EVAL COHORT 2011-2013, N=40,381)")
    print("=" * 96)
    print(stats_df.to_string(index=False))


if __name__ == "__main__":
    main()
