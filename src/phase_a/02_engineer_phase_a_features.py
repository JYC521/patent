#!/usr/bin/env python3
"""
src/phase_a/02_engineer_phase_a_features.py

Phase A - Step 2: Feature Engineering, Deduplication & Transferability Registry
1. Loads data/processed/lin_plus_lai_features.parquet (without modifying it).
2. Computes clean `lai_log_duration_clean` (earliest to latest non-maintenance,
   non-expiration, non-reinstatement, non-reminder event <= grant_date + 11.5 years).
   Keeps raw `lai_log_duration` flagged as `legacy_raw` for controlled ablation.
3. Engineers orthogonal difference/ratio features from correlated pairs:
   - compat_diff = maint_compat_ipc - abandon_compat_ipc
   - compat_ratio = maint_compat_ipc / (abandon_compat_ipc + 1e-6)
   - post_grant_log_duration_clean = clip(lai_log_duration_clean - log1p(approval_time), 0)
   - avg_words_per_claim = lai_claim_length / (num_claims + 1e-6)
   - num_backward_citations_foreign = clip(num_backward_citations - num_backward_citations_us, 0)
4. Builds data/processed/phase_a/patent_source_groups.parquet containing:
   patent_id, assignee_id, f500_company_name, ipc3_list, cpc3_list, cpc4_list, grant_year
   for Lin (2015) Catalog Integration and Inductive Hierarchical Target Encoding.
5. Outputs:
   - data/processed/phase_a/lin_plus_lai_phase_a_features.parquet
   - data/processed/phase_a/patent_source_groups.parquet
   - data/processed/phase_a/feature_metadata_registry.csv
   - data/processed/phase_a/phase_a_correlation_pairs.csv
"""

import argparse
import logging
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


FLAGGED_CODE_REGEX = re.compile(
    r"^(M155\d*|M255\d*|M355\d*|R155\d*|R255\d*|F\d+|FPAY|EXP|REM|REIN|LAPS|MFEE|PMF|MPMF)"
)
FLAGGED_EXACT_CODES: Set[str] = {
    "REM.", "EXP.", "EXPX", "PMFP", "PMFG", "MPMFG", "PMFS", "MPMFS",
    "EABN", "IFEE", "VFEE", "REIN", "LAPS", "LAPSE",
}
KEYWORD_PATTERN = re.compile(
    r"maintenance fee|surcharge|late payment|reminder mailed|expire patent|"
    r"reinstate|lapse|express abandonment|refund.*maintenance",
    re.IGNORECASE,
)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("02_engineer_phase_a_features")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def compute_clean_log_duration(
    df: pd.DataFrame, asset_dir: Path, interim_dir: Path, logger: logging.Logger
) -> pd.Series:
    """Computes lai_log_duration_clean across all cohort patents (<= grant + 11.5 years)."""
    with zipfile.ZipFile(asset_dir / "event_codes.csv.zip") as zf:
        with zf.open(zf.namelist()[0]) as f:
            ec_df = pd.read_csv(f, dtype=str)
    ec_map = dict(
        zip(
            ec_df["event_cd"].fillna("").str.strip().str.upper(),
            ec_df["event_desc"].fillna("").str.strip(),
        )
    )

    coh = pd.read_parquet(interim_dir / "cohort_patents.parquet")[["patent_id", "patent_date"]].copy()
    coh["patent_id"] = coh["patent_id"].astype(str)
    app = pd.read_parquet(interim_dir / "filtered_cohort_app_numbers.parquet")[
        ["patent_id", "application_number"]
    ].copy()
    app["patent_id"] = app["patent_id"].astype(str)
    app["application_number"] = app["application_number"].astype(str).str.strip()

    tx = pd.read_parquet(interim_dir / "filtered_transactions.parquet")
    tx["application_number"] = tx["application_number"].astype(str).str.strip()
    tx["code_upper"] = tx["event_code"].fillna("").str.strip().str.upper()
    tx["rdate"] = pd.to_datetime(tx["recorded_date"], errors="coerce")

    flagged_codes = set()
    for code in tx["code_upper"].unique():
        desc = ec_map.get(code, "")
        if code in FLAGGED_EXACT_CODES or FLAGGED_CODE_REGEX.match(code) or (desc and KEYWORD_PATTERN.search(desc)):
            flagged_codes.add(code)

    logger.info(f"Excluding {len(flagged_codes)} flagged post-grant maintenance/fee/reminder/expiration codes.")
    tx_clean = tx[(~tx["code_upper"].isin(flagged_codes)) & tx["rdate"].notna()].copy()

    meta = coh.merge(app, on="patent_id", how="inner")
    meta["cutoff"] = pd.to_datetime(meta["patent_date"]) + pd.to_timedelta(int(round(11.5 * 365.25)), unit="D")

    tx_m = tx_clean.merge(meta[["application_number", "patent_id", "cutoff"]], on="application_number", how="inner")
    tx_m = tx_m[tx_m["rdate"] <= tx_m["cutoff"]]

    agg = tx_m.groupby("patent_id")["rdate"].agg(["min", "max"]).reset_index()
    agg["dur_days"] = (agg["max"] - agg["min"]).dt.days.clip(lower=0)
    agg["lai_log_duration_clean"] = np.log1p(agg["dur_days"])

    merged = df[["patent_id"]].merge(agg[["patent_id", "lai_log_duration_clean"]], on="patent_id", how="left")
    n_missing = int(merged["lai_log_duration_clean"].isna().sum())
    logger.info(
        f"Computed lai_log_duration_clean for {len(merged) - n_missing:,} / {len(merged):,} patents "
        f"(missing={n_missing}; left as NaN for training-fold median imputation)."
    )
    return merged["lai_log_duration_clean"]


def build_source_groups(interim_dir: Path, out_dir: Path, logger: logging.Logger) -> pd.DataFrame:
    """
    Builds patent_source_groups.parquet containing assignee_id, f500_company_name,
    3-digit IPC/CPC lists (`cpc_class`), and 4-digit CPC subclass lists (`cpc_subclass`).
    """
    coh = pd.read_parquet(interim_dir / "cohort_patents.parquet")[
        ["patent_id", "grant_year", "assignee_id", "f500_company_name"]
    ].copy()
    coh["patent_id"] = coh["patent_id"].astype(str)
    coh["assignee_id"] = coh["assignee_id"].fillna("UNKNOWN").astype(str)
    coh["f500_company_name"] = coh["f500_company_name"].fillna("UNKNOWN").astype(str)

    cpc = pd.read_parquet(interim_dir / "filtered_cpc.parquet")[
        ["patent_id", "cpc_class", "cpc_subclass"]
    ].copy()
    cpc["patent_id"] = cpc["patent_id"].astype(str)

    # Note: 3-char CPC class (e.g. G06, H04, A61) corresponds directly to 3-char IPC class prefix;
    # no separate g_ipc_at_issue table exists in asset/.
    cpc3_map = (
        cpc.dropna(subset=["cpc_class"])
        .groupby("patent_id")["cpc_class"]
        .apply(lambda s: sorted(set(s.astype(str))))
        .to_dict()
    )
    cpc4_map = (
        cpc.dropna(subset=["cpc_subclass"])
        .groupby("patent_id")["cpc_subclass"]
        .apply(lambda s: sorted(set(s.astype(str))))
        .to_dict()
    )

    coh["ipc3_list"] = coh["patent_id"].map(lambda pid: cpc3_map.get(pid, ["UNKNOWN"]))
    coh["cpc3_list"] = coh["ipc3_list"]
    coh["cpc4_list"] = coh["patent_id"].map(lambda pid: cpc4_map.get(pid, ["UNKNOWN"]))

    out_path = out_dir / "patent_source_groups.parquet"
    pq.write_table(pa.Table.from_pandas(coh, preserve_index=False), out_path, compression="snappy")
    logger.info(
        f"Saved patent_source_groups.parquet ({len(coh):,} rows, "
        f"{coh['assignee_id'].nunique()} assignees, "
        f"{len({c for lst in coh['ipc3_list'] for c in lst})} unique 3-digit classes) to {out_path}"
    )
    return coh


def build_feature_metadata_registry(out_dir: Path, logger: logging.Logger) -> pd.DataFrame:
    """Creates comprehensive metadata & transferability registry for all features."""
    # Tuple format: (feature, source, dimension, data_type, dynamic_at_stage3, transferability, rationale)
    rows = [
        # Lin (2015) 23 features
        ("maint_compat_ipc", "Lin_2015", "Business Strategy", "float", False, "corporate-only",
         "Cosine similarity to firm's t-1 maintained portfolio; relies on corporate commercialization/portfolio pruning strategy."),
        ("abandon_compat_ipc", "Lin_2015", "Business Strategy", "float", False, "corporate-only",
         "Cosine similarity to firm's t-1 abandoned portfolio; corporate strategic pruning signal differs for university licensing."),
        ("patent_scope_ipc", "Lin_2015", "Commercialization", "int", False, "portable",
         "Count of unique 4-digit CPC subclasses on patent; universal technological breadth indicator."),
        ("patent_scope_uspc", "Lin_2015", "Commercialization", "int", False, "portable",
         "Count of unique 3-digit CPC classes on patent; universal technological breadth indicator."),
        ("family_size_countries", "Lin_2015", "Patent Family", "int", False, "portable",
         "Number of distinct jurisdictions in DOCDB family; transferable though universities may file narrower geography."),
        ("family_size_applications", "Lin_2015", "Patent Family", "int", False, "portable",
         "Total related applications in global patent family; universal protection footprint indicator."),
        ("major_market_index", "Lin_2015", "Patent Family", "float", False, "portable",
         "Triadic coverage across USPTO/EPO/JPO; universal global market value proxy."),
        ("num_backward_citations", "Lin_2015", "Citations", "int", False, "portable",
         "Total backward citations (US + Foreign); universal prior-art reliance metric."),
        ("num_backward_citations_us", "Lin_2015", "Citations", "int", False, "portable",
         "Count of US backward citations; universal prior-art metric (r=0.977 with total backward citations)."),
        ("science_linkage_index", "Lin_2015", "Citations", "int", False, "portable",
         "Count of non-patent literature (NPL) citations; highly portable (often even stronger for academic patents)."),
        ("num_forward_citations_5y", "Lin_2015", "Citations", "int", True, "portable",
         "Forward citations received within 5 years of grant; universal technological impact indicator."),
        ("num_claims", "Lin_2015", "Defensiveness", "int", False, "portable",
         "Total claim count; universal legal scope/defensiveness indicator."),
        ("num_independent_claims", "Lin_2015", "Defensiveness", "int", False, "portable",
         "Independent claim count; universal legal breadth indicator."),
        ("approval_time", "Lin_2015", "Defensiveness", "int", False, "portable",
         "Grant pendency in days (patent_date - filing_date); universal examination complexity indicator."),
        ("originality_index_ipc", "Lin_2015", "Technology Type", "float", False, "portable",
         "LEGACY DUPLICATE (r=0.99999989 with lai_originality_cpc): accidentally computed from cpc_subclass; dropped in deduplicated set."),
        ("generality_index_ipc", "Lin_2015", "Technology Type", "float", True, "portable",
         "5-year forward citation HHI dispersion across CPC subclasses; universal generality metric."),
        ("cited_half_life", "Lin_2015", "Technology Type", "float", False, "portable",
         "LEGACY DUPLICATE (r=0.99999969 with lai_tech_cycle_time): median backward citation age in years; dropped in deduplicated set."),
        ("maint_backward_citations", "Lin_2015", "Technology Type", "float", False, "portable",
         "Weighted maintenance survival index of cited prior art; universal prior-art value signal."),
        ("cross_state_cooperation", "Lin_2015", "Technology Type", "int", False, "portable",
         "Count of unique assignee geographic locations; portable collaboration indicator."),
        ("internal_seq_innovation", "Lin_2015", "Future R&D", "int", False, "corporate-only",
         "Binary continuation/divisional/CIP flag; reflects corporate multi-product patent thicket & sequential R&D staging."),
        ("forward_self_citation_rate_5y", "Lin_2015", "Future R&D", "float", True, "portable",
         "Share of 5-year forward citations by same assignee; measures follow-on R&D continuity."),
        ("backward_self_citation_rate", "Lin_2015", "Future R&D", "float", False, "portable",
         "Share of backward citations to same assignee; measures cumulative internal R&D."),
        ("industry", "Lin_2015", "Industry", "categorical", False, "corporate-only",
         "Fortune 500 corporate industry taxonomy; not defined for universities/non-profits (mapped via IPC/CPC instead)."),
        # Lai et al. (2026) 12 features
        ("lai_spnp", "Lai_2026", "Citation Network", "float", True, "portable",
         "Main-path Search Path Node Pair (SPNP) centrality within citation network up to Stage 3 cutoff."),
        ("lai_cd", "Lai_2026", "Citation Network", "float", True, "portable",
         "CD disruption/consolidation index up to Stage 3 cutoff; universal innovation nature metric."),
        ("lai_readability_smog", "Lai_2026", "Claim Text", "float", False, "portable",
         "SMOG readability index of claims at grant; universal linguistic complexity measure."),
        ("lai_readability_clindex", "Lai_2026", "Claim Text", "float", False, "portable",
         "Coleman-Liau readability index of claims at grant; universal linguistic complexity measure."),
        ("lai_abstractness_economic", "Lai_2026", "Claim Text", "float", False, "portable",
         "Economic abstractness word-specificity score of claims at grant; universal text feature."),
        ("lai_abstractness_idea", "Lai_2026", "Claim Text", "float", False, "portable",
         "Idea/conceptual abstractness score of claims at grant; universal text feature."),
        ("lai_claim_length", "Lai_2026", "Claim Text", "int", False, "portable",
         "Total word count across patent claims; universal claim length metric."),
        ("lai_log_duration", "Lai_2026", "Examination", "float", True, "portable",
         "LEGACY RAW: PatEx log transaction span <= 9y excluding ^(M\\d+|F\\d+|EXP) (missed REM./PMF* reminders); replaced by lai_log_duration_clean."),
        ("lai_originality_cpc", "Lai_2026", "Technology Type", "float", False, "portable",
         "4-digit CPC subclass HHI dispersion of backward citations (6 decimals; canonical deduplicated originality)."),
        ("lai_generality_cpc", "Lai_2026", "Technology Type", "float", True, "portable",
         "4-digit CPC subclass HHI dispersion of forward citations up to Stage 3 cutoff (11.5y)."),
        ("lai_tech_cycle_time", "Lai_2026", "Technology Type", "float", False, "portable",
         "Median backward-citation lag in days (canonical deduplicated tech cycle time vs cited_half_life)."),
        ("lai_forward_citations", "Lai_2026", "Citations", "int", True, "portable",
         "Forward citations received up to Stage 3 cutoff (11.5y)."),
        # Phase A engineered features
        ("lai_log_duration_clean", "Phase_A", "Examination", "float", True, "portable",
         "Cleaned PatEx ln(days+1) transaction span <= 11.5y excluding all maintenance, fee, reminder (REM.), expiration, and reinstatement codes."),
        ("compat_diff", "Phase_A", "Business Strategy", "float", False, "corporate-only",
         "Orthogonal net portfolio alignment: maint_compat_ipc - abandon_compat_ipc."),
        ("compat_ratio", "Phase_A", "Business Strategy", "float", False, "corporate-only",
         "Orthogonal portfolio alignment ratio: maint_compat_ipc / (abandon_compat_ipc + 1e-6)."),
        ("post_grant_log_duration_clean", "Phase_A", "Examination", "float", True, "portable",
         "Orthogonal post-grant activity span in log-days: clip(lai_log_duration_clean - log1p(approval_time), 0)."),
        ("avg_words_per_claim", "Phase_A", "Claim Text", "float", False, "portable",
         "Orthogonal claim verbosity: lai_claim_length / (num_claims + 1e-6)."),
        ("num_backward_citations_foreign", "Phase_A", "Citations", "int", False, "portable",
         "Orthogonal non-US prior art count: clip(num_backward_citations - num_backward_citations_us, 0)."),
    ]
    reg_df = pd.DataFrame(
        rows,
        columns=["feature", "source", "dimension", "data_type", "dynamic_at_stage3", "transferability", "rationale"],
    )
    reg_path = out_dir / "feature_metadata_registry.csv"
    reg_df.to_csv(reg_path, index=False)
    logger.info(
        f"Saved feature_metadata_registry.csv ({len(reg_df)} features: "
        f"{(reg_df['transferability']=='portable').sum()} portable, "
        f"{(reg_df['transferability']=='corporate-only').sum()} corporate-only) to {reg_path}"
    )
    return reg_df


def main():
    parser = argparse.ArgumentParser(description="Phase A Step 2: Engineer clean Phase A features & registry.")
    parser.add_argument("--input-file", type=Path, default=Path("data/processed/lin_plus_lai_features.parquet"))
    parser.add_argument("--asset-dir", type=Path, default=Path("asset"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/phase_a"))
    args = parser.parse_args()

    logger = setup_logger()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input_file)
    df["patent_id"] = df["patent_id"].astype(str)
    logger.info(f"Loaded {args.input_file}: shape={df.shape}")

    # 1. Clean lai_log_duration_clean (keep raw lai_log_duration as legacy_raw for ablation)
    df["lai_log_duration_clean"] = compute_clean_log_duration(df, args.asset_dir, args.interim_dir, logger)

    # 2. Engineer orthogonal difference / ratio features
    df["compat_diff"] = df["maint_compat_ipc"].astype(float) - df["abandon_compat_ipc"].astype(float)
    df["compat_ratio"] = df["maint_compat_ipc"].astype(float) / (df["abandon_compat_ipc"].astype(float) + 1e-6)

    # Note: approval_time is in raw days while lai_log_duration_clean is ln(days + 1)
    raw_pg_log_diff = df["lai_log_duration_clean"].astype(float) - np.log1p(df["approval_time"].astype(float))
    eval_mask = ~df["is_baseline_2010"]
    n_neg_all = int((raw_pg_log_diff < 0).sum())
    n_neg_eval = int((raw_pg_log_diff[eval_mask] < 0).sum())
    logger.info(
        f"post_grant_log_duration_clean raw negatives (PatEx min_rdate slightly after filing_date): "
        f"all={n_neg_all}/{len(df)} ({n_neg_all/len(df)*100:.2f}%), "
        f"eval={n_neg_eval}/{eval_mask.sum()} ({n_neg_eval/eval_mask.sum()*100:.2f}%). Clipping at 0.0."
    )
    df["post_grant_log_duration_clean"] = raw_pg_log_diff.clip(lower=0.0)
    df["avg_words_per_claim"] = df["lai_claim_length"].astype(float) / (df["num_claims"].astype(float) + 1e-6)
    df["num_backward_citations_foreign"] = (
        df["num_backward_citations"].astype(float) - df["num_backward_citations_us"].astype(float)
    ).clip(lower=0.0).astype(int)

    # 3. Save Phase A feature parquet
    out_parquet = args.out_dir / "lin_plus_lai_phase_a_features.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_parquet, compression="snappy")
    logger.info(f"Saved Phase A features to {out_parquet}: shape={df.shape}")

    # 4. Build patent_source_groups.parquet
    build_source_groups(args.interim_dir, args.out_dir, logger)

    # 5. Build feature_metadata_registry.csv
    reg_df = build_feature_metadata_registry(args.out_dir, logger)

    # 6. Correlation matrix check on clean deduplicated numerical set (2011-2013 evaluation cohort)
    legacy_drop = {"originality_index_ipc", "cited_half_life", "lai_log_duration"}
    clean_num_cols = [
        r["feature"]
        for _, r in reg_df.iterrows()
        if r["feature"] not in legacy_drop and r["data_type"] in ("float", "int")
    ]
    eval_num = df.loc[eval_mask, clean_num_cols].astype(float)
    eval_num = eval_num.fillna(eval_num.median())
    corr_mat = eval_num.corr()
    pairs = []
    cols = corr_mat.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_val = float(corr_mat.iloc[i, j])
            if abs(r_val) >= 0.70:
                pairs.append(
                    {
                        "feature_1": cols[i],
                        "feature_2": cols[j],
                        "correlation": r_val,
                        "abs_correlation": abs(r_val),
                    }
                )
    pairs_df = pd.DataFrame(pairs).sort_values("abs_correlation", ascending=False)
    corr_path = args.out_dir / "phase_a_correlation_pairs.csv"
    pairs_df.to_csv(corr_path, index=False)
    logger.info(f"Saved clean-set correlation pairs (|r| >= 0.70, n={len(pairs_df)}) to {corr_path}")
    if len(pairs_df):
        print("\nClean-Set High-Correlation Pairs (|r| >= 0.70):")
        print(pairs_df.to_string(index=False))


if __name__ == "__main__":
    main()
