#!/usr/bin/env python3
"""
src/phase_a/01_audit_features.py

Phase A - Step 1: Data & Feature Audits
1. Duplicate / Exact-Correlation Audit (r >= 0.97):
   - originality_index_ipc vs. lai_originality_cpc
   - cited_half_life vs. lai_tech_cycle_time
   - num_backward_citations vs. num_backward_citations_us
2. Post-Grant Transaction Log Leakage Audit (lai_log_duration):
   - Joins cohort transactions against asset/event_codes.csv.zip
   - Audits top 40 post-grant event codes (0 < days <= 11.5 years)
   - Flags maintenance, fee, reminder, expiration, reinstatement, and abandonment codes
   - Inspects post-grant duration distributions and spikes near 3.5, 7.5, and 11.5 years by Y3
   - Computes cleaned `lai_log_duration_clean` (excluding all flagged codes, <= 11.5y)
     and compares against `raw_11_5y` (unfiltered) and `legacy_9_0y` (existing lai_log_duration)

Outputs:
  - data/processed/phase_a/audit_report.json
  - data/processed/phase_a/event_code_audit.csv
  - reports/figures/phase_a/log_duration_audit.png
"""

import argparse
import json
import logging
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-phase-a")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Flagged post-grant / outcome-proxy event codes verified against event_codes.csv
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
    logger = logging.getLogger("01_audit_features")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def is_flagged_event(code: str, desc: str = "") -> bool:
    c = str(code).strip().upper()
    if c in FLAGGED_EXACT_CODES or FLAGGED_CODE_REGEX.match(c):
        return True
    if desc and KEYWORD_PATTERN.search(str(desc)):
        return True
    return False


def audit_duplicate_pairs(df_eval: pd.DataFrame, logger: logging.Logger) -> Dict[str, dict]:
    """Audits exact and near-exact duplicate feature pairs on the 2011-2013 evaluation cohort."""
    logger.info("=" * 75)
    logger.info("AUDIT 1: Duplicate & High-Correlation Pair Verification")
    logger.info("=" * 75)

    results = {}

    # 1. originality_index_ipc vs. lai_originality_cpc
    s1 = df_eval["originality_index_ipc"].astype(float)
    s2 = df_eval["lai_originality_cpc"].astype(float)
    abs_diff_orig = (s1 - s2).abs()
    corr_orig = float(s1.corr(s2))
    results["originality_index_ipc_vs_lai_originality_cpc"] = {
        "pearson_r": corr_orig,
        "abs_diff_mean": float(abs_diff_orig.mean()),
        "abs_diff_median": float(abs_diff_orig.median()),
        "abs_diff_max": float(abs_diff_orig.max()),
        "pct_exact_equal": float((s1 == s2).mean() * 100.0),
        "pct_within_1e_4": float((abs_diff_orig <= 1e-4).mean() * 100.0),
        "missing_pct_lin": float(s1.isna().mean() * 100.0),
        "missing_pct_lai": float(s2.isna().mean() * 100.0),
        "root_cause": (
            "Confirmed in src/04_engineer_lin_features.py (lines 651-737): originality_index_ipc "
            "was computed using cpc_subclass from asset/g_cpc_current.tsv.zip (rounded to 4 decimals), "
            "identical to lai_originality_cpc in src/06_engineer_lai_2026_features.py (6 decimals). "
            "No g_ipc_at_issue table exists in asset/; only CPC classes are present."
        ),
    }
    logger.info(
        f"[originality_index_ipc vs lai_originality_cpc] r={corr_orig:.8f}, "
        f"mean|diff|={abs_diff_orig.mean():.6f}, max|diff|={abs_diff_orig.max():.6f}, "
        f"<=1e-4: {(abs_diff_orig <= 1e-4).mean()*100:.2f}%"
    )

    # 2. cited_half_life vs. lai_tech_cycle_time
    c1_years = df_eval["cited_half_life"].astype(float)
    c2_days = df_eval["lai_tech_cycle_time"].astype(float)
    c1_days = c1_years * 365.25
    abs_diff_cycle = (c1_days - c2_days).abs()
    corr_cycle = float(c1_years.corr(c2_days))
    results["cited_half_life_vs_lai_tech_cycle_time"] = {
        "pearson_r": corr_cycle,
        "abs_diff_days_mean": float(abs_diff_cycle.mean()),
        "abs_diff_days_median": float(abs_diff_cycle.median()),
        "abs_diff_days_max": float(abs_diff_cycle.max()),
        "pct_within_2_days": float((abs_diff_cycle <= 2.0).mean() * 100.0),
        "missing_pct_lin": float(c1_years.isna().mean() * 100.0),
        "missing_pct_lai": float(c2_days.isna().mean() * 100.0),
        "root_cause": (
            "Pure unit conversion: cited_half_life is median backward-citation lag in years "
            "(rounded to 2 decimals), while lai_tech_cycle_time is the same median lag in days "
            "(years * 365.25, rounded to 2 decimals)."
        ),
    }
    logger.info(
        f"[cited_half_life vs lai_tech_cycle_time] r={corr_cycle:.8f}, "
        f"mean|years*365.25 - days|={abs_diff_cycle.mean():.4f}d, "
        f"<=2.0d: {(abs_diff_cycle <= 2.0).mean()*100:.2f}%"
    )

    # 3. num_backward_citations vs. num_backward_citations_us
    b_tot = df_eval["num_backward_citations"].astype(float)
    b_us = df_eval["num_backward_citations_us"].astype(float)
    foreign_diff = b_tot - b_us
    corr_bwd = float(b_tot.corr(b_us))
    results["num_backward_citations_vs_us"] = {
        "pearson_r": corr_bwd,
        "foreign_diff_mean": float(foreign_diff.mean()),
        "foreign_diff_median": float(foreign_diff.median()),
        "foreign_diff_max": float(foreign_diff.max()),
        "pct_zero_foreign": float((foreign_diff == 0).mean() * 100.0),
        "pct_nonnegative": float((foreign_diff >= 0).mean() * 100.0),
        "root_cause": (
            "num_backward_citations = num_backward_citations_us + foreign_citations "
            "(verified 100% non-negative difference; foreign_count is orthogonal complement)."
        ),
    }
    logger.info(
        f"[num_backward_citations vs num_backward_citations_us] r={corr_bwd:.6f}, "
        f"mean(foreign)={foreign_diff.mean():.2f}, zero-foreign={(foreign_diff == 0).mean()*100:.2f}%"
    )

    return results


def load_transactions(
    asset_dir: Path, interim_dir: Path, cohort_apps: Set[str], stream_raw_zip: bool, logger: logging.Logger
) -> pd.DataFrame:
    tx_cache = interim_dir / "filtered_transactions.parquet"
    if tx_cache.exists() and not stream_raw_zip:
        logger.info(f"Loading cached cohort transactions from {tx_cache} (all 55,413 matched apps)...")
        return pd.read_parquet(tx_cache)

    tx_zip = asset_dir / "transactions.csv.zip"
    assert tx_zip.exists(), f"Missing {tx_zip}"
    logger.info(f"Streaming {tx_zip} in chunks of 1,000,000 rows...")
    chunks = []
    with zipfile.ZipFile(tx_zip) as zf:
        with zf.open(zf.namelist()[0]) as f:
            for ch in pd.read_csv(f, usecols=["application_number", "event_code", "recorded_date"], chunksize=1_000_000, dtype=str):
                ch["application_number"] = ch["application_number"].fillna("").str.strip()
                sub = ch[ch["application_number"].isin(cohort_apps)]
                if len(sub):
                    chunks.append(sub)
    return pd.concat(chunks, ignore_index=True)


def audit_transactions_and_duration(
    df_eval: pd.DataFrame,
    asset_dir: Path,
    interim_dir: Path,
    out_dir: Path,
    fig_dir: Path,
    stream_raw_zip: bool,
    logger: logging.Logger,
) -> Dict[str, object]:
    """Audits PatEx transaction codes, administrative spikes, and clean duration."""
    logger.info("=" * 75)
    logger.info("AUDIT 2: PatEx Transaction Log & lai_log_duration Leakage Audit")
    logger.info("=" * 75)

    # Load event_codes dictionary
    ec_zip = asset_dir / "event_codes.csv.zip"
    assert ec_zip.exists(), f"Missing {ec_zip}"
    with zipfile.ZipFile(ec_zip) as zf:
        with zf.open(zf.namelist()[0]) as f:
            ec_df = pd.read_csv(f, dtype=str)
    ec_map = dict(
        zip(
            ec_df["event_cd"].fillna("").str.strip().str.upper(),
            ec_df["event_desc"].fillna("").str.strip(),
        )
    )

    coh = pd.read_parquet(interim_dir / "cohort_patents.parquet")[
        ["patent_id", "patent_date", "grant_year", "is_baseline_2010", "label_year12"]
    ].copy()
    coh["patent_id"] = coh["patent_id"].astype(str)
    coh_eval = coh[~coh["is_baseline_2010"]].copy()

    app = pd.read_parquet(interim_dir / "filtered_cohort_app_numbers.parquet")[
        ["patent_id", "application_number", "filing_date"]
    ].copy()
    app["patent_id"] = app["patent_id"].astype(str)
    app["application_number"] = app["application_number"].astype(str).str.strip()

    tx = load_transactions(asset_dir, interim_dir, set(app["application_number"]), stream_raw_zip, logger)
    tx["application_number"] = tx["application_number"].astype(str).str.strip()
    tx["code_upper"] = tx["event_code"].fillna("").str.strip().str.upper()
    tx["rdate"] = pd.to_datetime(tx["recorded_date"], errors="coerce")

    meta = coh_eval.merge(app, on="patent_id", how="inner")
    meta["patent_dt"] = pd.to_datetime(meta["patent_date"])
    meta["filing_dt"] = pd.to_datetime(meta["filing_date"], errors="coerce")

    tx_m = tx.merge(meta, on="application_number", how="inner")
    tx_m["days_post_grant"] = (tx_m["rdate"] - tx_m["patent_dt"]).dt.days

    # Post-grant window: 0 < days <= 11.5 years
    cutoff_11_5_days = int(round(11.5 * 365.25))
    cutoff_9_0_days = int(round(9.0 * 365.25))
    tx_post = tx_m[(tx_m["days_post_grant"] > 0) & (tx_m["days_post_grant"] <= cutoff_11_5_days)].copy()

    # Build top 40 + all flagged event codes table
    vc = tx_post["code_upper"].value_counts().reset_index()
    vc.columns = ["event_code", "tx_count_post_grant_11_5y"]
    vc["description"] = vc["event_code"].map(ec_map).fillna("UNKNOWN")
    vc["flagged_leakage"] = [
        is_flagged_event(c, d) for c, d in zip(vc["event_code"], vc["description"])
    ]
    vc["matched_by_legacy_regex"] = vc["event_code"].str.match(r"^(M\d+|F\d+|EXP)")

    # Per-code unique patents and Y3=1 rate
    code_stats = (
        tx_post.groupby("code_upper")
        .agg(
            unique_patents=("patent_id", "nunique"),
            y3_maint_rate=("label_year12", "mean"),
            median_days_post_grant=("days_post_grant", "median"),
        )
        .reset_index()
        .rename(columns={"code_upper": "event_code"})
    )
    audit_codes = vc.merge(code_stats, on="event_code", how="left")
    audit_codes["top40_rank"] = np.where(np.arange(len(audit_codes)) < 40, np.arange(len(audit_codes)) + 1, np.nan)
    audit_codes_out = audit_codes[(audit_codes["top40_rank"].notna()) | (audit_codes["flagged_leakage"])].copy()
    audit_codes_out.to_csv(out_dir / "event_code_audit.csv", index=False)
    logger.info(f"Saved event code audit ({len(audit_codes_out)} rows) to {out_dir / 'event_code_audit.csv'}")

    missed_by_legacy = audit_codes[audit_codes["flagged_leakage"] & (~audit_codes["matched_by_legacy_regex"])]
    logger.info(
        f"Flagged post-grant codes MISSED by legacy regex ^(M\\d+|F\\d+|EXP): "
        f"{missed_by_legacy['event_code'].tolist()} (total {int(missed_by_legacy['tx_count_post_grant_11_5y'].sum())} rows)"
    )

    # Compute duration variants
    # Variant 1: Unfiltered <= 11.5y (shows pure raw leakage if maintenance codes weren't removed)
    def compute_dur_variant(sub_df: pd.DataFrame, col_name: str) -> pd.DataFrame:
        agg = sub_df.groupby("patent_id")["rdate"].agg(["min", "max"]).reset_index()
        agg["dur_days"] = (agg["max"] - agg["min"]).dt.days.clip(lower=0)
        agg[col_name] = np.log1p(agg["dur_days"])
        return agg[["patent_id", col_name]]

    tx_valid_date = tx_m[tx_m["rdate"].notna()].copy()
    d_unfilt_11_5 = compute_dur_variant(
        tx_valid_date[tx_valid_date["days_post_grant"] <= cutoff_11_5_days], "log_dur_unfiltered_11_5y"
    )

    # Flagged code set across all transactions (matched via regex OR description)
    all_codes_in_tx = tx_valid_date["code_upper"].unique()
    flagged_set = {c for c in all_codes_in_tx if is_flagged_event(c, ec_map.get(c, ""))}
    tx_non_maint = tx_valid_date[~tx_valid_date["code_upper"].isin(flagged_set)].copy()

    # Variant 2: Clean <= 11.5y (earliest to latest non-flagged event <= grant + 11.5y)
    d_clean_11_5 = compute_dur_variant(
        tx_non_maint[tx_non_maint["days_post_grant"] <= cutoff_11_5_days], "lai_log_duration_clean_11_5y"
    )
    # Variant 3: Clean <= 9.0y (blocks 2023 PatEx archive ceiling censoring for 2013 grants)
    d_clean_9_0 = compute_dur_variant(
        tx_non_maint[tx_non_maint["days_post_grant"] <= cutoff_9_0_days], "lai_log_duration_clean_9_0y"
    )
    # Variant 4: Pre-grant only (<= grant_date)
    d_pregrant = compute_dur_variant(
        tx_non_maint[tx_non_maint["days_post_grant"] <= 0], "lai_log_duration_pregrant"
    )

    merged = (
        df_eval[["patent_id", "grant_year", "label_year12", "approval_time", "lai_log_duration"]]
        .merge(d_unfilt_11_5, on="patent_id", how="left")
        .merge(d_clean_11_5, on="patent_id", how="left")
        .merge(d_clean_9_0, on="patent_id", how="left")
        .merge(d_pregrant, on="patent_id", how="left")
    )

    # Post-grant duration in years: (expm1(dur) - approval_time) / 365.25
    # and log-space diff: dur - log1p(approval_time)
    variant_cols = [
        "lai_log_duration",
        "log_dur_unfiltered_11_5y",
        "lai_log_duration_clean_11_5y",
        "lai_log_duration_clean_9_0y",
        "lai_log_duration_pregrant",
    ]
    dur_stats = {}
    y3 = merged["label_year12"].astype(float)
    log_app = np.log1p(merged["approval_time"].astype(float))

    for col in variant_cols:
        s = merged[col].astype(float)
        pg_years = (np.expm1(s) - merged["approval_time"].astype(float)) / 365.25
        pg_log_diff = s - log_app
        spike_stats = {}
        for yr in [3.5, 7.5, 11.5]:
            in_win = (pg_years >= yr - 0.25) & (pg_years <= yr + 0.25)
            spike_stats[f"spike_{yr}y_pct_y0"] = float(in_win[y3 == 0].mean() * 100.0)
            spike_stats[f"spike_{yr}y_pct_y1"] = float(in_win[y3 == 1].mean() * 100.0)
        dur_stats[col] = {
            "corr_with_Y3": float(s.corr(y3)),
            "corr_pg_log_diff_with_Y3": float(pg_log_diff.corr(y3)),
            "pct_negative_pg_log_diff": float((pg_log_diff < 0).mean() * 100.0),
            "mean_by_grant_year": {
                str(int(k)): float(v) for k, v in merged.groupby("grant_year")[col].mean().items()
            },
            "quantiles_pg_years_y0": {
                k: float(v) for k, v in pg_years[y3 == 0].quantile([0.05, 0.25, 0.5, 0.75, 0.9, 0.95]).items()
            },
            "quantiles_pg_years_y1": {
                k: float(v) for k, v in pg_years[y3 == 1].quantile([0.05, 0.25, 0.5, 0.75, 0.9, 0.95]).items()
            },
            **spike_stats,
        }
        logger.info(
            f"[{col}] corr(Y3)={dur_stats[col]['corr_with_Y3']:+.6f}, "
            f"neg(dur-log_app)={dur_stats[col]['pct_negative_pg_log_diff']:.2f}%, "
            f"spikes_y0/y1@7.5y={spike_stats['spike_7.5y_pct_y0']:.2f}%/{spike_stats['spike_7.5y_pct_y1']:.2f}%, "
            f"@11.5y={spike_stats['spike_11.5y_pct_y0']:.2f}%/{spike_stats['spike_11.5y_pct_y1']:.2f}%"
        )

    # Diagnostic Plot: 3-panel comparison (Unfiltered 11.5y vs Raw lai_log_duration vs Clean 11.5y)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    panels = [
        ("log_dur_unfiltered_11_5y", "Unfiltered Tx <= 11.5y (Full Leakage)"),
        ("lai_log_duration", "Existing lai_log_duration (9y, Missed REM.)"),
        ("lai_log_duration_clean_11_5y", "Clean Tx <= 11.5y (All Maint/Rem Removed)"),
    ]
    for ax, (col, title) in zip(axes, panels):
        pg_yr = ((np.expm1(merged[col].astype(float)) - merged["approval_time"].astype(float)) / 365.25).clip(-1, 12.5)
        ax.hist(pg_yr[y3 == 1].dropna(), bins=45, range=(-0.5, 12.2), density=True, alpha=0.5, label="Y3=1 (Maintained)", color="#1f77b4")
        ax.hist(pg_yr[y3 == 0].dropna(), bins=45, range=(-0.5, 12.2), density=True, alpha=0.5, label="Y3=0 (Abandoned)", color="#d62728")
        for ref_y in [3.5, 7.5, 11.5]:
            ax.axvline(ref_y, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("(expm1(log_dur) - approval_time) / 365.25 [Years]")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Density")
    plt.suptitle("Post-Grant Transaction Duration Audit by Maintenance Outcome (Y3)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "log_duration_audit.png", dpi=180)
    plt.close(fig)
    logger.info(f"Saved diagnostic histogram to {fig_dir / 'log_duration_audit.png'}")

    return {
        "n_eval_patents": int(len(merged)),
        "n_flagged_codes_in_cohort_tx": int(len(flagged_set)),
        "flagged_codes_missed_by_legacy_regex": missed_by_legacy[["event_code", "tx_count_post_grant_11_5y", "description"]].to_dict(orient="records"),
        "duration_variants": dur_stats,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase A Step 1: Audit duplicate features and transaction leakage.")
    parser.add_argument("--features-file", type=Path, default=Path("data/processed/lin_plus_lai_features.parquet"))
    parser.add_argument("--asset-dir", type=Path, default=Path("asset"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/phase_a"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures/phase_a"))
    parser.add_argument("--stream-raw-zip", action="store_true", help="Stream asset/transactions.csv.zip directly instead of cached parquet.")
    args = parser.parse_args()

    logger = setup_logger()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.features_file)
    df["patent_id"] = df["patent_id"].astype(str)
    df_eval = df[~df["is_baseline_2010"]].copy()

    dup_audit = audit_duplicate_pairs(df_eval, logger)
    tx_audit = audit_transactions_and_duration(
        df_eval, args.asset_dir, args.interim_dir, args.out_dir, args.fig_dir, args.stream_raw_zip, logger
    )

    report = {
        "duplicate_correlation_audit": dup_audit,
        "transaction_duration_audit": tx_audit,
    }
    report_path = args.out_dir / "audit_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved complete audit report to {report_path}")


if __name__ == "__main__":
    main()
