#!/usr/bin/env python3
"""
src/04_generate_representation_overviews.py

Generates empirical representation overviews and finalizes cohort Parquet tables:

1. Overview 1 (Raw 2011-2013 Cohort Facing Year 12 Decision):
   - Aggregates patent distributions across companies, industries, and sectors.
   - Outputs:
     * data/interim/overview1_company_distribution_raw.csv
     * data/interim/overview1_industry_distribution_raw.csv

2. Overview 2 (Filtered Cohort: < 10 Patents/Year & Firm Pruning Rule):
   - Removes company-years where patent count < 10.
   - Completely removes firms with 0 patents remaining across 2011-2013.
   - Outputs:
     * data/interim/overview2_company_distribution_filtered.csv
     * data/interim/overview2_industry_distribution_filtered.csv

3. Final Cohort Parquet Assembly:
   - Assembles:
     * Retained 2011-2013 patents passing Overview 2 filter.
     * Retained 2010 baseline patents belonging to firms surviving Overview 2.
   - Outputs:
     * data/interim/cohort_patents.parquet
     * data/interim/cohort_patent_ids.parquet
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("04_generate_representation_overviews")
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
                    row_str.append(f"{val:,.1f}")
                else:
                    row_str.append(f"{val:,}")
            else:
                row_str.append(str(val))
        lines.append("| " + " | ".join(row_str) + " |")
    return "\n".join(lines)


def run_overviews_and_assemble(
    raw_cohort_path: Path,
    output_overview1_company: Path,
    output_overview1_industry: Path,
    output_overview2_company: Path,
    output_overview2_industry: Path,
    output_final_cohort_patents: Path,
    output_final_cohort_ids: Path,
    logger: logging.Logger,
) -> None:
    t_start = time.time()
    logger.info("=" * 60)
    logger.info("STEP 4: Generate Representation Overviews & Assemble Final Cohort")
    logger.info("=" * 60)

    # Load raw cohort
    logger.info(f"Loading raw cohort from {raw_cohort_path}...")
    df_raw = pq.read_table(raw_cohort_path).to_pandas()
    logger.info(f"Loaded {len(df_raw):,} raw cohort records ({df_raw['patent_id'].nunique():,} unique patents).")

    # =========================================================================
    # 1. Overview 1: Raw 2011-2013 Cohort Facing Year 12 Decision
    # =========================================================================
    logger.info("Processing Overview 1 (Raw 2011-2013 Cohort Facing Year 12 Decision)...")
    df_11_13 = df_raw[df_raw["grant_year"].isin(["2011", "2012", "2013"])].copy()

    # Company distribution (raw)
    comp_year_raw = (
        df_11_13.groupby(["f500_company_name", "industry", "sector", "grant_year"])["patent_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    for yr in ["2011", "2012", "2013"]:
        if yr not in comp_year_raw.columns:
            comp_year_raw[yr] = 0

    comp_year_raw["Total"] = comp_year_raw[["2011", "2012", "2013"]].sum(axis=1)
    overview1_comp = comp_year_raw.reset_index()[
        ["f500_company_name", "industry", "sector", "2011", "2012", "2013", "Total"]
    ].sort_values(by="Total", ascending=False)

    overview1_comp.to_csv(output_overview1_company, index=False)
    logger.info(f"Saved Overview 1 Company distribution to: {output_overview1_company}")

    # Industry & Sector distribution (raw)
    ind_grp_raw = df_11_13.groupby(["sector", "industry"])
    overview1_ind = ind_grp_raw.agg(
        num_companies=("f500_company_name", "nunique"),
        total_patents=("patent_id", "nunique"),
    ).reset_index()
    overview1_ind["avg_patents_per_company"] = (
        overview1_ind["total_patents"] / overview1_ind["num_companies"]
    ).round(2)
    overview1_ind = overview1_ind.sort_values(by=["total_patents", "num_companies"], ascending=[False, False])

    overview1_ind.to_csv(output_overview1_industry, index=False)
    logger.info(f"Saved Overview 1 Industry distribution to: {output_overview1_industry}")

    # Sector summary (raw)
    sec_grp_raw = df_11_13.groupby("sector")
    sec_summary_raw = sec_grp_raw.agg(
        num_companies=("f500_company_name", "nunique"),
        total_patents=("patent_id", "nunique"),
    ).reset_index()
    sec_summary_raw["avg_patents_per_company"] = (
        sec_summary_raw["total_patents"] / sec_summary_raw["num_companies"]
    ).round(2)
    sec_summary_raw = sec_summary_raw.sort_values(by="total_patents", ascending=False)

    # Print Overview 1 Markdown tables
    print("\n" + "=" * 75)
    print("### OVERVIEW 1: RAW 2011–2013 COHORT FACING YEAR 12 DECISION")
    print("=" * 75)
    print(f"Total Unique Companies: {overview1_comp['f500_company_name'].nunique()}")
    print(f"Total Unique Industries: {overview1_ind['industry'].nunique()}")
    print(f"Total Unique Patents:   {df_11_13['patent_id'].nunique():,}")
    print("\n**Top Sectors (Raw):**")
    print(format_markdown_table(sec_summary_raw))
    print("\n**Top 10 Industries (Raw):**")
    print(format_markdown_table(overview1_ind.head(10)))
    print("=" * 75 + "\n")

    # =========================================================================
    # 2. Overview 2: Filtered Cohort (< 10 Patents/Year & Firm Pruning Rule)
    # =========================================================================
    logger.info("Applying Overview 2 filtering: (< 10 patents per firm-year, drop firms with 0 remaining patents)...")

    # Compute patent count per (company, grant_year)
    firm_yr_counts = (
        df_11_13.groupby(["f500_company_name", "grant_year"])["patent_id"]
        .nunique()
        .reset_index(name="yr_patent_count")
    )

    # Keep only (company, grant_year) pairs with >= 10 patents
    valid_firm_years = firm_yr_counts[firm_yr_counts["yr_patent_count"] >= 10][
        ["f500_company_name", "grant_year"]
    ]

    df_11_13_filtered = pd.merge(
        df_11_13,
        valid_firm_years,
        on=["f500_company_name", "grant_year"],
        how="inner",
    )

    # Identify surviving firms (must have >= 1 patent remaining across 2011-2013)
    surviving_firms = set(df_11_13_filtered["f500_company_name"].unique())

    # Company distribution (filtered)
    comp_year_flt = (
        df_11_13_filtered.groupby(["f500_company_name", "industry", "sector", "grant_year"])["patent_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    for yr in ["2011", "2012", "2013"]:
        if yr not in comp_year_flt.columns:
            comp_year_flt[yr] = 0

    comp_year_flt["Total"] = comp_year_flt[["2011", "2012", "2013"]].sum(axis=1)
    overview2_comp = comp_year_flt.reset_index()[
        ["f500_company_name", "industry", "sector", "2011", "2012", "2013", "Total"]
    ].sort_values(by="Total", ascending=False)

    overview2_comp.to_csv(output_overview2_company, index=False)
    logger.info(f"Saved Overview 2 Company distribution to: {output_overview2_company}")

    # Industry & Sector distribution (filtered)
    ind_grp_flt = df_11_13_filtered.groupby(["sector", "industry"])
    overview2_ind = ind_grp_flt.agg(
        num_companies=("f500_company_name", "nunique"),
        total_patents=("patent_id", "nunique"),
    ).reset_index()
    overview2_ind["avg_patents_per_company"] = (
        overview2_ind["total_patents"] / overview2_ind["num_companies"]
    ).round(2)
    overview2_ind = overview2_ind.sort_values(by=["total_patents", "num_companies"], ascending=[False, False])

    overview2_ind.to_csv(output_overview2_industry, index=False)
    logger.info(f"Saved Overview 2 Industry distribution to: {output_overview2_industry}")

    # Sector summary (filtered)
    sec_grp_flt = df_11_13_filtered.groupby("sector")
    sec_summary_flt = sec_grp_flt.agg(
        num_companies=("f500_company_name", "nunique"),
        total_patents=("patent_id", "nunique"),
    ).reset_index()
    sec_summary_flt["avg_patents_per_company"] = (
        sec_summary_flt["total_patents"] / sec_summary_flt["num_companies"]
    ).round(2)
    sec_summary_flt = sec_summary_flt.sort_values(by="total_patents", ascending=False)

    # Print Overview 2 Markdown tables
    print("\n" + "=" * 75)
    print("### OVERVIEW 2: FILTERED COHORT (>= 10 Patents/Firm-Year & Firm Pruning)")
    print("=" * 75)
    print(f"Surviving Companies: {len(surviving_firms)} (dropped: {overview1_comp['f500_company_name'].nunique() - len(surviving_firms)})")
    print(f"Surviving Industries: {overview2_ind['industry'].nunique()}")
    print(f"Retained 2011–2013 Patents: {df_11_13_filtered['patent_id'].nunique():,} (dropped: {df_11_13['patent_id'].nunique() - df_11_13_filtered['patent_id'].nunique():,})")
    print("\n**Top Sectors (Filtered):**")
    print(format_markdown_table(sec_summary_flt))
    print("\n**Top 10 Industries (Filtered):**")
    print(format_markdown_table(overview2_ind.head(10)))
    print("=" * 75 + "\n")

    # =========================================================================
    # 3. Final Cohort Parquet Assembly
    # =========================================================================
    logger.info("Assembling final cohort Parquet tables...")
    # Retained 2010 baseline patents for firms surviving Overview 2
    df_2010_retained = df_raw[
        (df_raw["grant_year"] == "2010") & (df_raw["f500_company_name"].isin(surviving_firms))
    ].copy()

    logger.info(f"Retained 2010 baseline patents: {df_2010_retained['patent_id'].nunique():,}")
    logger.info(f"Retained 2011-2013 evaluation patents: {df_11_13_filtered['patent_id'].nunique():,}")

    final_cohort = pd.concat([df_2010_retained, df_11_13_filtered], ignore_index=True)
    # Deduplicate by patent_id (retaining core metadata)
    final_patents_df = final_cohort.drop_duplicates(subset=["patent_id"]).copy()

    # Types
    for col in ["patent_id", "patent_date", "patent_title", "patent_abstract", "grant_year", "f500_company_name", "industry", "sector"]:
        final_patents_df[col] = final_patents_df[col].astype("string")
    final_patents_df["is_baseline_2010"] = final_patents_df["is_baseline_2010"].astype("bool")
    final_patents_df["label_year12"] = final_patents_df["label_year12"].astype("Int64")

    # Write cohort_patents.parquet
    arrow_patents = pa.Table.from_pandas(final_patents_df, preserve_index=False)
    pq.write_table(arrow_patents, output_final_cohort_patents, compression="snappy")
    logger.info(f"Saved final cohort patents to: {output_final_cohort_patents} ({output_final_cohort_patents.stat().st_size / (1024**2):.2f} MB)")

    # Write cohort_patent_ids.parquet
    unique_ids = sorted(final_patents_df["patent_id"].unique())
    arrow_ids = pa.Table.from_pydict(
        {"patent_id": unique_ids},
        schema=pa.schema([("patent_id", pa.string())]),
    )
    pq.write_table(arrow_ids, output_final_cohort_ids, compression="snappy")
    logger.info(f"Saved final cohort IDs to: {output_final_cohort_ids} ({output_final_cohort_ids.stat().st_size / (1024**2):.2f} MB)")

    elapsed = time.time() - t_start
    logger.info("-" * 60)
    logger.info(f"Overview Generation & Cohort Assembly Complete in {elapsed:.2f} seconds.")
    logger.info(f"  Final Total Unique Patents: {len(unique_ids):,}")
    logger.info(f"    - 2010 Baseline:          {df_2010_retained['patent_id'].nunique():,}")
    logger.info(f"    - 2011-2013 Year 12:      {df_11_13_filtered['patent_id'].nunique():,}")
    logger.info("-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate representation overviews and assemble final cohort")
    parser.add_argument("--raw-cohort", type=Path, default=Path("data/interim/cohort_patents_raw.parquet"))
    parser.add_argument("--out-overview1-comp", type=Path, default=Path("data/interim/overview1_company_distribution_raw.csv"))
    parser.add_argument("--out-overview1-ind", type=Path, default=Path("data/interim/overview1_industry_distribution_raw.csv"))
    parser.add_argument("--out-overview2-comp", type=Path, default=Path("data/interim/overview2_company_distribution_filtered.csv"))
    parser.add_argument("--out-overview2-ind", type=Path, default=Path("data/interim/overview2_industry_distribution_filtered.csv"))
    parser.add_argument("--out-final-patents", type=Path, default=Path("data/interim/cohort_patents.parquet"))
    parser.add_argument("--out-final-ids", type=Path, default=Path("data/interim/cohort_patent_ids.parquet"))

    args = parser.parse_args()
    logger = setup_logger()

    run_overviews_and_assemble(
        raw_cohort_path=args.raw_cohort,
        output_overview1_company=args.out_overview1_comp,
        output_overview1_industry=args.out_overview1_ind,
        output_overview2_company=args.out_overview2_comp,
        output_overview2_industry=args.out_overview2_ind,
        output_final_cohort_patents=args.out_final_patents,
        output_final_cohort_ids=args.out_final_ids,
        logger=logger,
    )


if __name__ == "__main__":
    main()
