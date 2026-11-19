#!/usr/bin/env python3
"""
src/02_build_f500_cohort.py

Constructs and filters the Fortune 500 patent cohort restricted strictly to
firms in the 9 target High/Medium-High R&D intensity industries:
  1. "Semiconductors and Other Electronic Components" (High R&D)
  2. "Computers, Office Equipment" (High R&D)
  3. "Aerospace & Defense" (Medium-High R&D)
  4. "Network and Other Communications Equipment" (High R&D)
  5. "Internet Services and Retailing" (High R&D / Information Services)
  6. "Pharmaceuticals" (High R&D)
  7. "Medical Products and Equipment" (Medium-High R&D)
  8. "Construction and Farm Machinery" (Medium-High R&D)
  9. "Chemicals" (Medium-High R&D)

Applies academic sampling rules:
  - 2011-2013 Grants: Must have faced the 12th-year maintenance decision (survived Y4 and Y8).
  - Annual Volume Filtering: Drop company-years with < 10 patents in that year.
  - Firm Pruning: Drop firms with 0 remaining patents across 2011-2013.
  - 2010 Baseline: Retain qualifying 2010 utility patents of surviving firms as baseline/lag records.

Outputs (overwrites Parquet files in data/interim/ without touching existing CSVs):
  - data/interim/cohort_patent_assignees.parquet
  - data/interim/cohort_patent_ids.parquet
  - data/interim/cohort_patents.parquet
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Set

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# The 9 Target High and Medium-High R&D Intensity Industries (OECD classification)
TARGET_INDUSTRIES: List[str] = [
    "Semiconductors and Other Electronic Components",
    "Computers, Office Equipment",
    "Aerospace & Defense",
    "Network and Other Communications Equipment",
    "Internet Services and Retailing",
    "Pharmaceuticals",
    "Medical Products and Equipment",
    "Construction and Farm Machinery",
    "Chemicals",
]


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("02_build_f500_cohort")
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


def filter_and_build_cohort(
    raw_cohort_path: Path,
    crosswalk_path: Path,
    output_patents: Path,
    output_ids: Path,
    output_assignees: Path,
    logger: logging.Logger,
) -> None:
    t_start = time.time()
    logger.info("=" * 70)
    logger.info("FILTERING FORTUNE 500 COHORT TO 9 TARGET R&D INDUSTRIES")
    logger.info("=" * 70)

    # 1. Load crosswalk and filter target industries
    logger.info(f"Loading crosswalk from {crosswalk_path}...")
    cw = pd.read_csv(crosswalk_path)
    cw_filtered = cw[cw["industry"].isin(TARGET_INDUSTRIES)].copy()
    logger.info(
        f"Crosswalk filtered: {cw_filtered['f500_company_name'].nunique()} companies in target industries."
    )

    # 2. Load raw cohort
    logger.info(f"Loading raw cohort from {raw_cohort_path}...")
    df_raw = pq.read_table(raw_cohort_path).to_pandas()
    logger.info(f"Loaded {len(df_raw):,} raw cohort records.")

    # 3. Filter to 9 target industries
    df_9 = df_raw[df_raw["industry"].isin(TARGET_INDUSTRIES)].copy()
    logger.info(f"Records in 9 target industries: {len(df_9):,} ({df_9['patent_id'].nunique():,} unique patents).")

    # 4. Evaluation Sample (2011-2013)
    df_11_13 = df_9[df_9["grant_year"].isin(["2011", "2012", "2013"])].copy()
    logger.info(
        f"Raw 2011-2013 evaluation sample: {df_11_13['patent_id'].nunique():,} patents across "
        f"{df_11_13['f500_company_name'].nunique()} companies."
    )

    # Compute patent count per (company, grant_year)
    firm_yr_counts = (
        df_11_13.groupby(["f500_company_name", "grant_year"])["patent_id"]
        .nunique()
        .reset_index(name="yr_count")
    )

    # Keep only (company, grant_year) pairs with >= 10 patents
    valid_firm_years = firm_yr_counts[firm_yr_counts["yr_count"] >= 10][
        ["f500_company_name", "grant_year"]
    ]

    df_11_13_filtered = pd.merge(
        df_11_13,
        valid_firm_years,
        on=["f500_company_name", "grant_year"],
        how="inner",
    )

    # Surviving firms
    surviving_firms: Set[str] = set(df_11_13_filtered["f500_company_name"].unique())
    logger.info(
        f"Filtered 2011-2013 evaluation sample: {df_11_13_filtered['patent_id'].nunique():,} patents across "
        f"{len(surviving_firms)} surviving companies."
    )

    # 5. Retain 2010 baseline patents for surviving firms
    df_2010_retained = df_9[
        (df_9["grant_year"] == "2010") & (df_9["f500_company_name"].isin(surviving_firms))
    ].copy()
    logger.info(f"Retained 2010 baseline patents: {df_2010_retained['patent_id'].nunique():,}")

    # Combine
    final_cohort = pd.concat([df_2010_retained, df_11_13_filtered], ignore_index=True)
    final_patents_df = final_cohort.drop_duplicates(subset=["patent_id"]).copy()

    # Types
    for col in [
        "patent_id", "patent_date", "patent_title", "patent_abstract",
        "grant_year", "f500_company_name", "industry", "sector"
    ]:
        final_patents_df[col] = final_patents_df[col].astype("string")
    final_patents_df["is_baseline_2010"] = final_patents_df["is_baseline_2010"].astype("bool")
    final_patents_df["label_year12"] = final_patents_df["label_year12"].astype("Int64")

    # 6. Overwrite cohort_patents.parquet
    logger.info(f"Writing {output_patents}...")
    arrow_patents = pa.Table.from_pandas(final_patents_df, preserve_index=False)
    pq.write_table(arrow_patents, output_patents, compression="snappy")
    logger.info(f"Saved {len(final_patents_df):,} patents to {output_patents} ({output_patents.stat().st_size / (1024**2):.2f} MB)")

    # 7. Overwrite cohort_patent_ids.parquet
    logger.info(f"Writing {output_ids}...")
    unique_ids = sorted(final_patents_df["patent_id"].unique())
    arrow_ids = pa.Table.from_pydict(
        {"patent_id": unique_ids},
        schema=pa.schema([("patent_id", pa.string())]),
    )
    pq.write_table(arrow_ids, output_ids, compression="snappy")
    logger.info(f"Saved {len(unique_ids):,} patent IDs to {output_ids} ({output_ids.stat().st_size / (1024**2):.2f} MB)")

    # 8. Overwrite cohort_patent_assignees.parquet
    logger.info(f"Writing {output_assignees}...")
    assignees_df = final_cohort[
        ["patent_id", "assignee_id", "f500_company_name", "industry", "sector"]
    ].drop_duplicates().copy()
    for col in ["patent_id", "assignee_id", "f500_company_name", "industry", "sector"]:
        assignees_df[col] = assignees_df[col].astype("string")
    arrow_assignees = pa.Table.from_pandas(assignees_df, preserve_index=False)
    pq.write_table(arrow_assignees, output_assignees, compression="snappy")
    logger.info(f"Saved {len(assignees_df):,} patent-assignee pairs to {output_assignees} ({output_assignees.stat().st_size / (1024**2):.2f} MB)")

    # Summary table
    ind_summary = df_11_13_filtered.groupby("industry").agg(
        num_companies=("f500_company_name", "nunique"),
        total_patents=("patent_id", "nunique"),
    ).reset_index()
    ind_summary["avg_patents_per_company"] = (
        ind_summary["total_patents"] / ind_summary["num_companies"]
    ).round(1)
    ind_summary = ind_summary.sort_values(by="total_patents", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 75)
    print("### FILTERED 9 TARGET R&D INDUSTRIES (2011–2013 EVALUATION COHORT)")
    print("=" * 75)
    print(format_markdown_table(ind_summary))
    print("=" * 75 + "\n")

    eval_patents = final_patents_df[~final_patents_df["is_baseline_2010"]]
    lbl_counts = eval_patents["label_year12"].value_counts()
    renew_pct = (eval_patents["label_year12"] == 1).mean() * 100

    logger.info("-" * 60)
    logger.info("Cohort Construction Summary:")
    logger.info(f"  Surviving Companies:      {len(surviving_firms)}")
    logger.info(f"  Surviving Industries:     {len(ind_summary)}")
    logger.info(f"  2010 Baseline Patents:    {df_2010_retained['patent_id'].nunique():,}")
    logger.info(f"  2011-2013 Eval Patents:   {eval_patents['patent_id'].nunique():,}")
    logger.info(f"    - Maintained (Label=1): {lbl_counts.get(1, 0):,} ({renew_pct:.2f}%)")
    logger.info(f"    - Abandoned  (Label=0): {lbl_counts.get(0, 0):,} ({100 - renew_pct:.2f}%)")
    logger.info(f"  Total Final Cohort:       {len(unique_ids):,}")
    logger.info(f"Step completed in {time.time() - t_start:.2f} seconds.")
    logger.info("-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Filter cohort to 9 target R&D industries")
    parser.add_argument("--raw-cohort", type=Path, default=Path("data/interim/cohort_patents_raw.parquet"))
    parser.add_argument("--crosswalk", type=Path, default=Path("data/interim/f500_2012_assignee_crosswalk.csv"))
    parser.add_argument("--out-patents", type=Path, default=Path("data/interim/cohort_patents.parquet"))
    parser.add_argument("--out-ids", type=Path, default=Path("data/interim/cohort_patent_ids.parquet"))
    parser.add_argument("--out-assignees", type=Path, default=Path("data/interim/cohort_patent_assignees.parquet"))

    args = parser.parse_args()
    logger = setup_logger()

    filter_and_build_cohort(
        raw_cohort_path=args.raw_cohort,
        crosswalk_path=args.crosswalk,
        output_patents=args.out_patents,
        output_ids=args.out_ids,
        output_assignees=args.out_assignees,
        logger=logger,
    )


if __name__ == "__main__":
    main()
