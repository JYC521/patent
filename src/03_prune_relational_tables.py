#!/usr/bin/env python3
"""
src/03_prune_relational_tables.py

Prunes downstream relational tables against data/interim/cohort_patent_ids.parquet
(55,428 patents across the 9 target R&D industries).

Target Relational Tables:
  1. filtered_application.parquet       (patent_id in cohort)
  2. filtered_cpc.parquet               (patent_id in cohort)
  3. filtered_claim_stats.parquet       (patent_id in cohort)
  4. filtered_foreign_citations.parquet (patent_id in cohort)
  5. filtered_us_citations.parquet      (patent_id in cohort or citation_id in cohort)
  6. filtered_assignees.parquet         (patent_id in cohort)

Strictly preserves all existing .csv files in data/interim/.
"""

import argparse
import logging
import sys
import time
import zipfile
from pathlib import Path
from typing import Optional, Set

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("03_prune_relational_tables")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def load_cohort_ids(cohort_ids_path: Path, logger: logging.Logger) -> Set[str]:
    """Loads cohort patent IDs into a high-speed Python set for O(1) membership lookups."""
    if not cohort_ids_path.exists():
        raise FileNotFoundError(f"Cohort patent IDs file not found: {cohort_ids_path}. Run 02_build_f500_cohort.py first.")
    
    logger.info(f"Loading cohort patent IDs from {cohort_ids_path}...")
    t0 = time.time()
    table = pq.read_table(cohort_ids_path, columns=["patent_id"])
    cohort_set = set(table.column("patent_id").to_pylist())
    logger.info(f"Loaded {len(cohort_set):,} unique cohort IDs in {time.time() - t0:.2f}s.")
    return cohort_set


def prune_parquet_in_place(
    table_name: str,
    file_path: Path,
    cohort_ids: Set[str],
    id_col: str = "patent_id",
    either_col: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Reads Parquet table, filters by cohort IDs, and writes back."""
    if logger is None:
        logger = setup_logger()

    t0 = time.time()
    logger.info(f"Pruning {table_name} ({file_path})...")
    df = pq.read_table(file_path).to_pandas()
    initial_rows = len(df)

    if either_col and either_col in df.columns:
        mask = df[id_col].astype(str).isin(cohort_ids) | df[either_col].astype(str).isin(cohort_ids)
    else:
        mask = df[id_col].astype(str).isin(cohort_ids)

    df_filtered = df[mask].copy()

    # Write back to temporary parquet then rename to avoid corruption
    tmp_path = file_path.with_suffix(".tmp.parquet")
    arrow_table = pa.Table.from_pandas(df_filtered, preserve_index=False)
    pq.write_table(arrow_table, tmp_path, compression="snappy")
    tmp_path.replace(file_path)

    elapsed = time.time() - t0
    logger.info(
        f"  Finished {table_name}: {initial_rows:,} -> {len(df_filtered):,} rows "
        f"({file_path.stat().st_size / (1024**2):.2f} MB) in {elapsed:.2f}s."
    )


def main():
    parser = argparse.ArgumentParser(description="Prune downstream relational tables for 9-industry cohort")
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--cohort-ids", type=Path, default=Path("data/interim/cohort_patent_ids.parquet"))

    args = parser.parse_args()
    logger = setup_logger()
    t_start = time.time()

    cohort_ids = load_cohort_ids(args.cohort_ids, logger)

    # 1. filtered_application.parquet
    app_file = args.interim_dir / "filtered_application.parquet"
    if app_file.exists():
        prune_parquet_in_place("filtered_application", app_file, cohort_ids, "patent_id", logger=logger)

    # 2. filtered_cpc.parquet
    cpc_file = args.interim_dir / "filtered_cpc.parquet"
    if cpc_file.exists():
        prune_parquet_in_place("filtered_cpc", cpc_file, cohort_ids, "patent_id", logger=logger)

    # 3. filtered_claim_stats.parquet
    claim_file = args.interim_dir / "filtered_claim_stats.parquet"
    if claim_file.exists():
        prune_parquet_in_place("filtered_claim_stats", claim_file, cohort_ids, "patent_id", logger=logger)

    # 4. filtered_foreign_citations.parquet
    foreign_file = args.interim_dir / "filtered_foreign_citations.parquet"
    if foreign_file.exists():
        prune_parquet_in_place("filtered_foreign_citations", foreign_file, cohort_ids, "patent_id", logger=logger)

    # 5. filtered_us_citations.parquet
    us_file = args.interim_dir / "filtered_us_citations.parquet"
    if us_file.exists():
        cite_col = "citation_id"
        prune_parquet_in_place("filtered_us_citations", us_file, cohort_ids, "patent_id", either_col=cite_col, logger=logger)

    # 6. filtered_assignees.parquet
    assignee_file = args.interim_dir / "filtered_assignees.parquet"
    if assignee_file.exists():
        prune_parquet_in_place("filtered_assignees", assignee_file, cohort_ids, "patent_id", logger=logger)

    logger.info("=" * 60)
    logger.info(f"All relational tables pruned successfully in {time.time() - t_start:.2f} seconds.")
    logger.info("=" * 60 + "\n")


if __name__ == "__main__":
    main()
