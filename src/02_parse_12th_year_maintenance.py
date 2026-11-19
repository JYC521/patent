#!/usr/bin/env python3
"""
src/02_parse_12th_year_maintenance.py

Parses the USPTO Maintenance Fee Events file to identify survival up to the 12th year.

Event Code Mappings:
  - Stage 1 (Year 4) Paid:  M1551, M2551, M3551, M170, M173, M183, M273, M283
  - Stage 2 (Year 8) Paid:  M1552, M2552, M3552, M171, M174, M184, M274, M284
  - Stage 3 (Year 12) Paid: M1553, M2553, M3553, M172, M175, M185, M275, M285
  - Expiration / Abandonment: EXP (starts with EXP, excluding reinstatement EXPX)

12th-Year Decision Eligibility:
  A patent faced the 12th-year decision iff:
    1. It has a recorded payment for Stage 1 (Year 4).
    2. It has a recorded payment for Stage 2 (Year 8).
    3. It did NOT expire (EXP) prior to Year 11 post-grant.

Stage 3 Target Label:
  - label_year12 = 1 (Maintained): Has a Stage 3 payment event code.
  - label_year12 = 0 (Abandoned):  Has an EXP code at Stage 3 (>= 11.5 years post-grant) and no Stage 3 payment.

Output:
  - data/interim/eligible_12th_year_labels.parquet (patent_id, label_year12)
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("02_parse_12th_year_maintenance")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


STAGE1_CODES: Set[str] = {
    "M1551", "M2551", "M3551", "M170", "M173", "M183", "M273", "M283"
}
STAGE2_CODES: Set[str] = {
    "M1552", "M2552", "M3552", "M171", "M174", "M184", "M274", "M284"
}
STAGE3_CODES: Set[str] = {
    "M1553", "M2553", "M3553", "M172", "M175", "M185", "M275", "M285"
}


def parse_maintenance_events(
    events_file: Path,
    output_file: Path,
    grant_years: Optional[Set[str]] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    if logger is None:
        logger = setup_logger()

    t_start = time.time()
    logger.info("=" * 60)
    logger.info("STEP 2: Parse 12th-Year Maintenance Fee Decisions")
    logger.info("=" * 60)
    logger.info(f"Source events file: {events_file}")
    logger.info(f"Target output file: {output_file}")
    if grant_years:
        logger.info(f"Filtering for grant years: {sorted(grant_years)}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    # In-memory accumulator for patent event histories:
    # patent_id -> { "grant_date": str, "s1": bool, "s2": bool, "s3": bool, "exp_events": list[str] }
    patents_data: Dict[str, dict] = {}
    total_lines = 0
    matched_lines = 0

    logger.info("Streaming maintenance events...")
    with open(events_file, "r", encoding="utf-8", errors="ignore") as fp:
        pbar = tqdm(desc="Scanning maintenance events", unit="line", mininterval=1.0)
        for line in fp:
            total_lines += 1
            parts = line.strip().split()
            if len(parts) >= 7:
                grant_date_str = parts[4]
                grant_yr = grant_date_str[:4]
                if grant_years is not None and grant_yr not in grant_years:
                    pbar.update(1)
                    continue

                matched_lines += 1
                pid = parts[0].lstrip("0")
                event_date_str = parts[5]
                event_code = parts[6]

                if pid not in patents_data:
                    patents_data[pid] = {
                        "grant_date": grant_date_str,
                        "s1": False,
                        "s2": False,
                        "s3": False,
                        "exp_events": [],
                    }

                p_entry = patents_data[pid]
                if event_code in STAGE1_CODES:
                    p_entry["s1"] = True
                elif event_code in STAGE2_CODES:
                    p_entry["s2"] = True
                elif event_code in STAGE3_CODES:
                    p_entry["s3"] = True
                elif event_code.startswith("EXP") and event_code != "EXPX":
                    p_entry["exp_events"].append(event_date_str)

            pbar.update(1)
        pbar.close()

    logger.info(f"Scanned {total_lines:,} event lines; found {len(patents_data):,} candidate patents.")

    # Evaluate 12th-year decision eligibility and assign Stage 3 labels
    logger.info("Evaluating 12th-year decision eligibility and label assignments...")
    eligible_records = []
    maintained_count = 0
    abandoned_count = 0
    expired_early_count = 0
    missing_prior_stage_count = 0

    for pid, entry in patents_data.items():
        # Condition 1 & 2: Must have Stage 1 and Stage 2 payments
        if not (entry["s1"] and entry["s2"]):
            missing_prior_stage_count += 1
            continue

        try:
            g_date = datetime.strptime(entry["grant_date"], "%Y%m%d")
        except ValueError:
            continue

        # Condition 3: Did NOT expire prior to Year 11 post-grant
        expired_prior_11 = False
        for exp_str in entry["exp_events"]:
            try:
                exp_date = datetime.strptime(exp_str, "%Y%m%d")
                years_diff = (exp_date - g_date).days / 365.25
                if years_diff < 11.0:
                    expired_prior_11 = True
                    break
            except ValueError:
                continue

        if expired_prior_11:
            expired_early_count += 1
            continue

        # Stage 3 target label evaluation:
        if entry["s3"]:
            eligible_records.append({"patent_id": pid, "label_year12": 1})
            maintained_count += 1
        else:
            # Check for Stage 3 expiration (>= 11.5 years post-grant)
            has_s3_exp = False
            for exp_str in entry["exp_events"]:
                try:
                    exp_date = datetime.strptime(exp_str, "%Y%m%d")
                    years_diff = (exp_date - g_date).days / 365.25
                    if years_diff >= 11.0:
                        has_s3_exp = True
                        break
                except ValueError:
                    continue

            if has_s3_exp:
                eligible_records.append({"patent_id": pid, "label_year12": 0})
                abandoned_count += 1

    df_eligible = pd.DataFrame(eligible_records)
    df_eligible["patent_id"] = df_eligible["patent_id"].astype("string")
    df_eligible["label_year12"] = df_eligible["label_year12"].astype("int64")

    # Save to Parquet
    arrow_table = pa.Table.from_pandas(df_eligible, preserve_index=False)
    pq.write_table(arrow_table, output_file, compression="snappy")

    elapsed = time.time() - t_start
    total_eligible = len(df_eligible)
    logger.info("-" * 60)
    logger.info(f"12th-Year Decision Parsing Complete:")
    logger.info(f"  Total eligible 12th-year patents: {total_eligible:,}")
    logger.info(f"    - Maintained (label_year12 = 1): {maintained_count:,} ({maintained_count/total_eligible*100:.2f}%)" if total_eligible > 0 else "")
    logger.info(f"    - Abandoned  (label_year12 = 0): {abandoned_count:,} ({abandoned_count/total_eligible*100:.2f}%)" if total_eligible > 0 else "")
    logger.info(f"  Excluded (missing Stage 1/2):     {missing_prior_stage_count:,}")
    logger.info(f"  Excluded (expired prior to Yr 11):{expired_early_count:,}")
    logger.info(f"  Saved eligible labels to:         {output_file} ({output_file.stat().st_size / (1024**2):.2f} MB)")
    logger.info(f"  Runtime:                          {elapsed:.2f} seconds")
    logger.info("-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Parse 12th-year maintenance fee decision labels")
    parser.add_argument(
        "--events-file",
        type=Path,
        default=Path("asset/MaintFeeEvents_20261005.txt"),
        help="Path to USPTO maintenance fee events file",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("data/interim/eligible_12th_year_labels.parquet"),
        help="Path for eligible 12th-year labels Parquet table",
    )
    parser.add_argument(
        "--grant-years",
        type=str,
        default="2011,2012,2013",
        help="Comma-separated grant years to filter for",
    )

    args = parser.parse_args()
    logger = setup_logger()

    years_set = set(y.strip() for y in args.grant_years.split(",") if y.strip())
    parse_maintenance_events(
        events_file=args.events_file,
        output_file=args.output_file,
        grant_years=years_set,
        logger=logger,
    )


if __name__ == "__main__":
    main()
