#!/usr/bin/env python3
"""
src/01_clean_and_match_f500.py

Entity Resolution and Crosswalk Pipeline:
1. Clears and recreates data/interim/ and data/processed/.
2. Loads Fortune 500 (2012) corporate rankings, industries, and imputed sectors.
3. Standardizes company names via clean_company_name().
4. Streams asset/g_assignee_disambiguated.tsv.zip to extract unique corporate assignees.
5. Performs Tier 1 (Exact Match) and Tier 2 (High-Confidence Fuzzy Match via RapidFuzz).
6. Outputs:
   - data/interim/f500_2012_assignee_crosswalk.csv
   - data/interim/matched_assignee_ids.parquet
"""

import argparse
import logging
import os
import re
import shutil
import string
import sys
import time
import zipfile
from pathlib import Path
from typing import Optional, Set, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rapidfuzz import fuzz
from tqdm import tqdm


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("01_clean_and_match_f500")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def clean_company_name(name: str) -> str:
    """
    Standardizes company names:
      - Converts to lowercase.
      - Replaces punctuation with space.
      - Strips legal corporate suffixes with regex:
        \b(inc|corp|corporation|co|company|ltd|limited|llc|plc|group|holdings|sa|nv|ag|lp)\b
      - Strips whitespace.
    """
    if not isinstance(name, str):
        return ""
    text = name.lower()
    text = re.sub(r"[" + re.escape(string.punctuation) + r"]", " ", text)
    suffix_pattern = r"\b(inc|corp|corporation|co|company|ltd|limited|llc|plc|group|holdings|sa|nv|ag|lp)\b"
    prev = None
    while text != prev:
        prev = text
        text = re.sub(suffix_pattern, " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return text.strip()


def resolve_file_stream(file_path: Path) -> Tuple[object, Optional[zipfile.ZipFile], int]:
    """
    Opens a file stream from an uncompressed file or directly inside a .zip archive
    without extracting the archive to disk.
    """
    candidates = [
        file_path,
        file_path.with_suffix(""),
        file_path.with_name(file_path.name + ".zip"),
        file_path.parent / file_path.name.replace("_", " "),
        file_path.parent / (file_path.name.replace("_", " ") + ".zip"),
    ]
    for p in candidates:
        if p.exists():
            if p.suffix.lower() == ".zip":
                zf = zipfile.ZipFile(p, "r")
                inner_names = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
                if not inner_names:
                    raise FileNotFoundError(f"No valid file found inside archive: {p}")
                info = zf.getinfo(inner_names[0])
                return zf.open(inner_names[0], "r"), zf, info.file_size
            else:
                return open(p, "r", encoding="utf-8", errors="replace"), None, p.stat().st_size

    raise FileNotFoundError(f"Could not locate '{file_path}' or any zipped/uncompressed alternative.")


def wipe_and_recreate_directories(dirs: list, logger: logging.Logger) -> None:
    """Wipes and recreates output directories."""
    for d in dirs:
        d_path = Path(d)
        if d_path.exists():
            logger.info(f"Clearing existing directory: {d_path}")
            shutil.rmtree(d_path)
        d_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created fresh directory: {d_path}")


def load_fortune_500_2012(f500_path: Path, logger: logging.Logger) -> pd.DataFrame:
    """Loads Fortune 500 dataset, filters for 2012, and imputes sector from official industry taxonomy."""
    stream, zf, _ = resolve_file_stream(f500_path)
    try:
        df = pd.read_csv(stream)
    finally:
        if hasattr(stream, "close"):
            stream.close()
        if zf is not None:
            zf.close()

    # Build industry-to-sector lookup from years where both are recorded
    with_sec = df[df["sector"].notnull() & df["industry"].notnull()]
    ind_to_sec = with_sec.groupby("industry")["sector"].agg(lambda s: s.mode().iloc[0]).to_dict()

    year_col = "year" if "year" in df.columns else "Year"
    df_2012 = df[df[year_col] == 2012].copy()
    if "sector" not in df_2012.columns or df_2012["sector"].isnull().all():
        df_2012["sector"] = df_2012["industry"].map(ind_to_sec)
    else:
        df_2012["sector"] = df_2012["sector"].fillna(df_2012["industry"].map(ind_to_sec))

    name_col = "name" if "name" in df_2012.columns else "Company"
    df_2012["f500_company_name"] = df_2012[name_col].astype(str)
    df_2012["cleaned_name"] = df_2012["f500_company_name"].apply(clean_company_name)
    logger.info(f"Loaded {len(df_2012):,} Fortune 500 companies listed in 2012.")
    return df_2012


def extract_unique_corporate_assignees(
    assignee_path: Path,
    chunksize: int,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Streams g_assignee_disambiguated to extract unique corporate assignees (types 2 and 3)."""
    logger.info("Extracting unique corporate assignees from g_assignee_disambiguated...")
    stream, zf, _ = resolve_file_stream(assignee_path)
    corp_chunks = []
    total_scanned = 0

    try:
        reader = pd.read_csv(
            stream,
            sep="\t",
            chunksize=chunksize,
            dtype=str,
            quoting=1,
            keep_default_na=False,
            na_values=["", "NULL", "null", "NaN"],
        )
        pbar = tqdm(desc="Scanning corporate assignees", unit="chunk")
        for chunk in reader:
            total_scanned += len(chunk)
            mask = chunk["assignee_type"].isin(["2", "3"])
            sub = chunk[mask][["assignee_id", "disambig_assignee_organization"]].dropna()
            sub = sub[sub["disambig_assignee_organization"].str.strip() != ""]
            if len(sub) > 0:
                corp_chunks.append(sub)
            pbar.update(1)
        pbar.close()
    finally:
        if hasattr(stream, "close"):
            stream.close()
        if zf is not None:
            zf.close()

    all_corp = pd.concat(corp_chunks, ignore_index=True).drop_duplicates(subset=["assignee_id"])
    all_corp["disambiguated_assignee_name"] = all_corp["disambig_assignee_organization"].str.strip()
    all_corp["cleaned_name"] = all_corp["disambiguated_assignee_name"].apply(clean_company_name)
    all_corp = all_corp[all_corp["cleaned_name"] != ""].copy()
    logger.info(f"Scanned {total_scanned:,} assignee rows; found {len(all_corp):,} unique corporate assignees.")
    return all_corp


def perform_entity_resolution(
    df_2012: pd.DataFrame,
    assignee_df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Executes Tier 1 (Exact Match) and Tier 2 (Fuzzy Match via rapidfuzz token_set_ratio >= 90).
    Returns crosswalk with columns:
    f500_company_name, industry, sector, assignee_id, disambiguated_assignee_name, match_type
    """
    logger.info("Executing Tier 1 (Exact Name Match)...")
    t1_merged = pd.merge(
        df_2012[["f500_company_name", "industry", "sector", "cleaned_name"]],
        assignee_df[["assignee_id", "disambiguated_assignee_name", "cleaned_name"]],
        on="cleaned_name",
        how="inner",
    )
    t1_records = []
    for _, r in t1_merged.iterrows():
        t1_records.append({
            "f500_company_name": r["f500_company_name"],
            "industry": r["industry"],
            "sector": r["sector"],
            "assignee_id": r["assignee_id"],
            "disambiguated_assignee_name": r["disambiguated_assignee_name"],
            "match_type": "Tier 1 (Exact)",
        })

    matched_f500_names = set(t1_merged["f500_company_name"])
    logger.info(f"Tier 1 matched {len(matched_f500_names)} Fortune 500 companies ({len(t1_records)} crosswalk rows).")

    unmatched = df_2012[~df_2012["f500_company_name"].isin(matched_f500_names)].copy()
    logger.info(f"Executing Tier 2 (High-Confidence Fuzzy Match) for {len(unmatched)} unmatched firms...")

    t2_records = []
    pbar = tqdm(total=len(unmatched), desc="Tier 2 Fuzzy Matching", unit="firm")

    for _, row in unmatched.iterrows():
        f_name = row["f500_company_name"]
        f_clean = row["cleaned_name"]
        f_tokens = set(f_clean.split())
        if not f_tokens:
            pbar.update(1)
            continue

        first_token = f_clean.split()[0]
        token_query = first_token if len(first_token) >= 3 else f_clean

        cand_subset = assignee_df[
            assignee_df["cleaned_name"].str.contains(r"\b" + re.escape(token_query) + r"\b", regex=True, na=False)
        ]

        for _, c_row in cand_subset.iterrows():
            c_clean = c_row["cleaned_name"]
            score = fuzz.token_set_ratio(f_clean, c_clean)
            if score >= 90.0:
                c_tokens = set(c_clean.split())
                if f_tokens.issubset(c_tokens) or fuzz.token_sort_ratio(f_clean, c_clean) >= 85.0:
                    t2_records.append({
                        "f500_company_name": f_name,
                        "industry": row["industry"],
                        "sector": row["sector"],
                        "assignee_id": c_row["assignee_id"],
                        "disambiguated_assignee_name": c_row["disambiguated_assignee_name"],
                        "match_type": "Tier 2 (Fuzzy)",
                    })
        pbar.update(1)

    pbar.close()

    t2_df = pd.DataFrame(t2_records)
    t2_f500_count = t2_df["f500_company_name"].nunique() if len(t2_df) > 0 else 0
    logger.info(f"Tier 2 matched {t2_f500_count} additional firms ({len(t2_records)} crosswalk rows).")

    all_records = t1_records + t2_records
    crosswalk = pd.DataFrame(all_records).drop_duplicates(subset=["assignee_id"]).reset_index(drop=True)
    total_matched_firms = crosswalk["f500_company_name"].nunique()
    logger.info(f"Total Fortune 500 firms matched: {total_matched_firms} / {len(df_2012)} ({total_matched_firms/len(df_2012)*100:.1f}%)")
    logger.info(f"Total unique assignee IDs linked: {len(crosswalk):,}")
    return crosswalk


def main():
    parser = argparse.ArgumentParser(description="Clean and match Fortune 500 (2012) against PatentsView assignees")
    parser.add_argument("--f500-csv", type=Path, default=Path("asset/Fortune_500_Companies.csv"))
    parser.add_argument("--assignee-tsv", type=Path, default=Path("asset/g_assignee_disambiguated.tsv.zip"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--chunksize", type=int, default=250_000)

    args = parser.parse_args()
    logger = setup_logger()
    t_start = time.time()

    logger.info("=" * 60)
    logger.info("STEP 1: Fortune 500 (2012) Entity Resolution & Crosswalk")
    logger.info("=" * 60)

    # 1. Wipe and recreate output directories
    wipe_and_recreate_directories([args.interim_dir, args.processed_dir], logger)

    # 2. Load Fortune 500 (2012)
    df_2012 = load_fortune_500_2012(args.f500_csv, logger)

    # 3. Extract unique corporate assignees
    assignee_df = extract_unique_corporate_assignees(args.assignee_tsv, args.chunksize, logger)

    # 4. Perform entity resolution
    crosswalk = perform_entity_resolution(df_2012, assignee_df, logger)

    # 5. Save crosswalk CSV
    crosswalk_csv = args.interim_dir / "f500_2012_assignee_crosswalk.csv"
    crosswalk.to_csv(crosswalk_csv, index=False)
    logger.info(f"Saved audit crosswalk to: {crosswalk_csv} ({crosswalk_csv.stat().st_size / 1024:.2f} KB)")

    # 6. Export matched assignee IDs to Parquet
    matched_aids = sorted(crosswalk["assignee_id"].unique())
    matched_aids_parquet = args.interim_dir / "matched_assignee_ids.parquet"
    aids_table = pa.Table.from_pydict(
        {"assignee_id": matched_aids},
        schema=pa.schema([("assignee_id", pa.string())]),
    )
    pq.write_table(aids_table, matched_aids_parquet, compression="snappy")
    logger.info(f"Saved matched assignee IDs to: {matched_aids_parquet} ({matched_aids_parquet.stat().st_size / 1024:.2f} KB)")
    logger.info(f"Step 1 completed in {time.time() - t_start:.2f} seconds.\n")


if __name__ == "__main__":
    main()
