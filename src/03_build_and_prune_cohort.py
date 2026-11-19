#!/usr/bin/env python3
"""
src/03_build_and_prune_cohort.py

Constructs the raw Fortune 500 patent cohort:
1. Streams asset/g_assignee_disambiguated.tsv.zip to map patent_id to matched Fortune 500 assignees.
2. Streams asset/g_patent.tsv.zip (utility patents, 2010-01-01 to 2013-12-31):
   - 2010 Grants: Flagged as is_baseline_2010 = True. Retains all 2010 patents for matched firms
     regardless of maintenance status or volume (serving as historical lag context).
   - 2011-2013 Grants: Flagged as is_baseline_2010 = False. Inner-joined with
     data/interim/eligible_12th_year_labels.parquet (must have survived Years 4 and 8,
     and reached a Stage 3 decision).
3. Saves output to data/interim/cohort_patents_raw.parquet with columns:
   patent_id, patent_date, grant_year, assignee_id, f500_company_name, industry, sector,
   is_baseline_2010, label_year12.
"""

import argparse
import logging
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("03_build_and_prune_cohort")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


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


def load_crosswalk_mapping(crosswalk_csv: Path, logger: logging.Logger) -> Tuple[Set[str], Dict[str, dict]]:
    """Loads crosswalk to create assignee_id lookup."""
    logger.info(f"Loading crosswalk from {crosswalk_csv}...")
    cw = pd.read_csv(crosswalk_csv)
    matched_aids = set(cw["assignee_id"].dropna().unique())
    aid_to_meta = cw.set_index("assignee_id")[
        ["f500_company_name", "industry", "sector"]
    ].to_dict(orient="index")
    logger.info(f"Loaded {len(matched_aids):,} unique matched assignee IDs across {cw['f500_company_name'].nunique()} F500 firms.")
    return matched_aids, aid_to_meta


def load_eligible_labels(labels_parquet: Path, logger: logging.Logger) -> Dict[str, int]:
    """Loads eligible 12th-year labels lookup dictionary: patent_id -> label_year12."""
    logger.info(f"Loading eligible 12th-year decision labels from {labels_parquet}...")
    table = pq.read_table(labels_parquet)
    df = table.to_pandas()
    label_map = dict(zip(df["patent_id"].astype(str), df["label_year12"].astype(int)))
    logger.info(f"Loaded {len(label_map):,} eligible 12th-year labels.")
    return label_map


def map_f500_patents(
    assignee_tsv: Path,
    matched_aids: Set[str],
    aid_to_meta: Dict[str, dict],
    chunksize: int,
    logger: logging.Logger,
) -> Dict[str, List[dict]]:
    """Streams g_assignee_disambiguated to map patent_id to matched Fortune 500 companies."""
    logger.info("Streaming g_assignee_disambiguated to map patent_ids to Fortune 500 assignees...")
    stream, zf, _ = resolve_file_stream(assignee_tsv)
    patent_to_assignees: Dict[str, List[dict]] = {}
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
        pbar = tqdm(desc="Scanning F500 patent assignees", unit="chunk")
        for chunk in reader:
            total_scanned += len(chunk)
            sub = chunk[chunk["assignee_id"].isin(matched_aids)]
            if len(sub) > 0:
                for _, r in sub.iterrows():
                    pid = r["patent_id"]
                    aid = r["assignee_id"]
                    meta = aid_to_meta[aid]
                    entry = {
                        "assignee_id": aid,
                        "f500_company_name": meta["f500_company_name"],
                        "industry": meta["industry"],
                        "sector": meta["sector"],
                    }
                    if pid not in patent_to_assignees:
                        patent_to_assignees[pid] = [entry]
                    else:
                        patent_to_assignees[pid].append(entry)
            pbar.update(1)
        pbar.close()
    finally:
        if hasattr(stream, "close"):
            stream.close()
        if zf is not None:
            zf.close()

    logger.info(f"Scanned {total_scanned:,} assignee rows; mapped {len(patent_to_assignees):,} distinct patent IDs to F500 firms.")
    return patent_to_assignees


def build_raw_cohort(
    patent_tsv: Path,
    patent_to_assignees: Dict[str, List[dict]],
    eligible_labels: Dict[str, int],
    output_raw_cohort: Path,
    chunksize: int,
    logger: logging.Logger,
) -> None:
    """Streams g_patent and writes cohort_patents_raw.parquet."""
    logger.info("=" * 60)
    logger.info("Building Raw Cohort (2010 Baseline + 2011-2013 Eligible 12th-Year Decisions)")
    logger.info("=" * 60)

    f500_pids = set(patent_to_assignees.keys())
    stream, zf, _ = resolve_file_stream(patent_tsv)
    output_raw_cohort.parent.mkdir(parents=True, exist_ok=True)

    raw_records = []
    total_scanned = 0
    count_2010_baseline = 0
    count_2011_2013_eligible = 0
    count_2011_2013_excluded = 0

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
        pbar = tqdm(desc="Filtering g_patent", unit="chunk")

        for chunk in reader:
            total_scanned += len(chunk)
            mask = (
                (chunk["patent_type"].str.lower() == "utility")
                & (chunk["patent_date"] >= "2010-01-01")
                & (chunk["patent_date"] <= "2013-12-31")
                & (chunk["patent_id"].isin(f500_pids))
            )
            filtered = chunk[mask]

            if len(filtered) > 0:
                for _, r in filtered.iterrows():
                    pid = r["patent_id"]
                    pdate = r["patent_date"]
                    ptitle = r.get("patent_title", "")
                    pabstract = r.get("patent_abstract", None)
                    gyear = pdate[:4]
                    assignee_list = patent_to_assignees[pid]

                    if gyear == "2010":
                        # Retain ALL 2010 patents for matched firms as baseline
                        count_2010_baseline += 1
                        for a_meta in assignee_list:
                            raw_records.append({
                                "patent_id": pid,
                                "patent_date": pdate,
                                "patent_title": ptitle,
                                "patent_abstract": pabstract,
                                "grant_year": gyear,
                                "assignee_id": a_meta["assignee_id"],
                                "f500_company_name": a_meta["f500_company_name"],
                                "industry": a_meta["industry"],
                                "sector": a_meta["sector"],
                                "is_baseline_2010": True,
                                "label_year12": pd.NA,
                            })
                    elif gyear in ["2011", "2012", "2013"]:
                        # 2011-2013: must have survived to 12th year decision
                        if pid in eligible_labels:
                            count_2011_2013_eligible += 1
                            lbl = eligible_labels[pid]
                            for a_meta in assignee_list:
                                raw_records.append({
                                    "patent_id": pid,
                                    "patent_date": pdate,
                                    "patent_title": ptitle,
                                    "patent_abstract": pabstract,
                                    "grant_year": gyear,
                                    "assignee_id": a_meta["assignee_id"],
                                    "f500_company_name": a_meta["f500_company_name"],
                                    "industry": a_meta["industry"],
                                    "sector": a_meta["sector"],
                                    "is_baseline_2010": False,
                                    "label_year12": lbl,
                                })
                        else:
                            count_2011_2013_excluded += 1

            pbar.update(1)
        pbar.close()

    finally:
        if hasattr(stream, "close"):
            stream.close()
        if zf is not None:
            zf.close()

    logger.info("Deduplicating and assembling Parquet table...")
    df_raw = pd.DataFrame(raw_records).drop_duplicates()
    df_raw["patent_id"] = df_raw["patent_id"].astype("string")
    df_raw["patent_date"] = df_raw["patent_date"].astype("string")
    df_raw["patent_title"] = df_raw["patent_title"].astype("string")
    df_raw["patent_abstract"] = df_raw["patent_abstract"].astype("string")
    df_raw["grant_year"] = df_raw["grant_year"].astype("string")
    df_raw["assignee_id"] = df_raw["assignee_id"].astype("string")
    df_raw["f500_company_name"] = df_raw["f500_company_name"].astype("string")
    df_raw["industry"] = df_raw["industry"].astype("string")
    df_raw["sector"] = df_raw["sector"].astype("string")
    df_raw["is_baseline_2010"] = df_raw["is_baseline_2010"].astype("bool")
    df_raw["label_year12"] = df_raw["label_year12"].astype("Int64")

    arrow_table = pa.Table.from_pandas(df_raw, preserve_index=False)
    pq.write_table(arrow_table, output_raw_cohort, compression="snappy")

    logger.info("-" * 60)
    logger.info("Raw Cohort Construction Complete:")
    logger.info(f"  Total patents scanned:               {total_scanned:,}")
    logger.info(f"  2010 Baseline patents retained:      {count_2010_baseline:,}")
    logger.info(f"  2011-2013 Eligible Year 12 retained: {count_2011_2013_eligible:,}")
    logger.info(f"  2011-2013 Ineligible patents excluded:{count_2011_2013_excluded:,}")
    logger.info(f"  Total records in cohort_patents_raw: {len(df_raw):,}")
    logger.info(f"  Saved raw cohort to:                 {output_raw_cohort} ({output_raw_cohort.stat().st_size / (1024**2):.2f} MB)")
    logger.info("-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build and prune raw Fortune 500 patent cohort")
    parser.add_argument("--crosswalk-csv", type=Path, default=Path("data/interim/f500_2012_assignee_crosswalk.csv"))
    parser.add_argument("--labels-parquet", type=Path, default=Path("data/interim/eligible_12th_year_labels.parquet"))
    parser.add_argument("--assignee-tsv", type=Path, default=Path("asset/g_assignee_disambiguated.tsv.zip"))
    parser.add_argument("--patent-tsv", type=Path, default=Path("asset/g_patent.tsv.zip"))
    parser.add_argument("--output-raw", type=Path, default=Path("data/interim/cohort_patents_raw.parquet"))
    parser.add_argument("--chunksize", type=int, default=250_000)

    args = parser.parse_args()
    logger = setup_logger()
    t_start = time.time()

    matched_aids, aid_to_meta = load_crosswalk_mapping(args.crosswalk_csv, logger)
    eligible_labels = load_eligible_labels(args.labels_parquet, logger)
    patent_to_assignees = map_f500_patents(args.assignee_tsv, matched_aids, aid_to_meta, args.chunksize, logger)

    build_raw_cohort(
        patent_tsv=args.patent_tsv,
        patent_to_assignees=patent_to_assignees,
        eligible_labels=eligible_labels,
        output_raw_cohort=args.output_raw,
        chunksize=args.chunksize,
        logger=logger,
    )

    logger.info(f"Step 3 completed in {time.time() - t_start:.2f} seconds.")


if __name__ == "__main__":
    main()
