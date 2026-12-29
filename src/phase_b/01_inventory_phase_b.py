#!/usr/bin/env python3
"""
src/phase_b/01_inventory_phase_b.py

Phase B - Step 1: Data Schema & Compute Environment Inventory
Inspects actual columns, sample rows, and availability of:
  1. asset/ files (application_data.csv.zip, transactions.csv.zip, event_codes.csv.zip,
     patent_claims_fulltext.dta.zip, patent_bigquery_lai_features.csv,
     g_inventor_disambiguated.tsv.zip, g_cpc_current.tsv.zip, g_us_patent_citation.tsv.zip,
     g_rel_app_text.tsv.zip, g_assignee_disambiguated.tsv.zip, etc.)
  2. data/interim/ files (cohort_patents.parquet, filtered_us_citations.parquet,
     filtered_cpc.parquet, filtered_patent_claims.parquet, filtered_rel_app_text.parquet,
     filtered_transactions.parquet, filtered_cohort_app_numbers.parquet, etc.)
  3. Specific Phase B signal availability:
     - Examiner vs. applicant citation flag (e.g. citation_category)
     - Patent continuity / parent-child links (CON/DIV/CIP, family/application dates)
     - Claim-level structure (claim_num, claim_text, dependent/independent flags)
     - Title / abstract text
     - Assignee disambiguated history
  4. Compute environment: CUDA GPU, VRAM, CPU cores, system RAM, installed ML/NLP packages.

Outputs:
  - data/processed/phase_b/inventory_report.json
"""

import argparse
import json
import logging
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("01_inventory_phase_b")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    return logger


def inspect_zip_or_table(path: Path, sep: str = ",", nrows: int = 5) -> Dict[str, Any]:
    info: Dict[str, Any] = {"exists": path.exists(), "size_mb": round(path.stat().st_size / (1024**2), 2) if path.exists() else 0.0}
    if not path.exists():
        return info
    try:
        name_l = path.name.lower()
        if name_l.endswith(".parquet"):
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            info["num_rows"] = pf.metadata.num_rows
            info["columns"] = pf.schema_arrow.names
            sample = pf.read_row_group(0).to_pandas().head(nrows)
            info["sample"] = sample.astype(str).to_dict(orient="records")
        elif name_l.endswith(".dta.zip"):
            with zipfile.ZipFile(path) as zf:
                inner = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")][0]
                zi = zf.getinfo(inner)
                info["zip_inner"] = inner
                info["uncompressed_mb"] = round(zi.file_size / (1024**2), 2)
                info["note"] = "Skipped full .dta.zip decompression during inventory; cohort rows cached in data/interim/filtered_patent_claims.parquet"
        elif name_l.endswith(".zip"):
            with zipfile.ZipFile(path) as zf:
                inner = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")][0]
                info["zip_inner"] = inner
                inner_sep = "\t" if ".tsv" in inner.lower() else sep
                with zf.open(inner) as f:
                    sample = pd.read_csv(f, sep=inner_sep, nrows=nrows, dtype=str)
                    info["columns"] = sample.columns.tolist()
                    info["sample"] = sample.astype(str).to_dict(orient="records")
        else:
            file_sep = "\t" if ".tsv" in name_l else sep
            sample = pd.read_csv(path, sep=file_sep, nrows=nrows, dtype=str)
            info["columns"] = sample.columns.tolist()
            info["sample"] = sample.astype(str).to_dict(orient="records")
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def check_compute_env() -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
    }
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    env["ram_total_gb"] = round(kb / (1024**2), 2)
                elif line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    env["ram_available_gb"] = round(kb / (1024**2), 2)
    except Exception:
        pass

    pkgs = {}
    for pkg in ["torch", "transformers", "sentence_transformers", "sklearn", "lightgbm", "xgboost", "faiss", "numpy", "pandas", "pyarrow", "scipy"]:
        try:
            m = __import__(pkg)
            pkgs[pkg] = {"installed": True, "version": getattr(m, "__version__", "ok")}
        except Exception as e:
            pkgs[pkg] = {"installed": False, "error": f"{type(e).__name__}: {e}"}
    env["packages"] = pkgs

    if pkgs.get("torch", {}).get("installed"):
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        env["cuda_available"] = cuda_ok
        env["cuda_device_count"] = int(torch.cuda.device_count()) if cuda_ok else 0
        if cuda_ok:
            env["cuda_devices"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2),
                }
                for i in range(torch.cuda.device_count())
            ]
    else:
        env["cuda_available"] = False
    return env


def main():
    parser = argparse.ArgumentParser(description="Phase B Step 1: Inventory schemas and compute environment.")
    parser.add_argument("--asset-dir", type=Path, default=Path("asset"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/phase_b"))
    args = parser.parse_args()

    logger = setup_logger()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    asset_files = [
        "application_data.csv.zip",
        "transactions.csv.zip",
        "event_codes.csv.zip",
        "patent_claims_fulltext.dta.zip",
        "patent_bigquery_lai_features.csv",
        "patent_family_size.csv",
        "patent_document_stats.csv",
        "g_patent.tsv.zip",
        "g_assignee_disambiguated.tsv.zip",
        "g_inventor_disambiguated.tsv.zip",
        "g_cpc_current.tsv.zip",
        "g_us_patent_citation.tsv.zip",
        "g_rel_app_text.tsv.zip",
        "g_application.tsv.zip",
    ]
    interim_files = [
        "cohort_patents.parquet",
        "cohort_patent_assignees.parquet",
        "filtered_application.parquet",
        "filtered_cohort_app_numbers.parquet",
        "filtered_transactions.parquet",
        "filtered_us_citations.parquet",
        "filtered_foreign_citations.parquet",
        "filtered_cpc.parquet",
        "filtered_claim_stats.parquet",
        "filtered_patent_claims.parquet",
        "filtered_rel_app_text.parquet",
        "filtered_family_size.parquet",
        "filtered_citing_grant_dates.parquet",
    ]

    logger.info("Inspecting asset/ schemas...")
    asset_info = {fn: inspect_zip_or_table(args.asset_dir / fn, nrows=3) for fn in asset_files}

    logger.info("Inspecting data/interim/ schemas...")
    interim_info = {fn: inspect_zip_or_table(args.interim_dir / fn, nrows=3) for fn in interim_files}

    # Detailed verification of the 5 Phase B data requirements
    us_cit_cols = interim_info.get("filtered_us_citations.parquet", {}).get("columns", [])
    raw_us_cit_cols = asset_info.get("g_us_patent_citation.tsv.zip", {}).get("columns", [])
    claims_cols = interim_info.get("filtered_patent_claims.parquet", {}).get("columns", [])
    raw_claims_cols = asset_info.get("patent_claims_fulltext.dta.zip", {}).get("columns", [])
    rel_cols = interim_info.get("filtered_rel_app_text.parquet", {}).get("columns", [])
    cohort_cols = interim_info.get("cohort_patents.parquet", {}).get("columns", [])

    # Check non-null citation_category & claim structure & event codes for appeals/RCE/OA/petitions
    examiner_flag_detail: Dict[str, Any] = {
        "in_filtered_us_citations": "citation_category" in us_cit_cols,
        "in_raw_g_us_patent_citation": "citation_category" in raw_us_cit_cols,
    }
    if "citation_category" in us_cit_cols:
        cit_cat = pd.read_parquet(args.interim_dir / "filtered_us_citations.parquet", columns=["citation_category"])
        examiner_flag_detail["value_counts"] = cit_cat["citation_category"].fillna("NULL").value_counts().head(10).to_dict()

    claim_detail: Dict[str, Any] = {
        "filtered_patent_claims_exists": interim_info["filtered_patent_claims.parquet"]["exists"],
        "filtered_patent_claims_columns": claims_cols,
        "raw_dta_columns": raw_claims_cols,
    }
    if interim_info["filtered_patent_claims.parquet"]["exists"]:
        import pyarrow.parquet as pq
        pf_claims = pq.ParquetFile(args.interim_dir / "filtered_patent_claims.parquet")
        fc_sample = pf_claims.read_row_group(0, columns=[c for c in claims_cols if c != "claim_txt"]).to_pandas()
        ind_col = "ind_flg" if "ind_flg" in fc_sample.columns else ("dependent" if "dependent" in fc_sample.columns else None)
        if ind_col:
            claim_detail["ind_flag_col"] = ind_col
            claim_detail["sample_ind_flag_values"] = fc_sample[ind_col].fillna("NULL").astype(str).value_counts().head(10).to_dict()
        claim_detail["unique_patents_total"] = int(pd.read_parquet(args.interim_dir / "filtered_patent_claims.parquet", columns=["patent_id"])["patent_id"].nunique())

    # Check prosecution event codes in cohort transactions
    tx_df = pd.read_parquet(args.interim_dir / "filtered_transactions.parquet")
    with zipfile.ZipFile(args.asset_dir / "event_codes.csv.zip") as zf:
        with zf.open(zf.namelist()[0]) as f:
            ec_df = pd.read_csv(f, dtype=str)
    ec_map = dict(zip(ec_df["event_cd"].fillna("").str.strip().str.upper(), ec_df["event_desc"].fillna("").str.strip()))
    tx_vc = tx_df["event_code"].fillna("").str.strip().str.upper().value_counts()
    pros_keywords = ["appeal", "rejection", "rce", "request for continued examination", "office action", "non-final", "final", "reexam", "petition", "inter partes", "trial"]
    matched_pros_codes = []
    for code, cnt in tx_vc.items():
        desc = ec_map.get(code, "")
        if any(k in desc.lower() for k in pros_keywords):
            matched_pros_codes.append({"event_code": code, "count": int(cnt), "description": desc})

    compute_env = check_compute_env()

    verification = {
        "examiner_vs_applicant_citation_flag": examiner_flag_detail,
        "continuity_parent_child_links": {
            "filtered_rel_app_text_exists": interim_info["filtered_rel_app_text.parquet"]["exists"],
            "filtered_rel_app_text_columns": rel_cols,
            "patent_bigquery_lai_features_columns": asset_info["patent_bigquery_lai_features.csv"].get("columns", []),
            "application_data_columns": asset_info["application_data.csv.zip"].get("columns", []),
        },
        "claim_level_structure": claim_detail,
        "title_abstract_text": {
            "in_cohort_patents": ("patent_title" in cohort_cols) and ("patent_abstract" in cohort_cols),
            "cohort_columns": cohort_cols,
        },
        "assignee_history": {
            "cohort_assignee_col_present": "assignee_id" in cohort_cols,
            "g_assignee_disambiguated_exists": asset_info["g_assignee_disambiguated.tsv.zip"]["exists"],
        },
        "prosecution_event_codes_sample": matched_pros_codes[:40],
    }

    report = {
        "compute_environment": compute_env,
        "phase_b_signal_verification": verification,
        "asset_schemas": asset_info,
        "interim_schemas": interim_info,
    }

    out_path = args.out_dir / "inventory_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info("=" * 75)
    logger.info("PHASE B INVENTORY SUMMARY")
    logger.info("=" * 75)
    logger.info(f"CPU cores: {compute_env.get('cpu_count')}, RAM: {compute_env.get('ram_available_gb')}/{compute_env.get('ram_total_gb')} GB")
    logger.info(f"CUDA available: {compute_env.get('cuda_available')}, devices: {compute_env.get('cuda_devices', [])}")
    for p, pinfo in compute_env["packages"].items():
        logger.info(f"  pkg {p:<22}: {pinfo.get('version', 'MISSING')}")
    logger.info(f"Examiner citation_category in filtered_us_citations: {examiner_flag_detail}")
    logger.info(f"Claim-level table (filtered_patent_claims.parquet): rows={interim_info['filtered_patent_claims.parquet'].get('num_rows')}, cols={claims_cols}")
    logger.info(f"Title/abstract in cohort_patents: {verification['title_abstract_text']['in_cohort_patents']}")
    logger.info(f"Saved full inventory to {out_path}")


if __name__ == "__main__":
    main()
