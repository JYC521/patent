# Patent Cohort Filtering & Construction Methodology

## 1. Overview & Purpose

This document specifies the end-to-end methodology used to construct, filter, and validate the **Fortune 500 Corporate Utility Patent Cohort** on the `main` branch. The pipeline transforms raw United States Patent and Trademark Office (USPTO) / PatentsView bulk datasets, USPTO Maintenance Fee Event logs, and Fortune 500 corporate metadata into clean, relational Parquet tables under [`data/interim/`](../data/interim/).

The resulting dataset serves two coupled analytical purposes:
1. **Stage-3 Year-12 Renewal Evaluation Sample (`2011–2013`, $N = 40{,}381$):** Utility patents granted to qualifying Fortune 500 firms across 9 R&D-intensive industries that survived both the 4th-year (Stage 1) and 8th-year (Stage 2) maintenance windows and faced a binary 12th-year renewal vs. abandonment decision (`label_year12` $\in \{0, 1\}$). This cohort directly feeds downstream feature extraction ([`src/04_engineer_lin_features.py`](../src/04_engineer_lin_features.py)) and predictive modeling ([`src/05_train_baseline_models.py`](../src/05_train_baseline_models.py)).
2. **Historical Lag / Baseline Context (`2010`, $N = 15{,}047$):** Utility patents granted in 2010 to the surviving firms are retained regardless of Stage-3 decision eligibility or annual volume (`is_baseline_2010 = True`, `label_year12 = <NA>`). These baseline records supply the prior-year ($t - 1$) technological portfolio vectors required for computing business strategy compatibility (`maint_compat_ipc`, `abandon_compat_ipc`) for the 2011 grant cohort without introducing future leakage or dropping 2011 observations.

---

## 2. Source Datasets

All raw inputs reside in [`asset/`](../asset/) and are streamed directly from compressed archives (`.tsv.zip` / `.csv` / `.txt`, `chunksize=250_000`) without full decompression to disk.

| Source File (`asset/`) | Origin | Granularity | Filtering & Pipeline Role |
| :--- | :--- | :--- | :--- |
| `Fortune_500_Companies.csv` | Fortune 500 historical listings (1996–2023) | Company $\times$ Year | Defines corporate universe (filtered to `year == 2012`), industry taxonomy, and modal-imputed sector labels. |
| `g_assignee_disambiguated.tsv.zip` | USPTO PatentsView | Patent $\times$ Assignee | Supplies disambiguated corporate assignees (`assignee_type in {'2', '3'}`) for entity resolution and patent-to-firm ownership mapping. |
| `g_patent.tsv.zip` | USPTO PatentsView | Patent | Primary patent registry; filters for `patent_type == 'utility'` within `2010-01-01` to `2013-12-31`, supplies grant dates, titles, and abstracts. |
| `MaintFeeEvents_20261005.txt` | USPTO Maintenance Fee Events | Patent $\times$ Event | Historical fee payment and expiration event log used to verify Year-4/Year-8 survival and assign binary Year-12 outcome (`label_year12`). |
| `MaintFeeEventsDesc_20261005.txt` | USPTO Maintenance Fee Events | Event Code | Official code dictionary mapping payment codes (`M*`, `F*`), expirations (`EXP.`), and reinstatements (`EXPX`). |
| `g_application.tsv.zip` | USPTO PatentsView | Patent | Provides `filing_date` for computing grant pendency (`approval_time`); pruned to `filtered_application.parquet`. |
| `g_cpc_current.tsv.zip` | USPTO PatentsView | Patent $\times$ CPC Code | Supplies `cpc_section`, `cpc_class`, `cpc_subclass`, `cpc_group`; pruned to `filtered_cpc.parquet` for scope, compatibility, and diversity indices. |
| `patent_document_stats.csv` | USPTO Patent Document Stats | Patent | Supplies independent (`pat_clm_ct`) and dependent (`pat_dep_clm_ct`) claim counts; pruned to `filtered_claim_stats.parquet`. |
| `g_foreign_citation.tsv.zip` | USPTO PatentsView | Patent $\times$ Foreign Ref | Non-US backward citations; pruned to `filtered_foreign_citations.parquet`. |
| `g_us_patent_citation.tsv.zip` | USPTO PatentsView | Citing $\times$ Cited Patent | US patent citation graph; pruned on `patent_id IN cohort OR citation_id IN cohort` to preserve both backward and forward citations (`filtered_us_citations.parquet`). |
| `g_other_reference.tsv.zip` | USPTO PatentsView | Patent $\times$ NPL Ref | Non-patent literature citations aggregated to `filtered_other_reference.parquet` (36,629 cohort patents with $\ge 1$ NPL). |
| `g_rel_app_text.tsv.zip` | USPTO PatentsView | Patent | Domestic continuity statements (continuation, divisional, CIP) pruned to `filtered_rel_app_text.parquet`. |
| `g_location_disambiguated.tsv.zip` | USPTO PatentsView | Location | Geographic state/country coordinates joined with `g_assignee_disambiguated.tsv.zip` (`filtered_locations.parquet`, `filtered_cohort_assignee_locations.parquet`). |
| `patent_family_size.csv` | Google Patents Public Data (BigQuery) | Evaluation Patent | Global patent family breadth (`family_size_countries`, `family_size_applications`, `major_market_index`) cached to `filtered_family_size.parquet`. |

---

## 3. Step-by-Step Filtering Criteria

### 3.1 Patent Type & Grant-Year Window
Executed in [`src/03_build_and_prune_cohort.py`](../src/03_build_and_prune_cohort.py) while streaming `asset/g_patent.tsv.zip` (`9,454,161` total patents):
- **Patent Type Filter:** `patent_type.str.lower() == "utility"` (excluding design, plant, reissue, and defensive publications).
- **Grant Date Window:** `2010-01-01 <= patent_date <= 2013-12-31`.
- Across all USPTO records in `2010–2013` (`1,073,643` total grants), **`976,870`** utility patents satisfy both conditions (`219,848` in 2010; `757,022` in 2011–2013).
- **Partitioning Rule:**
  - `grant_year == "2010"`: Flagged as `is_baseline_2010 = True`, `label_year12 = <NA>`. Retained without requiring Stage-3 eligibility so prior-year firm IPC profiles remain complete.
  - `grant_year in {"2011", "2012", "2013"}`: Flagged as `is_baseline_2010 = False` and inner-joined against `data/interim/eligible_12th_year_labels.parquet`.

### 3.2 Assignee Matching & Fortune 500 Entity Resolution
Executed in [`src/01_clean_and_match_f500.py`](../src/01_clean_and_match_f500.py):
1. **Corporate Universe (`2012`):** `asset/Fortune_500_Companies.csv` (`13,940` rows spanning 1996–2023) is filtered strictly to `year == 2012`, yielding **`499` companies** across **`72` industries**. Missing `sector` values are imputed from the modal `(industry -> sector)` mapping observed across all years.
2. **Corporate Assignee Extraction:** Streaming all `8,751,310` rows of `g_assignee_disambiguated.tsv.zip`, records are filtered to corporate entity types **`assignee_type in {'2', '3'}`** (`2` = US company/corporation, `3` = foreign company/corporation) with non-empty `disambig_assignee_organization`, deduplicating to **`511,890` unique `assignee_id`s**.
3. **Name Standardization (`clean_company_name`):** Both Fortune 500 names and disambiguated assignee organization strings are normalized by:
   - Lowercasing and replacing all ASCII punctuation with spaces.
   - Iteratively removing standard legal corporate suffixes using the regex:
     ```regex
     \b(inc|corp|corporation|co|company|ltd|limited|llc|plc|group|holdings|sa|nv|ag|lp)\b
     ```
   - Collapsing repeated whitespace and trimming leading/trailing spaces.
4. **Two-Tier Entity Resolution:**
   - **Tier 1 (Exact Match):** Exact equality on `cleaned_name`, generating **`328` crosswalk rows**.
   - **Tier 2 (High-Confidence Fuzzy Match):** For firms unmatched in Tier 1, candidate assignees containing the firm's first token as a whole word (`\b<first_token>\b`, or full `cleaned_name` if first token length `< 3`) are scored with `rapidfuzz.fuzz.token_set_ratio`. Matches require `token_set_ratio >= 90.0` **and** either token containment (`f_tokens.issubset(c_tokens)`) or `fuzz.token_sort_ratio >= 85.0`, contributing **`1,193` additional crosswalk rows**.
5. **Crosswalk Deduplication & Exclusions:** Deduplicating by `assignee_id` produces **`1,521` unique `assignee_id`s** mapped to **`389 / 499` (`78.0%`)** Fortune 500 companies in [`data/interim/f500_2012_assignee_crosswalk.csv`](../data/interim/f500_2012_assignee_crosswalk.csv). Across all years in PatentsView, these `1,521` assignees link to `1,014,129` unique patents (`129,515` utility patents in `2010–2013`: `29,155` in `2010` and `100,360` in `2011–2013`). Five multi-assignee patents in the final cohort link to two matched F500 subsidiaries (`55,433` rows in `cohort_patent_assignees.parquet` vs. `55,428` unique patents in `cohort_patents.parquet`, which deduplicates on `patent_id`). No manual firm allowlists or blocklists are hardcoded outside the algorithmic matching and industry/volume filters below.

### 3.3 Target Industry Scope & Annual Firm-Volume Filtering
To control for cross-industry heterogeneity in patenting propensity and maintain statistical representativeness per Chang (2010) and Lin (2015), [`src/02_build_f500_cohort.py`](../src/02_build_f500_cohort.py) applies two academic sampling filters while leaving the earlier all-industry overview CSVs (`overview1_*`, `overview2_*`) intact:

1. **9 OECD High / Medium-High R&D Intensity Industries:** Firms and patents are restricted to Fortune 500 industries matching the 9 target OECD R&D-intensive sectors (Galindo-Rueda & Verger, 2016):
   - *High R&D:* `Semiconductors and Other Electronic Components`, `Computers, Office Equipment`, `Network and Other Communications Equipment`, `Internet Services and Retailing`, `Pharmaceuticals`
   - *Medium-High R&D:* `Aerospace & Defense`, `Medical Products and Equipment`, `Construction and Farm Machinery`, `Chemicals`
   - This reduces the universe from `389` matched firms across `72` industries (`65,764` eligible 2011–2013 patents across `224` firms / `61` industries) to **`78` crosswalked firms** (`80` listed F500 firms; `469` `assignee_id`s), of which **`70` firms** hold **`40,539`** eligible 2011–2013 patents (out of `54,751` total 2011–2013 utility grants in those 9 industries).
2. **Annual Volume Threshold ($\ge 10$ Patents / Firm-Year) & Firm Pruning:**
   - Within the `2011–2013` 9-industry evaluation pool, patents are grouped by `(f500_company_name, grant_year)`. Any firm-year cell with `< 10` qualifying Stage-3 patents is dropped (`41` firm-year cells removed, pruning `158` patents).
   - Firms with `0` surviving patents across all three evaluation years (`2011–2013`) are completely removed, reducing active firms from **`70` to `55`** (across **`158`** surviving firm-year cells and **`40,381`** evaluation patents).
   - Only `2010` utility grants owned by those **`55` surviving firms** are retained (`15,047` patents across `53` firms that had 2010 grants), producing the final **`55,428`-patent cohort**.

### 3.4 Technology Classification / CPC Filtering Rules
- **Cohort Construction:** Individual patents are **not** excluded by CPC section; technological scope is bounded at the corporate industry level (the 9 OECD High/Medium-High R&D Fortune 500 industries). As a result, all nine USPTO CPC sections (`A` through `H`, plus `Y`) are represented across **`128` 3-digit `cpc_class` codes** and **`550` 4-digit `cpc_subclass` codes**.
- **Downstream Relational Pruning & Imputation:** [`src/03_prune_relational_tables.py`](../src/03_prune_relational_tables.py) and [`src/05_prune_relational_tables.py`](../src/05_prune_relational_tables.py) filter `asset/g_cpc_current.tsv.zip` strictly to `patent_id IN cohort_patent_ids.parquet`, producing `filtered_cpc.parquet` (**`354,098` rows**). Coverage is **`40,381 / 40,381` (`100.00%`)** on the `2011–2013` evaluation cohort and **`55,422 / 55,428` (`99.99%`)** overall (`6` baseline `2010` patents lack CPC rows and default to minimum scope `1` in [`src/04_engineer_lin_features.py`](../src/04_engineer_lin_features.py)).
- **Distribution in `filtered_cpc.parquet` (`354,098` rows):** `H` (`153,956`), `G` (`79,945`), `A` (`35,501`), `B` (`26,566`), `C` (`24,917`), `Y` (`18,258`), `F` (`13,020`), `D` (`1,029`), `E` (`906`).

### 3.5 Statutory Maintenance Label Construction (`label_year12`)
Executed in [`src/02_parse_12th_year_maintenance.py`](../src/02_parse_12th_year_maintenance.py) by streaming `asset/MaintFeeEvents_20261005.txt` (`27,447,030` lines; `2,848,155` lines across `759,157` candidate patents granted in `2011–2013`, normalizing `patent_id = parts[0].lstrip("0")`):

#### Maintenance Event Code Mappings
- **Stage 1 (Year 4) Payment Codes:** `M1551`, `M2551`, `M3551`, `M170`, `M173`, `M183`, `M273`, `M283`
- **Stage 2 (Year 8) Payment Codes:** `M1552`, `M2552`, `M3552`, `M171`, `M174`, `M184`, `M274`, `M284`
- **Stage 3 (Year 12) Payment Codes:** `M1553`, `M2553`, `M3553`, `M172`, `M175`, `M185`, `M275`, `M285`
- **Expiration Codes:** Any `event_code` beginning with `EXP` (primarily `EXP.`), **explicitly excluding `EXPX`** (*Patent Reinstated After Maintenance Fee Payment Confirmed*).

#### 12th-Year Decision Eligibility & Assignment Logic
A `2011–2013` patent is included in `eligible_12th_year_labels.parquet` **if and only if**:
1. It has at least one recorded **Stage 1 (Year 4)** payment code.
2. It has at least one recorded **Stage 2 (Year 8)** payment code.
3. It did **not** record a non-`EXPX` expiration event prior to Year 11 post-grant: `(exp_date - grant_date).days / 365.25 < 11.0`.

For eligible survivors (`485,419` US patents across `2011–2013`):
- **`label_year12 = 1` (Maintained):** At least one **Stage 3 (Year 12)** payment code is present (`315,407` US patents).
- **`label_year12 = 0` (Abandoned):** No Stage 3 payment code is present **and** at least one non-`EXPX` `EXP` event occurred at `(exp_date - grant_date).days / 365.25 >= 11.0` (`170,012` US patents).
- **Handling of Missing & Reinstated Events:**
  - *Reinstatements (`EXPX`):* Ignoring `EXPX` during expiration checks (`1,734` events in `2011–2013`) prevents temporary lapses followed by reinstatement and valid fee payment from falsely disqualifying or mislabeling a patent.
  - *Missing / Ambiguous Histories:* Patents missing Stage 1 or Stage 2 payments (`271,004`), expiring early before Year 11 (`2,519`), or showing neither a Stage-3 payment nor an `EXP` event at $\ge 11.0$ years (`215`) are excluded cleanly.
- **Note on Stage Flags (`Y1`, `Y2`, `Y3`):** Because this cohort specifically conditions on surviving Stages 1 and 2 to study the Stage 3 (`label_year12`, i.e., $Y_3$) decision, only `label_year12` is persisted in `cohort_patents.parquet` (`Y1` and `Y2` are identically `1` for all `40,381` evaluation patents by construction). In [`src/05_train_baseline_models.py`](../src/05_train_baseline_models.py), `--stage` defaults to `3` (`label_year12`) and requires `label_year4`/`label_year8` columns if earlier stages are explicitly requested. Separately, [`src/04_engineer_lin_features.py`](../src/04_engineer_lin_features.py) scans Stage 1/2/3 payment codes (including legacy `F170–F275` codes) and `EXP` for external backward-cited patents to compute `maint_backward_citations` $= (0\cdot E_1 + 1\cdot E_2 + 2\cdot E_3 + 3\cdot M)/\text{Total US Backward Citations}$, and parses `2010` baseline patent maintenance outcomes for Year-2011 strategic compatibility.

### 3.6 Temporal Cutoff Boundaries & Leakage Prevention
1. **Baseline vs. Evaluation Separation:** `is_baseline_2010 == True` separates 2010 patents from the supervised `2011–2013` pool (`is_baseline_2010 == False`). `2010` records are strictly excluded during model training and CV evaluation (`eval_mask = (~df_raw["is_baseline_2010"]) & df_raw[target_col].notna()`), serving only as prior-year ($t - 1$) context for `maint_compat_ipc` and `abandon_compat_ipc` (2010 $\to$ 2011, 2011 $\to$ 2012, 2012 $\to$ 2013).
2. **5-Year Forward Citation Horizon:** Both `num_forward_citations_5y`, `generality_index_ipc`, and `forward_self_citation_rate_5y` in `src/04_engineer_lin_features.py` are strictly time-sliced to `0 <= (citing_grant_date - focal_grant_date).days <= 1826` (5.0 years post-grant, well before the Stage-2 Year-8 and Stage-3 Year-12 windows), joining actual `citing_date` from `g_patent.tsv.zip` rather than `citation_date` (which records the cited patent's date).
3. **Preservation of Citation Edges:** `filtered_us_citations.parquet` retains any US citation edge where `patent_id IN cohort_ids OR citation_id IN cohort_ids` (`1,994,874` rows), guaranteeing complete backward and external forward citation histories prior to temporal windowing.
4. **Out-of-Year Holdout & In-Fold Preprocessing:** Under Protocol B in `src/05_train_baseline_models.py` (`2011 -> 2012` and `2012 -> 2013`), models train strictly on prior grant-year cohorts (with `RandomUnderSampler`, `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` fitted solely inside training folds/splits) and evaluate on subsequent grant years without balancing the test set.

---

## 4. Filtering Funnel & Cohort Summary

```mermaid
flowchart TD
    A["Raw USPTO Grants: 9,454,161 patents<br/>(g_patent.tsv.zip)"] --> B["Utility Grants 2010-2013: 976,870 patents<br/>(2010: 219,848 | 2011-2013: 757,022)"]
    F["Fortune 500 2012: 499 firms / 72 industries<br/>(Fortune_500_Companies.csv)"] --> G["Tier 1 Exact + Tier 2 Fuzzy Match<br/>389 firms | 1,521 corporate assignee IDs"]
    B --> C["Matched F500 2010-2013 Utility Grants<br/>129,515 patents (2010: 29,155 | 2011-2013: 100,360)"]
    G --> C
    M["MaintFeeEvents 2011-2013: 759,157 patents<br/>-> 485,419 Eligible Stage-3 Survivors"] --> D["Join Stage-3 Eligibility on 2011-2013 + Keep 2010 Baseline<br/>cohort_patents_raw: 94,919 unique patents (2010: 29,155 | 2011-2013: 65,764)"]
    C --> D
    D --> E["Filter to 9 OECD High / Med-High R&D Industries<br/>55,682 unique patents | 70 firms in 2011-2013 (40,539 eval + 15,143 baseline)"]
    E --> H["Apply >= 10 Patents/Firm-Year Rule (2011-2013)<br/>Drop 41 firm-year cells (158 eval patents) & 15 zero-patent firms"]
    H --> I["Final cohort_patents.parquet: 55,428 unique patents<br/>55 surviving firms | 9 industries"]
    I --> J["2010 Baseline Lag Context<br/>15,047 patents (53 firms, label_year12 = NA)"]
    I --> K["2011-2013 Stage-3 Evaluation Sample<br/>40,381 patents (55 firms) | Y3=1: 26,867 (66.53%) | Y3=0: 13,514 (33.47%)"]
```

### 4.1 Stage-by-Stage Funnel Counts

| Funnel Stage | Rule Applied | Unique Patents (`2010`) | Unique Patents (`2011–2013`) | Total Unique Patents | Active F500 Firms (`2011–2013`) | Industries |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **0. Raw USPTO Registry** | Full `g_patent.tsv.zip` | — | — | 9,454,161 | — | — |
| **1. Utility & Grant Window** | `patent_type == 'utility'`, `2010-01-01` to `2013-12-31` | 219,848 | 757,022 | 976,870 | — | — |
| **2. F500 Entity Resolution** | `assignee_id` in `389` matched F500 (`2012`) firms (`1,521` IDs) | 29,155 | 100,360 | 129,515 | $\le 389$ | $\le 72$ |
| **3. Stage-3 Eligibility (`2011–2013`)** | Inner join `2011–2013` with `485,419` Year-4/8 survivors; keep all `2010` | 29,155 | 65,764 | 94,919 | 224 | 61 |
| **4. 9 Target R&D Industries** | Restrict to 9 OECD High / Medium-High R&D industries (`78` matched firms) | 15,143 | 40,539 | 55,682 | 70 | 9 |
| **5. Firm-Year Volume Pruning** | Drop firm-years `< 10` in `2011–2013` (`-158`), drop firms with `0` eval patents (`-15` firms / `-96` 2010 patents) | **15,047** | **40,381** | **55,428** | **55** | **9** |

### 4.2 Class Balance Breakdown (`2011–2013` Evaluation Cohort, $N = 40{,}381$)

#### By Grant Year

| Grant Year | Cohort Role | Maintained (`label_year12 = 1`) | Abandoned (`label_year12 = 0`) | Total Patents | Maintenance Rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `2010` | Baseline / Lag Context | — (`<NA>`) | — (`<NA>`) | 15,047 | — |
| `2011` | Evaluation (Year 12) | 8,119 | 3,676 | 11,795 | 68.83% |
| `2012` | Evaluation (Year 12) | 9,274 | 4,339 | 13,613 | 68.13% |
| `2013` | Evaluation (Year 12) | 9,474 | 5,499 | 14,973 | 63.27% |
| **Evaluation Total (`2011–2013`)** | **Primary Target** | **26,867** | **13,514** | **40,381** | **66.53%** |
| **Full Cohort Total (`2010–2013`)** | **Eval + Lag** | **26,867** | **13,514** | **55,428** | — |

#### By Retained Industry (`2011–2013`, $N = 40{,}381$)

| Industry (`2012` F500 Taxonomy) | OECD R&D Tier | Surviving Firms | Eval Patents (`2011–2013`) | Maintained (`1`) | Abandoned (`0`) | Maint. Rate |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| Semiconductors and Other Electronic Components | High | 7 | 10,297 | 7,467 | 2,830 | 72.52% |
| Computers, Office Equipment | High | 5 | 8,209 | 3,963 | 4,246 | 48.28% |
| Aerospace & Defense | Medium-High | 10 | 6,793 | 5,171 | 1,622 | 76.12% |
| Network and Other Communications Equipment | High | 6 | 5,001 | 3,528 | 1,473 | 70.55% |
| Internet Services and Retailing | High / Info | 4 | 3,897 | 2,054 | 1,843 | 52.71% |
| Pharmaceuticals | High | 9 | 1,966 | 1,451 | 515 | 73.80% |
| Medical Products and Equipment | Medium-High | 4 | 1,723 | 1,254 | 469 | 72.78% |
| Construction and Farm Machinery | Medium-High | 4 | 1,279 | 1,076 | 203 | 84.13% |
| Chemicals | Medium-High | 6 | 1,216 | 903 | 313 | 74.26% |
| **Total** | — | **55** | **40,381** | **26,867** | **13,514** | **66.53%** |

---

## 5. Reproducibility

### 5.1 End-to-End Execution Commands

#### Stage A: Full Raw F500 Cohort Construction & Overview Audit
Run from the repository root to wipe/recreate `data/interim/` and `data/processed/`, generate the all-industry crosswalk and Stage-3 maintenance labels, build `cohort_patents_raw.parquet`, produce all-industry overviews, and stream-prune the raw USPTO `.tsv.zip` tables:

```bash
python3 src/01_clean_and_match_f500.py \
  --f500-csv asset/Fortune_500_Companies.csv \
  --assignee-tsv asset/g_assignee_disambiguated.tsv.zip \
  --chunksize 250000

python3 src/02_parse_12th_year_maintenance.py \
  --events-file asset/MaintFeeEvents_20261005.txt \
  --output-file data/interim/eligible_12th_year_labels.parquet \
  --grant-years 2011,2012,2013

python3 src/03_build_and_prune_cohort.py \
  --crosswalk-csv data/interim/f500_2012_assignee_crosswalk.csv \
  --labels-parquet data/interim/eligible_12th_year_labels.parquet \
  --assignee-tsv asset/g_assignee_disambiguated.tsv.zip \
  --patent-tsv asset/g_patent.tsv.zip \
  --output-raw data/interim/cohort_patents_raw.parquet \
  --chunksize 250000

python3 src/04_generate_representation_overviews.py \
  --raw-cohort data/interim/cohort_patents_raw.parquet

python3 src/05_prune_relational_tables.py \
  --asset-dir asset \
  --interim-dir data/interim \
  --cohort-ids data/interim/cohort_patent_ids.parquet \
  --chunksize 250000 \
  --table all
```

#### Stage B: 9-Industry R&D Refinement, Downstream Pruning, Features & Modeling
Run to restrict the cohort to the 9 OECD High/Medium-High R&D industries, re-prune the interim Parquet stores (while preserving `.csv` overviews), engineer the 23 Lin (2015) features, and evaluate all baseline models:

```bash
python3 src/02_build_f500_cohort.py \
  --raw-cohort data/interim/cohort_patents_raw.parquet \
  --crosswalk data/interim/f500_2012_assignee_crosswalk.csv

python3 src/03_prune_relational_tables.py \
  --interim-dir data/interim \
  --cohort-ids data/interim/cohort_patent_ids.parquet

python3 src/04_engineer_lin_features.py \
  --asset-dir asset \
  --interim-dir data/interim \
  --output-file data/processed/lin_2015_features.parquet

python3 src/05_train_baseline_models.py --stage 3
```

### 5.2 Key Outputs in `data/interim/`

| Output Path | Rows | Columns | Description |
| :--- | ---: | :--- | :--- |
| `data/interim/f500_2012_assignee_crosswalk.csv` | 1,521 | `f500_company_name, industry, sector, assignee_id, disambiguated_assignee_name, match_type` | Tier 1 & Tier 2 Fortune 500 (2012) crosswalk (`389` firms). |
| `data/interim/matched_assignee_ids.parquet` | 1,521 | `assignee_id` | Deduplicated matched corporate assignee IDs. |
| `data/interim/eligible_12th_year_labels.parquet` | 485,419 | `patent_id, label_year12` | All `2011–2013` US patents surviving Y4 & Y8 with Stage-3 outcome. |
| `data/interim/cohort_patents_raw.parquet` | 94,962 | `patent_id, patent_date, patent_title, patent_abstract, grant_year, assignee_id, f500_company_name, industry, sector, is_baseline_2010, label_year12` | Unfiltered raw F500 superset (`94,919` unique patents). |
| `data/interim/cohort_patents.parquet` | 55,428 | `patent_id, patent_date, patent_title, patent_abstract, grant_year, f500_company_name, industry, sector, is_baseline_2010, label_year12` | Final deduplicated 9-industry cohort (`15,047` lag + `40,381` eval). |
| `data/interim/cohort_patent_ids.parquet` | 55,428 | `patent_id` | Sorted unique IDs used for $O(1)$ relational pruning. |
| `data/interim/cohort_patent_assignees.parquet` | 55,433 | `patent_id, assignee_id, f500_company_name, industry, sector` | Patent-to-F500 assignee links across the `55` surviving firms (`120` IDs). |
| `data/interim/filtered_application.parquet` | 55,428 | `patent_id, filing_date` | Application filing dates (`100.00%` cohort coverage). |
| `data/interim/filtered_cpc.parquet` | 354,098 | `patent_id, cpc_section, cpc_class, cpc_subclass, cpc_group` | CPC classifications (`100.00%` eval / `99.99%` full coverage). |
| `data/interim/filtered_claim_stats.parquet` | 55,422 | `patent_id, pat_no, pat_clm_ct, pat_wrd_ct, pat_wrd_min, pat_dep_clm_ct, pat_dep_wrd_ct, pat_dep_wrd_min, pat_wrd_avg, pat_dep_wrd_avg, appl_id` | Precomputed claim/word counts. |
| `data/interim/filtered_foreign_citations.parquet` | 264,227 | `patent_id, citation_sequence, citation_application_id, citation_date, citation_category, citation_country` | Pruned foreign prior art citations. |
| `data/interim/filtered_us_citations.parquet` | 1,994,874 | `patent_id, citation_sequence, citation_patent_id, citation_id, citation_date, record_name, wipo_kind, citation_category` | Pruned US citation edges (`patent_id` or `citation_id` in cohort). |
| `data/interim/filtered_assignees.parquet` | 56,328 | `patent_id, assignee_id, disambiguated_assignee_name, assignee_type` | Full assignee rows for cohort patents. |
