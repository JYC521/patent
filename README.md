# Multi-Stage Patent Renewal Prediction

Predicting utility patent maintenance fee renewals across statutory USPTO stages using historical bibliometric records and tabular machine learning models.

---

## 1. Project Overview & Research Context

Utility patents granted by the United States Patent and Trademark Office (USPTO) require maintenance fee payments to remain in force across three statutory windows:
- **Stage 1 (4th Year)**: Window opens at 3.5 years, deadline at 4.0 years.
- **Stage 2 (8th Year)**: Window opens at 7.5 years, deadline at 8.0 years.
- **Stage 3 (12th Year)**: Window opens at 11.5 years, deadline at 12.0 years.

Failure to pay results in patent abandonment and permanent expiration.

### Core Objectives
1. **Target High / Medium-High R&D Cohort**: Restrict analysis to utility patents granted between **January 1, 2010 and December 31, 2013** belonging to **Fortune 500 companies (2012 ranking)** operating in 9 key R&D-intensive industries.
2. **12th-Year Maintenance Decision Focus**: Restrict primary evaluation sample to utility patents granted between **January 1, 2011 and December 31, 2013** that survived both Stage 1 (Year 4) and Stage 2 (Year 8) maintenance payments and faced the critical 12th-year renewal decision (`label_year12` $\in \{0, 1\}$).
3. **Historical Lag / Baseline Preservation**: Retain qualifying **2010 utility patents** of the surviving firms in the interim store (`is_baseline_2010 = True`) to serve as baseline/lag context for prior-year strategic and technological compatibility features.
4. **Replicate Lin (2015) 23 Bibliometric Features**: Implement all 23 feature variables across the 7 dimensions defined by Pei-Yu Lin (2015) (Business Strategy, Commercialization, Patent Family, Citations, Patent Defensiveness, Technology Type, Future R&D, and Industry).
5. **Leakage Prevention**: Strictly enforce time-slicing at each stage cutoff (3.5y, 7.5y, 11.5y) so no downstream forward citations or events leak into feature matrices.

---

## 2. Dataset Selection Methodology

Building upon the representativeness criteria established in prior literature (Chang, 2010; Lin, 2015), which requires at least three Fortune Global 500 firms per industry and a minimum of 10 patents per firm annually, we further refine our sample to reflect industries where intellectual property management is crucial, as patents may encounter systematic distortions due to different influencing factors (Ernst, 2001; see also Bessen, 2008; Cohen et al., 2000). Guided by the OECD classification of economic activities based on R&D intensity (Galindo-Rueda & Verger, 2016), we retain the industries categorized under the High and Medium-High R&D intensity groups. Moreover, industries with comparatively low patent counts are also excluded to avoid sample fragmentation.

### Retained Industries (9 Sectors):
1. **Semiconductors and Other Electronic Components** (High R&D)
2. **Computers, Office Equipment** (High R&D)
3. **Aerospace & Defense** (Medium-High R&D)
4. **Network and Other Communications Equipment** (High R&D)
5. **Internet Services and Retailing** (High R&D / Information Services)
6. **Pharmaceuticals** (High R&D)
7. **Medical Products and Equipment** (Medium-High R&D)
8. **Construction and Farm Machinery** (Medium-High R&D)
9. **Chemicals** (Medium-High R&D)

### Industry Representation Summary (2011–2013 Evaluation Cohort)
Every retained industry satisfies the academic threshold of $\ge 3$ active firms and $\ge 10$ patents per firm annually:

| Industry | Surviving Companies | Total Evaluation Patents | Avg Patents / Company | R&D Intensity Tier |
| :--- | :---: | :---: | :---: | :--- |
| **Semiconductors and Other Electronic Components** | 7 | 10,297 | 1,471.0 | High R&D |
| **Computers, Office Equipment** | 5 | 8,209 | 1,641.8 | High R&D |
| **Aerospace & Defense** | 10 | 6,793 | 679.3 | Medium-High R&D |
| **Network and Other Communications Equipment** | 6 | 5,002 | 833.7 | High R&D |
| **Internet Services and Retailing** | 4 | 3,897 | 974.2 | High R&D / Information |
| **Pharmaceuticals** | 9 | 1,966 | 218.4 | High R&D |
| **Medical Products and Equipment** | 4 | 1,723 | 430.8 | Medium-High R&D |
| **Construction and Farm Machinery** | 4 | 1,279 | 319.8 | Medium-High R&D |
| **Chemicals** | 6 | 1,216 | 202.7 | Medium-High R&D |
| **Total** | **55** | **40,381** | **734.2** | — |

---

## 3. Repository Architecture

```
patent/
│
├── asset/                                        # Raw data; large files excluded from Git
│   ├── Fortune_500_Companies.csv                 # Corporate rankings, sectors, and industries (1996–2023)
│   ├── g_patent.tsv.zip                          # Patent grant dates, types, titles, abstracts
│   ├── g_assignee_disambiguated.tsv.zip          # Assignee IDs, organizations, and entity types
│   ├── g_application.tsv.zip                     # Application filing dates (for approval lag)
│   ├── g_cpc_current.tsv.zip                     # CPC technology classification hierarchy
│   ├── patent_document_stats.csv                 # Precomputed independent/dependent claim statistics
│   ├── g_foreign_citation.tsv.zip                # Non-US prior art citation records
│   ├── g_us_patent_citation.tsv.zip              # US patent citation pairs and citation velocities
│   ├── MaintFeeEvents_20261005.txt               # USPTO maintenance fee event histories
│   └── MaintFeeEventsDesc_20261005.txt           # Maintenance fee event codes and descriptions
│
├── data/
│   ├── interim/                                  # Filtered Parquet tables & crosswalks (gitignored)
│   │   ├── f500_2012_assignee_crosswalk.csv      # Audit crosswalk connecting F500 firms to PatentsView IDs
│   │   ├── matched_assignee_ids.parquet          # Matched assignee ID lookup filter
│   │   ├── eligible_12th_year_labels.parquet     # Patents surviving Y4 & Y8 with Stage 3 decisions
│   │   ├── cohort_patents_raw.parquet            # Unfiltered raw cohort (2010 baseline + 2011-2013 Year 12)
│   │   ├── cohort_patents.parquet                # Filtered cohort (55,428 utility patents)
│   │   ├── cohort_patent_ids.parquet             # Isolated unique patent IDs for lookup (55,428 IDs)
│   │   ├── cohort_patent_assignees.parquet       # Patent-to-company relational links (55,433 rows)
│   │   ├── filtered_application.parquet          # Filing dates for cohort (55,428 rows)
│   │   ├── filtered_cpc.parquet                  # CPC classification hierarchy for cohort (354,098 rows)
│   │   ├── filtered_claim_stats.parquet          # Claim and document statistics for cohort (55,422 rows)
│   │   ├── filtered_foreign_citations.parquet    # Non-US citations for cohort (264,227 rows)
│   │   ├── filtered_us_citations.parquet         # Forward & backward US citations (1,994,874 rows)
│   │   ├── filtered_assignees.parquet            # Disambiguated assignee records for cohort (56,328 rows)
│   │   ├── overview1_company_distribution_raw.csv# Overview 1 company breakdown by year
│   │   ├── overview1_industry_distribution_raw.csv# Overview 1 sector & industry breakdown
│   │   ├── overview2_company_distribution_filtered.csv # Overview 2 company breakdown (filtered)
│   │   └── overview2_industry_distribution_filtered.csv# Overview 2 sector & industry breakdown (filtered)
│   │
│   └── processed/                                # Engineered feature datasets & models
│       ├── lin_2015_features.parquet             # Full 23 Lin (2015) features across 7 dimensions (55,428 rows)
│       ├── model_evaluation_results.csv          # Tabular baseline evaluation summary (108 experimental runs)
│       └── model_evaluation_cv_folds.csv         # Tabular individual CV fold metrics (180 fold records)
│
├── src/                                          # Data engineering & feature pipeline
│   ├── 01_clean_and_match_f500.py                # F500 entity resolution & PatentsView crosswalk
│   ├── 02_build_f500_cohort.py                   # Filters cohort strictly to 9 target R&D industries
│   ├── 03_prune_relational_tables.py             # Stream-filters auxiliary USPTO relational tables
│   ├── 04_engineer_lin_features.py               # Extracts 23 Lin (2015) features across 7 dimensions
│   ├── 05_train_baseline_models.py               # Trains & benchmarks Chang/Lin baselines and modern GBDTs
│   ├── 02_parse_12th_year_maintenance.py         # Historical USPTO fee event parser
│   ├── 03_build_and_prune_cohort.py              # Raw cohort builder (superset)
│   └── 04_generate_representation_overviews.py   # Overview generator
│
├── doc/                                          # Research literature & methodology reference PDFs
│   ├── 運用資料探勘技術協助專利維護決策 - 張景敦.pdf (Chang, 2010)
│   └── 以分類強化方法協助專利維護決策之制定 - 林蓓妤.pdf (Lin, 2015)
│
├── requirements.txt                              # Python environment dependencies
└── README.md                                     # Project documentation
```

---

## 4. Current Dataset Inventory

All processed tables are stored in [`data/interim/`](file:///home/jyc521/Codes/patent/data/interim) and [`data/processed/`](file:///home/jyc521/Codes/patent/data/processed).

| Table Name | Row Count | Columns | File Size | Description |
| :--- | :---: | :---: | :---: | :--- |
| `cohort_patents.parquet` | **55,428** | 10 | 2.25 MB | Filtered cohort (`patent_id`, `patent_date`, `patent_title`, `patent_abstract`, `grant_year`, `f500_company_name`, `industry`, `sector`, `is_baseline_2010`, `label_year12`) |
| `cohort_patent_ids.parquet` | **55,428** | 1 | 0.36 MB | Hash lookup set of unique cohort patent IDs |
| `cohort_patent_assignees.parquet` | **55,433** | 5 | 0.43 MB | Relational links: `patent_id`, `assignee_id`, `f500_company_name`, `industry`, `sector` |
| `filtered_application.parquet` | **55,428** | 2 | 0.48 MB | Application filing dates (`patent_id`, `filing_date`) (100% coverage) |
| `filtered_cpc.parquet` | **354,098** | 5 | 2.28 MB | CPC classification hierarchy (`cpc_section`, `cpc_class`, `cpc_subclass`, `cpc_group`) |
| `filtered_claim_stats.parquet` | **55,422** | 11 | 1.81 MB | Claim statistics and metrics (`pat_clm_ct`, `pat_wrd_ct`, `pat_dep_clm_ct`, etc.) |
| `filtered_foreign_citations.parquet` | **264,227** | 6 | 3.41 MB | Non-US prior art citations |
| `filtered_us_citations.parquet` | **1,994,874** | 8 | 36.54 MB | Forward & backward US citation graph edges |
| `filtered_assignees.parquet` | **56,328** | 4 | 0.59 MB | Disambiguated assignee metadata for cohort patents |
| `lin_2015_features.parquet` | **55,428** | 28 | 1.64 MB | Full 23 Lin (2015) features across 7 dimensions + cohort metadata |
| `model_evaluation_results.csv` | **108** | 18 | 29 KB | Comprehensive summary metrics across Protocol A & B under Natural and Balanced regimes |
| `model_evaluation_cv_folds.csv` | **180** | 17 | 45 KB | Granular fold-level evaluation records for 10-fold CV (10 folds × 9 models × 2 regimes) |
| `f500_2012_assignee_crosswalk.csv` | **1,521** | 7 | 0.20 MB | Preserved audit crosswalk connecting 389 F500 firms to PatentsView assignees |

---

## 5. Lin (2015) 23 Features across 7 Dimensions

All 23 bibliometric feature variables from Pei-Yu Lin (2015) are extracted and saved to [`data/processed/lin_2015_features.parquet`](file:///home/jyc521/Codes/patent/data/processed/lin_2015_features.parquet).

### Descriptive Statistics (2011–2013 Primary Evaluation Sample, $N = 40,381$)

| Dimension | Feature Name | Mean | Std | Min | Median | Max | Definition & Operationalization |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Business Strategy** | `maint_compat_ipc` | 0.1889 | 0.1734 | 0.0000 | 0.1234 | 0.8667 | Cosine similarity between focal patent's IPC vector and maintained patents of same firm in $t-1$ |
| | `abandon_compat_ipc` | 0.1817 | 0.1747 | 0.0000 | 0.1157 | 0.9082 | Cosine similarity between focal patent's IPC vector and abandoned patents of same firm in $t-1$ |
| **Commercialization** | `patent_scope_ipc` | 1.9373 | 1.2318 | 1.0000 | 2.0000 | 24.0000 | Count of unique 4-digit IPC classification codes (CPC subclasses) |
| | `patent_scope_uspc` | 1.6328 | 0.9436 | 1.0000 | 1.0000 | 14.0000 | Count of unique 3-digit main technology classes (CPC classes) |
| **Patent Family** | `family_size_countries` | 3.5690 | 4.2265 | 1.0000 | 2.0000 | 53.0000 | Count of unique country codes in family (BigQuery global patent family) |
| | `family_size_applications` | 6.2841 | 12.9374 | 1.0000 | 3.0000 | 395.0000 | Total count of global patent family applications protecting invention |
| | `major_market_index` | 0.5392 | 0.2712 | 0.3333 | 0.3333 | 1.0000 | Proportion of filings across USPTO, EPO, and JPO ($\frac{\text{US} + \text{EP} + \text{JP}}{3.0}$) |
| **Citations** | `num_backward_citations` | 26.7263 | 60.9925 | 0.0000 | 10.0000 | 1,047.0000 | Total count of prior art citations (US backward + Foreign backward) |
| | `num_backward_citations_us`| 21.7137 | 49.9479 | 0.0000 | 8.0000 | 937.0000 | Count of US prior art patent citations |
| | `science_linkage_index` | 10.1726 | 29.3440 | 0.0000 | 2.0000 | 742.0000 | Count of non-patent literature (NPL) references cited |
| | `num_forward_citations_5y` | 4.0958 | 9.9177 | 0.0000 | 1.0000 | 661.0000 | Count of forward citations received within 5 years of grant date |
| **Defensiveness** | `num_claims` | 20.0922 | 10.5847 | 1.0000 | 20.0000 | 222.0000 | Total number of claims ($\text{independent} + \text{dependent}$) |
| | `num_independent_claims` | 3.2449 | 2.1249 | 1.0000 | 3.0000 | 63.0000 | Number of independent claims from patent document statistics |
| | `approval_time` | 1,297.13 | 682.38 | 96.0000 | 1,198.00 | 8,012.00 | Grant pendency lag in days ($\text{grant\_date} - \text{filing\_date}$) |
| **Technology Type** | `originality_index_ipc` | 0.4237 | 0.2906 | 0.0000 | 0.4959 | 0.9529 | Herfindahl dispersion of backward citations across technology classes: $1 - \sum (B_c / B)^2$ |
| | `generality_index_ipc` | 0.1728 | 0.2570 | 0.0000 | 0.0000 | 0.9083 | Herfindahl dispersion of 5-year forward citations across classes: $1 - \sum (F_c / F)^2$ |
| | `cited_half_life` | 9.7323 | 6.4759 | 0.0000 | 8.9800 | 107.6000 | Median age of backward-cited patents ($\text{focal date} - \text{cited date}$) in years |
| | `maint_backward_citations`| 2.1166 | 0.7694 | 0.0000 | 2.3137 | 3.0000 | Weighted survival index: $\frac{0 \cdot E_1 + 1 \cdot E_2 + 2 \cdot E_3 + 3 \cdot M}{\text{Total US Backward Citations}}$ |
| | `cross_state_cooperation`| 1.0117 | 0.1416 | 0.0000 | 1.0000 | 5.0000 | Count of unique assignees / location states associated with invention |
| **Future R&D** | `internal_seq_innovation` | 0.2612 | 0.4393 | 0.0000 | 0.0000 | 1.0000 | Binary indicator (1 if continuation, divisional, or CIP; 0 otherwise) |
| | `forward_self_citation_rate_5y`| 0.1622 | 0.3230 | 0.0000 | 0.0000 | 1.0000 | Proportion of 5-year forward citations originating from the same assignee |
| | `backward_self_citation_rate` | 0.1272 | 0.2180 | 0.0000 | 0.0000 | 1.0000 | Proportion of backward citations originating from the same assignee |
| **Industry** | `industry` | — | — | — | — | — | Categorical identifier representing the firm's industry sector (9 sectors) |

### Year 12 Maintenance Decision Target Distribution

Across the **40,381** utility patents in the 2011–2013 evaluation sample facing the 12th-year renewal decision:

| Outcome | Label | Count | Percentage |
| :--- | :---: | :---: | :---: |
| **Maintained (Renewed)** | `1` | 26,867 | **66.53%** |
| **Abandoned (Lapsed)** | `0` | 13,514 | **33.47%** |
| **Total Evaluation Sample** | — | **40,381** | **100.00%** |

---

## 6. Baseline Models & Empirical Evaluation (`src/05_train_baseline_models.py`)

We implemented and rigorously benchmarked the traditional machine learning baselines established in the patent renewal literature (Chang, 2010; Lin, 2015) alongside modern competitive tree ensembles:
- **Decision Tree (C4.5 equivalent)**: `DecisionTreeClassifier(criterion='entropy', min_samples_leaf=5, random_state=42)`
- **Bagging Decision Tree**: `BaggingClassifier(estimator=DecisionTree, n_estimators=15)` (Chang, 2010)
- **Gaussian Naive Bayes**: `GaussianNB()`
- **Bagging Naive Bayes**: `BaggingClassifier(estimator=GaussianNB, n_estimators=15)` (Lin, 2015)
- **Support Vector Machine (RBF kernel)**: `SVC(kernel='rbf', probability=True, cache_size=1000)`
- **Bagging SVM**: `BaggingClassifier(estimator=SVC, n_estimators=15, max_samples=2000)` (Chang, 2010; Lin, 2015)
- **Random Forest**: `RandomForestClassifier(n_estimators=200, random_state=42)`
- **LightGBM**: `LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42)`
- **XGBoost**: `XGBClassifier(n_estimators=200, learning_rate=0.05, eval_metric='logloss', random_state=42)`

### Experimental Evaluation Protocols
1. **Protocol A: 10-Fold Stratified Cross-Validation**: Evaluated across the pooled 2011–2013 cohort ($N = 40,381$). Preprocessors (`SimpleImputer` + `StandardScaler` for numeric; `OneHotEncoder` for industry) are fit strictly on training folds to prevent data leakage.
2. **Protocol B: Temporal Out-of-Year Holdout Evaluation**: Strict temporal split replicating Lin (2015):
   - **Experiment 1 (2011 $\rightarrow$ 2012)**: Train on 2011 ($N = 11,795$, 80/20 internal validation split), evaluate on 2012 holdout ($N = 13,613$).
   - **Experiment 2 (2012 $\rightarrow$ 2013)**: Train on 2012 ($N = 13,613$, 80/20 internal validation split), evaluate on 2013 holdout ($N = 14,973$).
3. **Sampling Regimes**:
   - **Condition 1 (Natural Distribution)**: Empirical class distribution (~66.5% Maintained vs. 33.5% Abandoned).
   - **Condition 2 (Balanced 1:1 Sampling)**: Downsample majority class (Maintained) to match minority class (Abandoned) strictly on the training set using native `RandomUnderSampler`. **Test sets are NEVER balanced** and evaluate against the true distribution.

### Empirical Findings

#### Table 1: Base Learners vs. Bagging Ensembles (Protocol A: 10-Fold CV)
*Validating the variance reduction theorem of Breiman (1996), Chang (2010), and Lin (2015):*

| Condition | Base Model | Bagged Model | Base Acc | Bag Acc | Acc $\Delta$ | Base AUC | Bag AUC | AUC $\Delta$ | Macro F1 $\Delta$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Natural** | Decision Tree | Bagging DT | 0.6394 | **0.7155** | **+0.0761** | 0.6326 | **0.7346** | **+0.1020** | +0.0510 |
| **Natural** | Naive Bayes | Bagging NB | 0.6493 | 0.6476 | -0.0017 | 0.6392 | **0.6416** | +0.0025 | -0.0005 |
| **Natural** | SVM (RBF) | Bagging SVM | 0.6935 | 0.6906 | -0.0029 | 0.6892 | **0.7000** | +0.0108 | -0.0363 |
| **Balanced** | Decision Tree | Bagging DT | 0.5986 | **0.6715** | **+0.0729** | 0.6346 | **0.7282** | **+0.0936** | +0.0698 |
| **Balanced** | Naive Bayes | Bagging NB | 0.5891 | 0.5886 | -0.0005 | 0.6389 | **0.6415** | +0.0026 | -0.0005 |
| **Balanced** | SVM (RBF) | Bagging SVM | 0.6570 | **0.6591** | +0.0021 | 0.6963 | **0.6993** | +0.0029 | +0.0026 |

> [!NOTE]
> Bagging an unstable base learner like C4.5 Decision Tree yields an extraordinary boost in performance (+7.61% accuracy, +0.1020 ROC-AUC), perfectly replicating Chang (2010). For stable classifiers (Gaussian NB), bagging provides modest variance reduction.

#### Table 2: Natural vs. Balanced Sampling (Protocol A: 10-Fold CV)
*Trade-off analysis: Overcoming majority class bias to identify Abandoned Patents (Class 0):*

| Model | Regime | Accuracy | Macro F1 | Recall (Abandon) | Precision (Abandon) | Recall (Maintain) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DecisionTree** | Natural | 0.6394 | 0.5974 | 0.4728 | 0.4623 | 0.7232 | 0.6326 |
| | Balanced | 0.5986 | 0.5837 | **0.6115** (+13.9%) | 0.4299 | 0.5921 | 0.6346 |
| **Bagging_DT** | Natural | 0.7155 | 0.6484 | 0.4165 | 0.6099 | 0.8659 | 0.7346 |
| | Balanced | 0.6715 | 0.6535 | **0.6628** (+24.6%) | 0.5071 | 0.6758 | 0.7282 |
| **NaiveBayes** | Natural | 0.6493 | 0.6202 | 0.5567 | 0.4798 | 0.6959 | 0.6392 |
| | Balanced | 0.5891 | 0.5789 | **0.6515** (+9.5%) | 0.4264 | 0.5577 | 0.6389 |
| **Bagging_NB** | Natural | 0.6476 | 0.6198 | 0.5634 | 0.4781 | 0.6900 | 0.6416 |
| | Balanced | 0.5886 | 0.5784 | **0.6511** (+8.8%) | 0.4260 | 0.5571 | 0.6415 |
| **SVM_RBF** | Natural | 0.6935 | 0.5884 | 0.2843 | 0.5914 | 0.8993 | 0.6892 |
| | Balanced | 0.6570 | 0.6368 | **0.6295** (+34.5%) | 0.4906 | 0.6708 | 0.6963 |
| **Bagging_SVM** | Natural | 0.6906 | 0.5521 | 0.2019 | 0.6168 | 0.9364 | 0.7000 |
| | Balanced | 0.6591 | 0.6394 | **0.6355** (+43.4%) | 0.4929 | 0.6710 | 0.6993 |
| **RandomForest** | Natural | **0.7275** | 0.6529 | 0.3946 | 0.6541 | 0.8950 | **0.7585** |
| | Balanced | **0.6919** | **0.6742** | **0.6854** (+29.1%) | 0.5308 | 0.6952 | **0.7536** |
| **LightGBM** | Natural | 0.7247 | 0.6501 | 0.3930 | 0.6459 | 0.8915 | 0.7523 |
| | Balanced | 0.6858 | 0.6681 | **0.6795** (+28.7%) | 0.5239 | 0.6890 | 0.7489 |
| **XGBoost** | Natural | 0.7239 | 0.6490 | 0.3917 | 0.6441 | 0.8910 | 0.7527 |
| | Balanced | 0.6876 | 0.6688 | **0.6717** (+28.0%) | 0.5262 | 0.6955 | 0.7487 |

> [!IMPORTANT]
> Under Natural distribution, models achieve high accuracy (~72.8%) primarily by predicting the majority class (Recall for Maintained $\approx 89\text{–}94\%$), but severely under-detect abandonments (Recall $\approx 20\text{–}42\%$). Balanced sampling rectifies this disparity, raising Abandonment Recall to **$68.5\%$** for modern tree ensembles with only a minor tradeoff in overall accuracy.

#### Table 3: Traditional Baselines vs. Modern GBDTs (Balanced Regime)
*Performance across 10-fold CV and Temporal Out-of-Year holdout splits:*

| Model | Model Family | 10-Fold Acc | 10-Fold AUC | 2011 $\rightarrow$ 2012 AUC | 2012 $\rightarrow$ 2013 AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **DecisionTree** | Traditional (DT) | 0.5986 | 0.6346 | 0.5970 | 0.6054 |
| **Bagging_DT** | Chang 2010 (BagDT) | 0.6715 | 0.7282 | 0.6918 | 0.6757 |
| **NaiveBayes** | Traditional (NB) | 0.5891 | 0.6389 | 0.6391 | 0.6485 |
| **Bagging_NB** | Lin 2015 (BagNB) | 0.5886 | 0.6415 | 0.6427 | 0.6488 |
| **SVM_RBF** | Traditional (SVM) | 0.6570 | 0.6963 | 0.7034 | 0.6920 |
| **Bagging_SVM** | Chang/Lin (BagSVM) | 0.6591 | 0.6993 | 0.6953 | 0.6829 |
| **RandomForest** | Modern Ensemble | **0.6919** | **0.7536** | **0.7148** | **0.7010** |
| **LightGBM** | Modern GBDT | 0.6858 | 0.7489 | 0.7097 | 0.6970 |
| **XGBoost** | Modern GBDT | 0.6876 | 0.7487 | 0.7057 | 0.6957 |

---

## 7. Execution & Reproducibility

### Installation
```bash
pip install -r requirements.txt
```

### Running the End-to-End Pipeline

Execute each pipeline step in order from the repository root:

```bash
# Step 1: Fortune 500 entity resolution & PatentsView crosswalk generation
python3 src/01_clean_and_match_f500.py

# Step 2: Filter cohort strictly to 9 target High/Med-High R&D industries
python3 src/02_build_f500_cohort.py

# Step 3: Prune downstream USPTO relational bulk tables
python3 src/03_prune_relational_tables.py

# Step 4: Extract all 23 Lin (2015) features across 7 dimensions
python3 src/04_engineer_lin_features.py

# Step 5: Train and evaluate baseline ML models (Chang 2010, Lin 2015, Modern GBDTs)
python3 src/05_train_baseline_models.py
```

---

## 8. Lin (2015) + Lai et al. (2026) Combined 35-Feature Branch (`lin-lai-35`)

This branch combines the **23 Lin (2015)** corporate renewal features from `main` with **12 top-ranked Lai, Wei, & Hwang (2026)** patent value indicators (*Research Policy*, 55, 105512) into a **35-feature Stage-3 dataset** (`data/processed/lin_plus_lai_features.parquet`, `(55428, 40)`), leaving `data/processed/lin_2015_features.parquet` intact and excluding all HIN graph code/artifacts (see `hin-graph` branch for graph models).

### 8.1 Combined 35-Feature Extraction & Balanced Ablation
- **[`src/06_engineer_lai_2026_features.py`](src/06_engineer_lai_2026_features.py)**: Appends 12 causal-cutoff (`--stage 3`, `11.5` years) `lai_*` indicators (`lai_spnp`, `lai_cd`, `lai_readability_smog`, `lai_readability_clindex`, `lai_abstractness_economic`, `lai_abstractness_idea`, `lai_log_duration`, `lai_originality_cpc`, `lai_generality_cpc`, `lai_tech_cycle_time`, `lai_claim_length`, `lai_forward_citations`) onto `lin_2015_features.parquet` $\rightarrow$ `data/processed/lin_plus_lai_features.parquet`.
- **[`src/07_train_lai_comparison.py`](src/07_train_lai_comparison.py)**: Balanced-regime (1:1 training undersampling) comparison of `Lin_23` vs. `Lin_23+Lai_12` (`35` features) across `RandomForest`, `LightGBM`, and `XGBoost` $\rightarrow$ [`data/processed/model_evaluation_lai_comparison.csv`](data/processed/model_evaluation_lai_comparison.csv).

| Feature Set | Model | 10-Fold Acc | 10-Fold Macro F1 | 10-Fold AUC | 2011 $\rightarrow$ 2012 AUC | 2012 $\rightarrow$ 2013 AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Lin_23 (23)** | RandomForest | 0.6919 | **0.6742** | **0.7536** | **0.7148** | 0.7010 |
| **Lin_23+Lai_12 (35)** | RandomForest | **0.6927** | 0.6734 | 0.7513 | 0.7091 | **0.7013** |
| **Lin_23 (23)** | LightGBM | 0.6858 | 0.6681 | 0.7489 | **0.7097** | 0.6970 |
| **Lin_23+Lai_12 (35)** | LightGBM | 0.6874 | 0.6691 | 0.7505 | 0.7093 | 0.6974 |
| **Lin_23 (23)** | XGBoost | 0.6876 | 0.6688 | 0.7487 | 0.7057 | 0.6957 |
| **Lin_23+Lai_12 (35)** | XGBoost | 0.6893 | 0.6700 | 0.7510 | 0.7098 | 0.6968 |

```bash
python3 src/06_engineer_lai_2026_features.py --stage 3
python3 src/07_train_lai_comparison.py
```

### 8.2 Correlation Check & Iterative RF Feature Pruning (`35` $\rightarrow$ `10` Features)
- **[`src/08_feature_selection_rf.py`](src/08_feature_selection_rf.py)**:
  1. Detects collinear feature pairs ($|r| \ge 0.70$; `10` redundant pairs including `originality_index_ipc` / `lai_originality_cpc` at `1.0000`, `cited_half_life` / `lai_tech_cycle_time` at `1.0000`, `num_backward_citations` / `num_backward_citations_us` at `0.9768`, and `maint_compat_ipc` / `abandon_compat_ipc` at `0.9067`) $\rightarrow$ [`data/processed/feature_correlation_pairs.csv`](data/processed/feature_correlation_pairs.csv).
  2. Ranks all `35` features via 10-Fold Balanced Random Forest importance (with aggregated `industry` OHE importance = `6.37%`, followed by `abandon_compat_ipc` = `4.84%`, `maint_compat_ipc` = `4.73%`, `lai_log_duration` = `4.69%`, `approval_time` = `4.28%`) $\rightarrow$ [`data/processed/rf_feature_importance_initial.csv`](data/processed/rf_feature_importance_initial.csv).
  3. Runs correlation-aware iterative pruning from `35` down to `10` features (`26` steps): dropping correlated duplicates through step 10 (`25` features, max $|r| = 0.6489$) maintains `0.7513` 10-Fold ROC-AUC at `27` features (and peaks at `0.7156` on `2011 -> 2012` at `31` features and `0.7044` on `2012 -> 2013` at `27` features) before declining to `0.6916` 10-Fold ROC-AUC at `10` features $\rightarrow$ [`data/processed/rf_iterative_pruning_results.csv`](data/processed/rf_iterative_pruning_results.csv).

```bash
python3 src/08_feature_selection_rf.py
```
