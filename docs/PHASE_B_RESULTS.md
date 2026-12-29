# Phase B Results: Orthogonal Signals (Citation Velocity, Claim/Prosecution Structure & PatentSBERTa Embeddings)

**Branch:** `feat/phase-b-orthogonal-signals` (branched from `feat/phase-a-tabular-optimization` @ `669f311`)  
**Target:** Stage 3 / Year 12 Maintenance (`Y3`: `1 = Maintained`, `0 = Abandoned`), Evaluation Cohort `2011–2013` (`N = 40,381`, `PosRate = 0.6653`; plus `N = 15,047` `2010` prior-peer baseline patents).

---

## 1. Executive Summary

Adding orthogonal bibliometric, prosecution/claim structure (`B1`, `B2`), and domain-pretrained transformer (`B3`: `AI-Growth-Lab/PatentSBERTa`) signals on top of our Phase A champion (`B0_PhaseA_A4_Anchor`) produces consistent, substantial gains across **10-Fold Stratified CV** and **both temporal holdouts (`2011->2012`, `2012->2013`)**:

- **Best Overall Model (`B5_Full_PhaseB_Pruned`, 35 features via OOF Permutation Pruning):**
  - **10-Fold CV (`RandomForest`):** `ROC-AUC = 0.8204` (`+0.0212` vs `B0` `0.7992`), `PR-AUC = 0.8977` (`+0.0135`), `Macro F1 = 0.7294` (`+0.0167`), `F1 (Abandoned) = 0.6438` (`+0.0243`, and `0.6527` under `tau_f1_c0_balanced`), `Brier = 0.1588` (down from `0.1675`).
  - **10-Fold CV (`LightGBM` / `XGBoost`):** `ROC-AUC = 0.8164 / 0.8171` (`+0.0227 / +0.0221`), `Macro F1 = 0.7263 / 0.7254` (`+0.0210 / +0.0182`).
  - **Temporal Holdout `2011->2012`:** `RandomForest` reaches `Macro F1 = 0.6906` (`+0.0195`), `ROC-AUC = 0.7682` (`+0.0116`); `B4_Full_PhaseB` `LightGBM` hits `ROC-AUC = 0.7703`, `XGBoost` hits `Macro F1 = 0.6904`.
  - **Temporal Holdout `2012->2013`:** `LightGBM` on `B5` jumps to **`ROC-AUC = 0.7669` (`+0.0320` vs `B0` `0.7348`)**, **`Macro F1 = 0.6893` (`+0.0267`)**, **`F1 (Abandoned) = 0.6300` (`+0.0496`)**, and **`PR-AUC = 0.8469` (`+0.0178`)** — decisively resolving Phase A's `2012->2013` degradation!
- **Top Signal Drivers (`phase_b_permutation_importance.csv`):**
  - Fold-safe **`sem_compat_diff`** (cosine similarity difference to the firm's training-only `Y3=1` vs. `Y3=0` PatentSBERTa centroids) immediately became the **#2 overall feature** in both Random Forest (`+0.01638`) and XGBoost (`+0.02164`), behind only `te_hier_assignee_ipc3` (`#1`).
  - Firm portfolio volume (`assignee_cohort_patent_count` `#3`, `assignee_cum_patents_prior` `#5`), continuation/family structure (`is_continuation_text` `#7`, `fam_us_apps_fil_0y` `#10`), text-only probe (`oof_text_logreg_prob` `#8`), backward citation age spread (`bwd_age_p25_days` `#9`), `emb_pca_0` (`#17`), and CPC citation momentum (`cpc4_cite_momentum` `#18`) all entered the Top 20.
- **High-Confidence Actionable Tails (`phase_b_decile_precision.csv`):**
  - On 10-Fold CV, `B5` (`RF`) achieves **`0.8697` Bottom-5% Abandonment Precision** (`+3.17 pp` over `B0` `0.8380`) and **`0.9946` Top-5% Maintenance Precision** (`B5` `LightGBM`: `0.9950`). On `2012->2013`, `Bottom-5% Abandonment Precision` jumps **`+9.08 pp`** from `0.7210` (`B0` LightGBM) to **`0.8117` (`B5` LightGBM)**.

---

## 2. Step 1 Inventory, Schema Verification & Compute Benchmarks

From [inventory_report.json](file:///home/jyc521/Codes/patent/data/processed/phase_b/inventory_report.json) and [embedding_metadata.json](file:///home/jyc521/Codes/patent/data/processed/phase_b/embedding_metadata.json):

| Component / Source Table | Verified Availability & Schema | Engineering Outcome |
| :--- | :--- | :--- |
| **Examiner vs. Applicant Citations** | `citation_category` present in `filtered_us_citations.parquet` (`1,994,874` rows: `899,801` applicant, `379,825` examiner, `714,931` other) | Built `bwd_examiner_cite_count`, `bwd_applicant_cite_count`, `bwd_examiner_cite_share` |
| **Continuity & Family Links** | `filtered_rel_app_text.parquet` (`patent_id`, `rel_app_text`) & `patent_bigquery_lai_features.csv` (`40,381` eval coverage: `fam_us_apps_fil_*`, `fam_us_grants_*`, `inventor_team_size`) | Built `is_continuation_text`, `is_divisional_text`, `is_cip_text`, `fam_us_apps_fil_0y`, `fam_post_filing_us_apps_5y`, `fam_post_filing_us_grants_5y` |
| **Prosecution Event Codes** | `filtered_transactions.parquet` (`3,202,882` rows) + `event_codes.csv.zip` (`CTNF`, `CTFR`, `RCEX`, appeals `N/AP`/`AP.B`, petitions) | Built 7 clean prosecution/post-grant features excluding all maintenance/fee/reminder/expiration codes |
| **Claim-Level Structure** | `filtered_patent_claims.parquet` (`1,112,476` rows across `55,422` patents: `claim_no`, `ind_flg`, `claim_txt`; `168,514` independent vs `880,062` dependent claims) | Built 7 claim-level structural features (`num_dependent_claims`, `indep_claim_share`, `first_claim_word_count`, etc.) |
| **Title & Abstract Text** | `cohort_patents.parquet` (`55,428` rows): `patent_title` is `100%` populated, **`patent_abstract` is `0%` populated (`<NA>` for all rows)** | Concatenated **`patent_title` + Claim 1** (`55,422` with Claim 1, `6` title-only) |
| **Lin IPC Originality Naming Note** | Intentional schema alignment: `originality_index_ipc` uses CPC codes while retaining Lin's IPC column name (`r = 0.99999989` with `lai_originality_cpc`) | Treated as intentional naming convention; kept single canonical copy `lai_originality_cpc` |

### Compute Environment & Transformer Selection
- **Hardware:** `12` CPU cores (`7.44 GiB` RAM), **no CUDA GPU** (`torch 2.1.2+cpu`, `transformers 4.39.3`).
- **200-doc / 2,000-doc CPU Probe Benchmarks:**
  - `mpi-inno-comp/paecter` (`max_length=256`, 1024-d): `43.8s / 200` docs (`~202.5 min` ETA for 55.4k docs — too slow on CPU).
  - `AI-Growth-Lab/PatentSBERTa` (`max_length=256`, `title+claim1`): `41.42s / 200` docs (`~191.3 min` ETA); INT8 dynamic quantization degraded cosine fidelity (`mean cos(fp32, int8) = 0.7878`), so INT8 was rejected.
  - **`AI-Growth-Lab/PatentSBERTa` (`max_length=80`, `title+claim1`, FP32 extract -> L2-normalized `float16`):** `122.2s / 2k` docs and **`0.6254` 5-fold text-only AUC** on the 2k probe (outperforming `PatentSBERTa` title-only `0.6225`, `BAAI/bge-small-en-v1.5` `0.6032`, and `all-MiniLM-L6-v2` `0.5918`). Full extraction (`55,428 x 768`) completed cleanly via checkpointed shards in **`55.41 min`**.

---

## 3. Feature Engineering, Boundary Checks & Methodological Diagnostics

1. **Zero-Missingness B1/B2 Extraction (`N = 40,381` Eval Cohort):**  
   All `21` B1 citation velocity/spread features and `23` B2 prosecution/continuity/claim features ([phase_b_b1_b2_stats.csv](file:///home/jyc521/Codes/patent/data/processed/phase_b/phase_b_b1_b2_stats.csv)) strictly enforce the `<= grant_date + 11.5 years` cutoff and have `0.0%` missing values. Top single-feature Pearson correlations with `Y3`: `assignee_cohort_patent_count` (`-0.1779`), `assignee_cum_patents_prior` (`-0.1542`), `is_continuation_text` (`-0.1385`), `fwd_cite_lag_std` (`+0.0669`), `clean_final_rejections_count` (`-0.0631`), `clean_rce_or_oa_count` (`-0.0608`), `fwd_cite_time_to_first_days` (`-0.0588`).
2. **2010 Boundary Sparsity Check on Semantic Prior Novelty (`sem_has_prior_peers`):**  
   Because `2010` is the cohort's left boundary (`N = 15,047`, excluded from evaluation), `2010` has `96.17%` `sem_has_prior_peers` (`3.83%` missing `sem_novelty_prior`). On the `2011–2013` evaluation cohort, `sem_has_prior_peers` is `99.85%` (`2011`), `99.99%` (`2012`), and `99.97%` (`2013`). Within-cohort forward-citing embedding coverage (`has_cohort_fwd_cite_emb`) declines mechanically toward 2013 (`2010`: `25.55%`, `2011`: `21.05%`, `2012`: `11.48%`, `2013`: `1.50%`), while same-CPC forward peer impact `sem_fwd_impact_11_5y` retains `98.34%` coverage overall (`corr +0.0735`).
3. **Chronological Calibration Fold-Order Fix (`2012->2013`):**  
   When `df_eval` rows are sorted chronologically by `patent_id`/`grant_date`, passing default unshuffled `cv=5` to `CalibratedClassifierCV(..., method="sigmoid")` creates contiguous chronological calibration folds across which `assignee_cum_patents_prior` shifts monotonically, causing Platt sigmoid slope inversion (`B2` XGBoost `2012->2013` ROC-AUC collapsed from `0.7518` raw to `0.3321` calibrated). Passing **`StratifiedKFold(n_splits=..., shuffle=True, random_state=seed)`** into `CalibratedClassifierCV` eliminated the distortion and recovered `B2` `2012->2013` XGBoost ROC-AUC to **`0.7598`** (`B5` LightGBM: **`0.7669`**).
4. **PCA-16 vs. PCA-32 Sensitivity (`pca32_sensitivity.txt`):**  
   Expanding `B3b` PCA components from `16` to `32` slightly hurt CV ROC-AUC across all 3 models: RF `0.7966 -> 0.7950` (`-0.0016`), LightGBM `0.7937 -> 0.7935` (`-0.0002`), XGBoost `0.7955 -> 0.7947` (`-0.0008`), confirming `PCA-16` is preferable.

---

## 4. Controlled Ablation Results (`B0` → `B6`)

All models use `RandomForest(n_estimators=200)`, `LightGBM(n_estimators=200, lr=0.05)`, and `XGBoost(n_estimators=200, lr=0.05)` under Natural distribution + Platt sigmoid calibration with strictly inner-OOF tuned thresholds (`tau_mf1` maximizes `Macro F1`; `tau_bal` maximizes `0.5 * Macro_F1 + 0.5 * F1_C0`). Exact CSV: [phase_b_ablation_results.csv](file:///home/jyc521/Codes/patent/data/processed/phase_b/phase_b_ablation_results.csv).

### 4.1 10-Fold Stratified CV (`N = 40,381`)

| Stage (# Feats) | Model | `tau_mf1` | `MacF1` (`Δ vs B0`) | `F1_C0` (`Δ vs B0`) | `ROC-AUC` (`Δ vs B0`) | `PR-AUC` | `Brier` | `BalTau` → `F1_C0_bal` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_PhaseA_A4_Anchor` (39) | RF | 0.591 | 0.7126 (+0.0000) | 0.6195 (+0.0000) | 0.7992 (+0.0000) | 0.8842 | 0.1675 | 0.649 → 0.6325 |
| `B0_PhaseA_A4_Anchor` (39) | LGBM | 0.608 | 0.7052 (+0.0000) | 0.6133 (+0.0000) | 0.7938 (+0.0000) | 0.8830 | 0.1704 | 0.661 → 0.6266 |
| `B0_PhaseA_A4_Anchor` (39) | XGB | 0.606 | 0.7072 (+0.0000) | 0.6157 (+0.0000) | 0.7950 (+0.0000) | 0.8840 | 0.1700 | 0.672 → 0.6310 |
| `B1_A4_plus_Velocity` (60) | RF | 0.598 | 0.7118 (-0.0008) | 0.6209 (+0.0014) | 0.7993 (+0.0001) | 0.8843 | 0.1675 | 0.647 → 0.6303 |
| `B1_A4_plus_Velocity` (60) | LGBM | 0.602 | 0.7074 (+0.0022) | 0.6139 (+0.0006) | 0.7963 (+0.0025) | 0.8847 | 0.1695 | 0.655 → 0.6278 |
| `B1_A4_plus_Velocity` (60) | XGB | 0.602 | 0.7083 (+0.0011) | 0.6161 (+0.0004) | 0.7976 (+0.0025) | 0.8856 | 0.1690 | 0.657 → 0.6302 |
| `B2_A4_plus_Structure` (62) | RF | 0.581 | 0.7239 (+0.0113) | 0.6296 (+0.0101) | 0.8116 (+0.0124) | 0.8908 | 0.1619 | 0.638 → 0.6438 |
| `B2_A4_plus_Structure` (62) | LGBM | 0.610 | 0.7242 (+0.0189) | 0.6365 (+0.0232) | 0.8107 (+0.0170) | 0.8919 | 0.1632 | 0.649 → 0.6436 |
| `B2_A4_plus_Structure` (62) | XGB | 0.602 | 0.7234 (+0.0162) | 0.6339 (+0.0182) | 0.8108 (+0.0158) | 0.8924 | 0.1632 | 0.652 → 0.6453 |
| `B3a_TextOnly_Probe` (4) | LGBM | 0.643 | 0.5883 (-0.1169) | 0.4723 (-0.1410) | 0.6323 (-0.1614) | 0.7633 | 0.2121 | 0.671 → 0.5008 |
| `B3b_A4_plus_Text_Portable` (63) | RF | 0.585 | 0.7097 (-0.0029) | 0.6148 (-0.0048) | 0.7966 (-0.0026) | 0.8815 | 0.1682 | 0.635 → 0.6281 |
| `B3b_A4_plus_Text_Portable` (63) | XGB | 0.603 | 0.7073 (+0.0001) | 0.6156 (-0.0002) | 0.7955 (+0.0005) | 0.8844 | 0.1698 | 0.659 → 0.6286 |
| `B3c_A4_plus_Text_and_SemCentroid` (66) | RF | 0.605 | 0.7135 (+0.0009) | 0.6254 (+0.0059) | 0.7996 (+0.0004) | 0.8843 | 0.1674 | 0.641 → 0.6321 |
| `B3c_A4_plus_Text_and_SemCentroid` (66) | XGB | 0.610 | 0.7091 (+0.0019) | 0.6196 (+0.0039) | 0.8001 (+0.0051) | 0.8878 | 0.1682 | 0.660 → 0.6317 |
| `B4_Full_PhaseB` (110) | RF | 0.592 | 0.7247 (+0.0121) | 0.6343 (+0.0148) | 0.8107 (+0.0115) | 0.8898 | 0.1625 | 0.634 → 0.6415 |
| `B4_Full_PhaseB` (110) | LGBM | 0.601 | 0.7258 (+0.0205) | 0.6359 (+0.0226) | 0.8160 (+0.0223) | 0.8958 | 0.1613 | 0.655 → 0.6455 |
| `B4_Full_PhaseB` (110) | XGB | 0.600 | 0.7277 (+0.0205) | 0.6386 (+0.0229) | 0.8168 (+0.0218) | 0.8968 | 0.1611 | 0.656 → 0.6480 |
| **`B5_Full_PhaseB_Pruned` (35)** | **RF** | **0.607** | **0.7294 (+0.0167)** | **0.6438 (+0.0243)** | **0.8204 (+0.0212)** | **0.8977** | **0.1588** | **0.650 → 0.6527** |
| **`B5_Full_PhaseB_Pruned` (35)** | **LGBM** | 0.603 | 0.7263 (+0.0210) | 0.6367 (+0.0235) | 0.8164 (+0.0227) | 0.8962 | 0.1612 | 0.660 → 0.6468 |
| **`B5_Full_PhaseB_Pruned` (35)** | **XGB** | 0.613 | 0.7254 (+0.0182) | 0.6384 (+0.0227) | 0.8171 (+0.0221) | 0.8971 | 0.1610 | 0.658 → 0.6483 |
| `B6_Portable_Only_Reference` (98) | XGB | 0.631 | 0.6522 (-0.0550) | 0.5387 (-0.0770) | 0.7210 (-0.0740) | 0.8252 | 0.1916 | 0.669 → 0.5586 |

### 4.2 Temporal Holdouts (`2011->2012` & `2012->2013`)

| Protocol | Stage | Model | `tau_mf1` | `MacF1` (`Δ vs B0`) | `F1_C0` (`Δ vs B0`) | `ROC-AUC` (`Δ vs B0`) | `PR-AUC` | `BalTau` → `F1_C0_bal` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2011->2012` | `B0_PhaseA_A4_Anchor` | RF | 0.570 | 0.6711 | 0.5338 | 0.7566 | 0.8608 | 0.650 → 0.5671 |
| `2011->2012` | `B0_PhaseA_A4_Anchor` | LGBM | 0.645 | 0.6761 | 0.5632 | 0.7594 | 0.8636 | 0.685 → 0.5715 |
| `2011->2012` | `B2_A4_plus_Structure` | LGBM | 0.590 | 0.6855 (+0.0094) | 0.5672 (+0.0039) | 0.7658 (+0.0063) | 0.8644 | 0.670 → 0.5857 |
| `2011->2012` | `B3c_A4_plus_Text_and_SemCentroid` | XGB | 0.630 | 0.6806 (+0.0070) | 0.5618 (-0.0013) | 0.7653 (+0.0060) | 0.8676 | 0.670 → 0.5677 |
| `2011->2012` | **`B4_Full_PhaseB`** | **LGBM** | 0.655 | 0.6873 (+0.0112) | **0.5865 (+0.0233)** | **0.7703 (+0.0109)** | 0.8691 | 0.705 → 0.5918 |
| `2011->2012` | **`B4_Full_PhaseB`** | **XGB** | 0.620 | 0.6904 (+0.0168) | 0.5783 (+0.0153) | 0.7699 (+0.0106) | **0.8695** | 0.675 → 0.5893 |
| `2011->2012` | **`B5_Full_PhaseB_Pruned`** | **RF** | 0.585 | **0.6906 (+0.0195)** | 0.5752 (+0.0415) | 0.7682 (+0.0116) | 0.8615 | 0.620 → 0.5872 |
| `2011->2012` | `B6_Portable_Only_Reference` | LGBM | 0.635 | 0.6366 (-0.0395) | 0.5038 (-0.0595) | 0.6948 (-0.0647) | 0.8082 | 0.715 → 0.5363 |
| `2012->2013` | `B0_PhaseA_A4_Anchor` | RF | 0.610 | 0.6592 | 0.5607 | 0.7275 | 0.8204 | 0.640 → 0.5742 |
| `2012->2013` | `B0_PhaseA_A4_Anchor` | LGBM | 0.650 | 0.6626 | 0.5804 | 0.7348 | 0.8292 | 0.700 → 0.5977 |
| `2012->2013` | `B2_A4_plus_Structure` | LGBM | 0.615 | 0.6880 (+0.0254) | 0.6190 (+0.0385) | 0.7611 (+0.0262) | 0.8415 | 0.685 → 0.6360 |
| `2012->2013` | `B3c_A4_plus_Text_and_SemCentroid` | LGBM | 0.635 | 0.6651 (+0.0025) | 0.5749 (-0.0055) | 0.7383 (+0.0034) | 0.8307 | 0.670 → 0.5865 |
| `2012->2013` | `B4_Full_PhaseB` | LGBM | 0.680 | 0.6872 (+0.0245) | **0.6356 (+0.0552)** | 0.7663 (+0.0315) | 0.8455 | 0.695 → **0.6372** |
| `2012->2013` | **`B5_Full_PhaseB_Pruned`** | **LGBM** | **0.650** | **0.6893 (+0.0267)** | 0.6300 (+0.0496) | **0.7669 (+0.0320)** | **0.8469** | 0.650 → 0.6300 |
| `2012->2013` | `B5_Full_PhaseB_Pruned` | XGB | 0.650 | 0.6861 (+0.0266) | 0.6301 (+0.0616) | 0.7653 (+0.0302) | 0.8455 | 0.655 → 0.6305 |
| `2012->2013` | `B6_Portable_Only_Reference` | LGBM | 0.650 | 0.6185 (-0.0441) | 0.5040 (-0.0764) | 0.6684 (-0.0664) | 0.7613 | 0.685 → 0.5365 |

### 4.3 Dual-Threshold, Prior-Shift Calibration & Tail Precision Diagnostics
- **Prior-Shift Reduction (`phase_b_prior_shift_diagnostic.csv`):** The maintenance base rate drops by `-4.85 pp` from `2012` (`0.6813`) to `2013` (`0.6327`). Under `B0_PhaseA_A4_Anchor`, predicted probabilities systematically overpredicted maintenance (`mean_pred_prob = 0.6752` for RF, bias `+0.0425`; `0.6734` for LGBM, bias `+0.0407`). Adding Phase B portfolio/structural dynamics reduced `2012->2013` calibration bias by **>50%–75%** (`B5` RF `mean_pred_prob = 0.6426`, bias `+0.0099`; `B4` XGB `0.6486`, bias `+0.0158`).
- **Dual-Threshold Tradeoff:** Tuning `tau_f1_c0_balanced` (`0.5 * Macro_F1 + 0.5 * F1_C0`) raises `tau` by `+0.04 to +0.10`, consistently boosting `F1 (Abandoned)` (e.g., `B5` RF CV `0.6438 -> 0.6527`; `B5` RF `2012->2013` `0.5826 -> 0.6238`; `B4` RF `2012->2013` `0.5800 -> 0.6115`) with minimal `Macro F1` cost (`~0.002–0.006`).
- **Decile/Tail Precision (`phase_b_decile_precision.csv`):**

| Protocol | Stage (Model) | Bottom 5% Aband Prec | Bottom 10% Aband Prec | Bottom 20% Aband Prec | Top 5% Maint Prec | Top 10% Maint Prec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `10-Fold CV` | `B0` (`RF` / `LGBM`) | 0.8380 / 0.8286 | 0.7836 / 0.7660 | 0.7042 / 0.6860 | 0.9827 / 0.9837 | 0.9703 / 0.9757 |
| `10-Fold CV` | **`B5`** (`RF` / `LGBM`) | **0.8697** / **0.8692** | **0.8242** / 0.8135 | **0.7400** / 0.7325 | 0.9946 / **0.9950** | 0.9787 / **0.9817** |
| `10-Fold CV` | `B4` (`LGBM` / `XGB`) | **0.8732** / 0.8683 | 0.8192 / 0.8145 | 0.7288 / 0.7316 | 0.9926 / 0.9936 | 0.9819 / **0.9834** |
| `2012->2013` | `B0` (`RF` / `LGBM`) | 0.7063 / 0.7210 | 0.6653 / 0.6700 | 0.6287 / 0.6247 | 0.9519 / 0.9706 | 0.9272 / 0.9412 |
| `2012->2013` | **`B5`** (`RF` / `LGBM`) | **0.8064** / **0.8117** | **0.7435** / **0.7555** | 0.6698 / **0.6821** | 0.9146 / **0.9640** | 0.8951 / **0.9426** |
| `10-Fold CV` | `B6_Portable` (`LGBM`) | 0.7737 | 0.7018 | 0.6144 | 0.9257 | 0.9052 |

---

## 5. Top 20 OOF Permutation Importances (`B4` Full, 110 Features) & Pruning Curve

From [phase_b_permutation_importance.csv](file:///home/jyc521/Codes/patent/data/processed/phase_b/phase_b_permutation_importance.csv) and [phase_b_pruning_results.csv](file:///home/jyc521/Codes/patent/data/processed/phase_b/phase_b_pruning_results.csv):

| RF Rank | Feature | Group | Portable | RF Δ ROC-AUC | XGB Δ ROC-AUC (XGB Rank) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | `te_hier_assignee_ipc3` | `PhaseA_A4` | No | +0.07949 | +0.17029 (#1) |
| 2 | `sem_compat_diff` | `B3_Semantic` | No | +0.01638 | +0.02164 (#2) |
| 3 | `assignee_cohort_patent_count` | `B2_Structure` | No | +0.01027 | +0.01311 (#4) |
| 4 | `industry` | `PhaseA_A4` | No | +0.00873 | +0.00271 (#9) |
| 5 | `assignee_cum_patents_prior` | `B2_Structure` | No | +0.00818 | +0.01318 (#3) |
| 6 | `internal_seq_innovation` | `PhaseA_A4` | No | +0.00537 | +0.01011 (#5) |
| 7 | `is_continuation_text` | `B2_Structure` | Yes | +0.00372 | +0.00192 (#11) |
| 8 | `oof_text_logreg_prob` | `B3_Semantic` | Yes | +0.00280 | +0.00080 (#19) |
| 9 | `bwd_age_p25_days` | `B1_Velocity` | Yes | +0.00241 | +0.00549 (#7) |
| 10 | `fam_us_apps_fil_0y` | `B2_Structure` | Yes | +0.00239 | +0.00587 (#6) |
| 11 | `compat_ratio` | `PhaseA_A4` | No | +0.00238 | +0.00249 (#10) |
| 12 | `post_grant_log_duration_clean` | `PhaseA_A4` | Yes | +0.00225 | +0.00298 (#8) |
| 13 | `compat_diff` | `PhaseA_A4` | No | +0.00222 | +0.00032 (#39) |
| 14 | `lai_log_duration_clean` | `PhaseA_A4` | Yes | +0.00187 | +0.00075 (#21) |
| 15 | `lai_tech_cycle_time` | `PhaseA_A4` | Yes | +0.00159 | +0.00036 (#34) |
| 16 | `maint_compat_ipc` | `PhaseA_A4` | No | +0.00138 | +0.00038 (#32) |
| 17 | `emb_pca_0` | `B3_Semantic` | Yes | +0.00134 | +0.00029 (#42) |
| 18 | `cpc4_cite_momentum` | `B1_Velocity` | Yes | +0.00118 | +0.00080 (#20) |
| 19 | `bwd_age_p75_days` | `B1_Velocity` | Yes | +0.00118 | +0.00065 (#22) |
| 20 | `family_size_applications` | `PhaseA_A4` | Yes | +0.00106 | +0.00130 (#15) |

Pruning noisy low-rank features (especially higher-order PCA components and sparse flags) improves RF validation performance monotonically down to **`k = 35`** ([optimal_pruned_features_phase_b.txt](file:///home/jyc521/Codes/patent/data/processed/phase_b/optimal_pruned_features_phase_b.txt)):
- `k=110`: CV AUC `0.8102` → `k=80`: `0.8134` → `k=60`: `0.8179` → `k=40`: `0.8196` → **`k=35`: `0.8200` (peak!)** (`11->12`: `0.7666`, `12->13`: `0.7498`) → `k=25`: `0.8192` → `k=15`: `0.8130`.

---

## 6. `B6_Portable_Only_Reference` & Academic Transfer Takeaway (Future NTU R&D Track)

Removing all `12` `corporate-only` portfolio/identity/industry features (`B6_Portable_Only_Reference`, 98 patent-intrinsic features) yields:
- **10-Fold CV (`XGBoost`):** `ROC-AUC = 0.7210`, `PR-AUC = 0.8252`, `Macro F1 = 0.6522`, `F1_C0 = 0.5387`.
- **Temporal (`LightGBM`):** `2011->2012` `ROC-AUC = 0.6948` (`Macro F1 = 0.6366`); `2012->2013` `ROC-AUC = 0.6684` (`Macro F1 = 0.6185`), with **`0.7737` Bottom-5% Abandonment Precision** on CV.
- **Implication for University / NTU R&D Transfer:** Roughly `~0.095` ROC-AUC comes from firm-specific historical renewal priors (`te_hier_assignee_ipc3`), corporate semantic centroids (`sem_compat_diff`), and firm patenting intensity (`assignee_cohort_patent_count`, `assignee_cum_patents_prior`). Thus, when transferring to NTU R&D / non-profit portfolios, the portable 98-feature `B6` backbone provides the clean zero-shot prior (~`0.72` AUC), while Stage-2 domain adaptation should replace corporate portfolio features with **university-specific signals** (faculty inventor history, grant funding/TTO licensing velocity, and academic/assignee bipartite graph embeddings).

---

## 7. Visualizations

- [phase_b_ablation_comparison.png](file:///home/jyc521/Codes/patent/reports/figures/phase_b/phase_b_ablation_comparison.png)
- [phase_b_permutation_top20.png](file:///home/jyc521/Codes/patent/reports/figures/phase_b/phase_b_permutation_top20.png)
- [phase_b_decile_precision.png](file:///home/jyc521/Codes/patent/reports/figures/phase_b/phase_b_decile_precision.png)
- [phase_b_threshold_shift_diagnostic.png](file:///home/jyc521/Codes/patent/reports/figures/phase_b/phase_b_threshold_shift_diagnostic.png)

---

## 8. Recommendation: Proceed to Phase C (Dynamic Heterogeneous Patent Graph)

**Recommendation: YES — Advance to Phase C.**  
Phase B pushed single-patent tabular + PatentSBERTa performance from `0.7990` to **`0.8204` CV ROC-AUC** (`+0.0214`) and **`0.7669` on `2012->2013`** (`+0.0320`), while revealing two clear opportunities that static tabular aggregation cannot fully exploit:
1. Both `#1` (`te_hier_assignee_ipc3`) and `#2` (`sem_compat_diff`) are relational/neighborhood aggregations over the `Patent ↔ Assignee ↔ CPC/IPC` bipartite graph.
2. Multi-hop temporal structure — assignee–inventor mobility, citing–cited PatentSBERTa message passing, and time-evolving technology–firm neighborhoods (`t < focal_grant_date + 11.5y`) — maps naturally to a **Dynamic Heterogeneous Patent Graph (LINKX / HGT / RGCN)** fused with the compact 35-feature `B5` tabular backbone and `768`-d `PatentSBERTa` node initializations.

---

## 9. Reproducibility Commands

```bash
python3 src/phase_b/01_inventory_phase_b.py
python3 src/phase_b/02_engineer_velocity_and_structure.py
python3 src/phase_b/03_extract_text_embeddings_and_novelty.py
python3 src/phase_b/04_train_phase_b_ablation.py
```
