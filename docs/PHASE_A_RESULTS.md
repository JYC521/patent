# Phase A: Tabular Foundation Audit & Optimization Results

**Pipeline Scope:** Stage 3 (Year 12, `Y3`) Patent Maintenance Prediction (`N = 40,381` Fortune 500 evaluation grants across 2011–2013; `26,867` Maintained [`Y3=1`, 66.53%] vs. `13,514` Abandoned [`Y3=0`, 33.47%]).  
**Branch:** `feat/phase-a-tabular-optimization` (branched cleanly from `lin-lai-35` without modifying legacy scripts or existing Parquet files).

---

## 1. Executive Summary of Audit Findings

### 1.1 Duplicate & Exact-Correlation Audit (`src/phase_a/01_audit_features.py`)
Programmatic inspection of `src/04_engineer_lin_features.py`, `src/06_engineer_lai_2026_features.py`, and `data/processed/lin_plus_lai_features.parquet` confirmed the exact causes of the three `r >= 0.97` pairs:

| Feature Pair | Pearson `r` | Observed Value Diff | Confirmed Root Cause | Phase A Action |
| :--- | :---: | :--- | :--- | :--- |
| `originality_index_ipc` vs. `lai_originality_cpc` | `0.99999989` | Mean `1.56e-5`, 99.99% within `1e-4`, 46.58% exact equal | `src/04_engineer_lin_features.py` (lines 651–737) computed `originality_index_ipc` from `cpc_subclass` (`g_cpc_current.tsv.zip`, 4 decimals) rather than IPC (`g_ipc_at_issue` is not present in `asset/`), identical to `lai_originality_cpc` (6 decimals). | Dropped `originality_index_ipc` in clean set; kept 6-decimal `lai_originality_cpc`. |
| `cited_half_life` vs. `lai_tech_cycle_time` | `0.99999969` | Mean `\|years*365.25 - days\| = 0.88d`, 99.99% within `2.0d` | Pure unit conversion of median backward-citation lag (years rounded to 2 decimals vs. days rounded to 2 decimals). | Dropped `cited_half_life`; kept `lai_tech_cycle_time`. |
| `num_backward_citations` vs. `num_backward_citations_us` | `0.976840` | `100%` non-negative diff (mean foreign = `5.01`, 49.62% zero) | `num_backward_citations = num_backward_citations_us + foreign_citations`. | Engineered orthogonal `num_backward_citations_foreign`. |

### 1.2 `lai_log_duration` Post-Grant Transaction Log Leakage Audit
Joining `data/interim/filtered_transactions.parquet` (`3,202,882` cohort rows) against `asset/event_codes.csv.zip` over the post-grant window `(0, 11.5 years]` (`89,787` post-grant transactions) revealed:
- **Unfiltered `<= 11.5y` transactions leak heavily (`r = +0.1842` with `Y3`)**: 82.97% (`Y3=0`) and 64.98% (`Y3=1`) spike at `7.5y` (`M1552` = 40,328), and 25.68% (`Y3=1`) vs. 0.01% (`Y3=0`) spike at `11.5y` (`M1553` = 7,124).
- **Legacy `lai_log_duration` (`06_engineer_lai_2026_features.py`) missed 10 post-grant outcome/reminder codes (`458` rows)**: Its regex `^(M\d+|F\d+|EXP)` and `9.0y` cap removed `M1552`/`M1553`/`EXP*`, reducing correlation to `r = -0.0267`, **but** missed `REM.` (*Maintenance Fee Reminder Mailed*, 394 rows at 7.5y with `Y3=1` rate `56.35%` vs. `66.53%` baseline; plus 2,914 `REM.` rows at `11.5–12y` with `Y3=1` rate `1.72%`), `PMFP`/`PMFG`/`MPMFG`/`PMFS`/`MPMFS` (57 late maintenance fee petition rows), `R1552` (4 maintenance refund rows), `EABN` (1 express abandonment), `IFEE`, and `VFEE`. This caused a residual `7.5y` asymmetry (`2.14%` for `Y3=0` vs. `1.66%` for `Y3=1`).
- **Cleaned `lai_log_duration_clean`**: Excluding all 27 flagged maintenance/fee/reminder/expiration/reinstatement codes `<= 11.5y` eliminates the `7.5y` spike asymmetry (`0.90%` vs. `0.87%`, `r = -0.0206`). For `post_grant_log_duration_clean`, we compute `lai_log_duration_clean - np.log1p(approval_time)` (matching `ln(days+1)` units) and clip `3.63%` minor negatives (`min_rdate` in PatEx slightly after `filing_date`) at `0.0`.

Diagnostic artifacts: [`audit_report.json`](file:///home/jyc521/Codes/patent/data/processed/phase_a/audit_report.json), [`event_code_audit.csv`](file:///home/jyc521/Codes/patent/data/processed/phase_a/event_code_audit.csv), [`log_duration_audit.png`](file:///home/jyc521/Codes/patent/reports/figures/phase_a/log_duration_audit.png).

---

## 2. Feature Engineering & Transferability Registry

`src/phase_a/02_engineer_phase_a_features.py` created [`lin_plus_lai_phase_a_features.parquet`](file:///home/jyc521/Codes/patent/data/processed/phase_a/lin_plus_lai_phase_a_features.parquet) (`38` clean deduplicated active features), [`patent_source_groups.parquet`](file:///home/jyc521/Codes/patent/data/processed/phase_a/patent_source_groups.parquet) (isolated `assignee_id × ipc3_list` and `cpc4_list` lookup), and [`feature_metadata_registry.csv`](file:///home/jyc521/Codes/patent/data/processed/phase_a/feature_metadata_registry.csv).

### Orthogonal Engineered Features
1. `compat_diff = maint_compat_ipc - abandon_compat_ipc` (net alignment toward kept vs. abandoned portfolio)
2. `compat_ratio = maint_compat_ipc / (abandon_compat_ipc + 1e-6)`
3. `post_grant_log_duration_clean = clip(lai_log_duration_clean - log1p(approval_time), 0)`
4. `avg_words_per_claim = lai_claim_length / (num_claims + 1e-6)`
5. `num_backward_citations_foreign = clip(num_backward_citations - num_backward_citations_us, 0)`

### Transferability Summary (Preparing for Future NTU R&D / Non-Profit Adaptation)
Of the 41 documented features (38 active + 3 legacy), **35 are `portable`** (citation network, claim readability/abstractness/length, family size, scope, backward/forward citations, examination span, science linkage) and **6 are `corporate-only`**:
- `industry` (Fortune 500 corporate sector; undefined for academic/non-profit entities)
- `maint_compat_ipc`, `abandon_compat_ipc`, `compat_diff`, `compat_ratio` (reflect corporate portfolio commercialization/pruning rather than university tech-transfer licensing)
- `internal_seq_innovation` (continuation/divisional/CIP patent-thicket strategy behaves differently in academic R&D)
*(Note: `small_entity` is not in the Fortune 500 Large-Entity feature matrix and would likewise require `corporate-only` / entity-status gating during non-profit transfer.)*

---

## 3. Unbiased Feature Importance & Permutation-Guided Pruning

`src/phase_a/03_importance_and_pruning.py` replaced biased MDI (Gini) with 10-Fold OOF **Permutation Importance** (evaluated on raw validation folds wrapped around the fitted `ColumnTransformer` pipeline so `industry` is scored monolithically) and **Exact TreeSHAP** (XGBoost native C++ `pred_contribs=True` across all `40,381` OOF rows, since standalone `shap` was not installed).

### Key Rank Shifts (MDI vs. Unbiased OOF Permutation & TreeSHAP)
| Feature | Old MDI Rank | OOF RF Perm Rank (`ROC-AUC`) | OOF XGB Perm Rank (`ROC-AUC`) | OOF TreeSHAP Rank | Shift Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `industry` | 1 | **1** (`0.1036`) | **1** (`0.1052`) | **1** | Dominant structural prior across all methods |
| `internal_seq_innovation` | 26 | **2** (`0.0364`) | **2** (`0.0465`) | **2** | **Severely underestimated by MDI** (binary flag) |
| `compat_ratio` *(Phase A)* | — | **3** (`0.0184`) | **3** (`0.0324`) | **3** | Orthogonal ratio captures net strategic fit |
| `compat_diff` *(Phase A)* | — | **4** (`0.0154`) | **5** (`0.0085`) | **6** | Orthogonal difference captures portfolio alignment |
| `family_size_applications` | 23 | **14** (`0.0035`) | **11** (`0.0044`) | **18** | Underrated by MDI due to low-cardinality counts |
| `lai_abstractness_economic` | 6 | **24** (`0.0018`) | **22** (`0.0015`) | **19** | Inflated by MDI (continuous float split-soaking) |
| `lai_readability_clindex` | 8 | **25** (`0.0016`) | **20** (`0.0016`) | **17** | Inflated by MDI |
| `lai_abstractness_idea` | 7 | **27** (`0.0015`) | **21** (`0.0015`) | **20** | Inflated by MDI |
| `lai_readability_smog` | 9 | **32** (`0.0011`) | **29** (`0.0010`) | **22** | Inflated by MDI |

### Iterative Pruning Takeaway (`38 → 10` Features)
- **Peak CV ROC-AUC:** `0.7640` at `k = 34` features (`11->12 AUC = 0.7135`), saved to [`optimal_pruned_features.txt`](file:///home/jyc521/Codes/patent/data/processed/phase_a/optimal_pruned_features.txt).
- **Peak CV Macro F1:** `0.6815` at `k = 36` features (`CV AUC = 0.7639`).
- **Parsimony Robustness:** At `k = 18` features, Permutation-guided pruning retains **`CV Macro F1 = 0.6794`, `CV ROC-AUC = 0.7629`** — **`+0.0421` ROC-AUC higher** than legacy MDI pruning at `k = 18` (`0.7208`), and at `k = 10` retains `0.7405` ROC-AUC vs. `0.6916` legacy MDI (`+0.0489`).

Diagnostic artifacts: [`permutation_importance_oof.csv`](file:///home/jyc521/Codes/patent/data/processed/phase_a/permutation_importance_oof.csv), [`shap_importance_oof.csv`](file:///home/jyc521/Codes/patent/data/processed/phase_a/shap_importance_oof.csv), [`phase_a_pruning_results.csv`](file:///home/jyc521/Codes/patent/data/processed/phase_a/phase_a_pruning_results.csv), [`permutation_vs_mdi_comparison.png`](file:///home/jyc521/Codes/patent/reports/figures/phase_a/permutation_vs_mdi_comparison.png), [`shap_summary_beeswarm.png`](file:///home/jyc521/Codes/patent/reports/figures/phase_a/shap_summary_beeswarm.png), [`phase_a_pruning_curve.png`](file:///home/jyc521/Codes/patent/reports/figures/phase_a/phase_a_pruning_curve.png).

---

## 4. Controlled Ablation Results (`A0` → `A5`)

All stages were evaluated leak-free across **10-Fold Stratified CV**, **2011 → 2012**, and **2012 → 2013** ([`phase_a_ablation_results.csv`](file:///home/jyc521/Codes/patent/data/processed/phase_a/phase_a_ablation_results.csv)).

### 4.1 10-Fold Stratified CV (`N = 40,381`)
| Stage | Model | `τ` | Macro F1 | `F1_C0` (Abd) | `F1_C1` (Mnt) | ROC-AUC | PR-AUC | Brier | ΔMacro F1 vs `A0` | ΔAUC vs `A0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_Baseline_Lin23` (23) | RF | 0.500 | 0.6754 | 0.5964 | 0.7543 | 0.7536 | 0.8493 | 0.2034 | — | — |
| `A1_Lin23_plus_Lai12_Raw` (35) | RF | 0.500 | 0.6743 | 0.5922 | 0.7565 | 0.7513 | 0.8466 | 0.2050 | -0.0010 | -0.0023 |
| `A2_PhaseA_Clean` (38) | RF | 0.500 | 0.6815 | 0.6011 | 0.7620 | 0.7622 | 0.8554 | 0.2011 | +0.0061 | +0.0086 |
| `A2b_PhaseA_Pruned_Optimal` (34) | RF | 0.500 | 0.6816 | 0.6015 | 0.7617 | 0.7647 | 0.8571 | 0.2000 | +0.0062 | +0.0110 |
| `A3a_Balanced_TunedTau` (38) | RF | 0.457 | 0.6874 | 0.5855 | 0.7892 | 0.7622 | 0.8554 | 0.2011 | +0.0120 | +0.0086 |
| `A3b_Natural_Weighted_TunedTau` (38) | RF | 0.624 | 0.6890 | 0.5859 | 0.7921 | 0.7677 | 0.8586 | 0.1801 | +0.0136 | +0.0141 |
| `A3c_Natural_Calibrated_TunedTau` (38) | RF | 0.613 | 0.6921 | 0.5853 | 0.7988 | 0.7661 | 0.8572 | 0.1797 | +0.0167 | +0.0125 |
| `A3c_Natural_Calibrated_TunedTau` (38) | LGBM | 0.619 | 0.6835 | 0.5753 | 0.7917 | 0.7582 | 0.8524 | 0.1829 | +0.0154 | +0.0092 |
| `A3c_Natural_Calibrated_TunedTau` (38) | XGB | 0.624 | 0.6851 | 0.5794 | 0.7907 | 0.7591 | 0.8530 | 0.1826 | +0.0163 | +0.0105 |
| **`A4_Inductive_Hierarchical_TE` (39)** | **RF** | **0.598** | **0.7135** | **0.6213** | **0.8057** | **0.7990** | **0.8839** | **0.1682** | **+0.0382** | **+0.0454** |
| `A4_Inductive_Hierarchical_TE` (39) | LGBM | 0.603 | 0.7070 | 0.6143 | 0.7997 | 0.7937 | 0.8830 | 0.1711 | +0.0389 | +0.0448 |
| `A4_Inductive_Hierarchical_TE` (39) | XGB | 0.606 | 0.7076 | 0.6162 | 0.7989 | 0.7949 | 0.8838 | 0.1707 | +0.0388 | +0.0463 |
| `A5_Lin2015_Catalog_w1` *(transductive)* | RF | 0.613 | 0.6479 | 0.4904 | 0.8055 | 0.7434 | 0.8443 | 0.2150 | -0.0274 | -0.0103 |
| `A5_Lin2015_Catalog_Tuned` *(transductive)* | RF | 0.613 | 0.6968 | 0.5860 | 0.8076 | 0.7779 | 0.8667 | 0.1773 | +0.0214 | +0.0243 |

### 4.2 Temporal Out-of-Year Holdouts (`2011 → 2012` and `2012 → 2013`)
| Protocol | Stage | Model | Macro F1 | `F1_C0` | ROC-AUC | PR-AUC | ΔMacro F1 vs `A0` | ΔAUC vs `A0` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2011->2012` | `A0_Baseline_Lin23` | RF | 0.6383 | 0.5491 | 0.7148 | 0.8268 | — | — |
| `2011->2012` | `A1_Lin23_plus_Lai12_Raw` | RF | 0.6310 | 0.5396 | 0.7091 | 0.8204 | -0.0073 | -0.0058 |
| `2011->2012` | `A2b_PhaseA_Pruned_Optimal` | RF | 0.6374 | 0.5424 | 0.7115 | 0.8240 | -0.0009 | -0.0033 |
| `2011->2012` | `A3c_Natural_Calibrated_TunedTau` | RF | 0.6592 | 0.5280 | 0.7112 | 0.8194 | +0.0208 | -0.0036 |
| **`2011->2012`** | **`A4_Inductive_Hierarchical_TE`** | **LGBM** | **0.6770** | **0.5499** | **0.7608** | **0.8655** | **+0.0445** | **+0.0511** |
| `2011->2012` | `A4_Inductive_Hierarchical_TE` | XGB | 0.6725 | 0.5723 | 0.7602 | 0.8649 | +0.0442 | +0.0544 |
| `2011->2012` | `A4_Inductive_Hierarchical_TE` | RF | 0.6764 | 0.5696 | 0.7572 | 0.8612 | +0.0381 | +0.0424 |
| `2011->2012` | `A5_Lin2015_Catalog_Tuned` | RF | 0.6642 | 0.5178 | 0.7386 | 0.8420 | +0.0259 | +0.0238 |
| `2012->2013` | `A0_Baseline_Lin23` | RF | 0.6426 | 0.5711 | 0.7010 | 0.7916 | — | — |
| `2012->2013` | `A1_Lin23_plus_Lai12_Raw` | RF | 0.6431 | 0.5676 | 0.7013 | 0.7900 | +0.0005 | +0.0003 |
| `2012->2013` | `A3c_Natural_Calibrated_TunedTau` | LGBM | 0.6430 | 0.5464 | 0.7021 | 0.7943 | +0.0070 | +0.0051 |
| **`2012->2013`** | **`A4_Inductive_Hierarchical_TE`** | **XGB** | **0.6614** | **0.5757** | **0.7349** | **0.8285** | **+0.0248** | **+0.0392** |
| `2012->2013` | `A4_Inductive_Hierarchical_TE` | LGBM | 0.6600 | 0.5692 | 0.7349 | 0.8294 | +0.0240 | +0.0379 |
| `2012->2013` | `A5_Lin2015_Catalog_Tuned` | LGBM | 0.6511 | 0.5435 | 0.7283 | 0.8155 | +0.0151 | +0.0312 |

### 4.3 Lin (2015) Tail Precision Diagnostic (`phase_a_decile_precision.csv`)
On 10-Fold CV OOF (RandomForest):
- **Bottom-5% Abandonment Precision `P(Y3=0)`**: `0.7583` (`A0`) → `0.7756` (`A2`) → `0.8019` (`A3c`) → `0.7845` (`A5 Tuned`) → **`0.8445` (`A4 Inductive TE`, `+0.0862`)**
- **Top-5% Maintenance Precision `P(Y3=1)`**: `0.9520` (`A0`) → `0.9539` (`A3c`) → **`0.9846` (`A4 Inductive TE`, `+0.0327`)**
- On `2011->2012`: Bottom-5% `P(Y3=0)` rises from `0.6975` (`A0` RF) / `0.6652` (`A0` LGBM) to **`0.7812` (`A4` LGBM, `+0.1160`)**.
- On `2012->2013`: Bottom-5% `P(Y3=0)` rises from `0.6435` (`A0` XGB) to **`0.7183` (`A4` XGB, `+0.0748`)**.

### 4.4 Catalog Integration Grid Takeaways (`phase_a_catalog_grid.csv`)
- Ungated `w = 1.0, alpha = 0.50` (`A5_Lin2015_Catalog_w1`) degrades Macro F1 (`0.6921 -> 0.6479` CV RF) because the Bayesian prior multiplier shifts probabilities upward without re-tuning the threshold.
- Inner-OOF gating (`alpha = 0.15`–`0.20`, enhancing only high-confidence extreme groups) recovers Macro F1 and adds `+0.0118` to `+0.0274` ROC-AUC over `A3c` (`0.7112 -> 0.7386` on `2011->2012`).
- **`A4_Inductive_Hierarchical_TE` dominates `A5` across every protocol and metric** (`0.7990` vs `0.7779` CV AUC; `0.7608` vs `0.7401` `2011->2012` AUC; `0.8445` vs `0.7845` Bottom-5% precision) while remaining **strictly inductive** (no test-batch transductive peeking).

Plots: [`phase_a_ablation_bar.png`](file:///home/jyc521/Codes/patent/reports/figures/phase_a/phase_a_ablation_bar.png), [`catalog_integration_decile_precision.png`](file:///home/jyc521/Codes/patent/reports/figures/phase_a/catalog_integration_decile_precision.png).

---

## 5. Exact CLI Commands to Reproduce Phase A

```bash
# Step 1: Feature & Transaction Log Audit
python3 src/phase_a/01_audit_features.py

# Step 2: Phase A Feature Engineering & Transferability Registry
python3 src/phase_a/02_engineer_phase_a_features.py

# Step 3: OOF Permutation Importance, Exact TreeSHAP, & Cluster-Aware Pruning
python3 src/phase_a/03_importance_and_pruning.py

# Step 4: Controlled Ablation (A0-A5), Calibration, Threshold Tuning, & Catalog Integration
python3 src/phase_a/04_train_and_catalog_integration.py
```

---

## 6. Recommendation: Next Phase

**Advance to Phase B (PaECTER / PatentSBERTa claim+abstract semantic embeddings + continuation/examiner prosecution features) next**, built directly on top of the `A4_Inductive_Hierarchical_TE` calibrated tabular foundation (`ROC-AUC = 0.7990` CV / `0.7608` `2011->2012` / `0.7349` `2012->2013`), before moving to Phase C (dynamic heterogeneous patent graph):
1. Step 3 showed that hand-crafted `lai_readability_*` and `lai_abstractness_*` text proxies carry weak signal (ranks #24–#32 under OOF permutation), indicating substantial headroom from dense patent-domain transformer embeddings (PaECTER / PatentSBERTa).
2. `internal_seq_innovation` jumped from rank #26 to **#2** across all unbiased diagnostics, motivating richer prosecution/continuation-family and examiner-unit (`examiner_art_unit` in `application_data.csv.zip`) features in Phase B.
3. Once Phase B adds calibrated semantic and examiner signals alongside `A4` inductive hierarchical TE, Phase C's dynamic heterogeneous citation-assignee-IPC graph can be evaluated cleanly against a strong, leak-free tabular+text baseline.
