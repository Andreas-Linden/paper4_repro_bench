# Paper Audit: `01_seq2synth` — Seq2Synth

---

## Stage 1: Paper-Only Extraction (Strict Paper-First; Zero Repo / Web Access)

> **Epistemic Boundary:** Everything in Stage 1 is extracted **exclusively** from the local arXiv v3 source bundle (`arxiv_meta.xml`, `2607.15606v3.pdf`, and `tex_src/*`). No external web requests, GitHub clones, or code inspections were performed. All URLs, preprocessing claims, split definitions, and metric descriptions below represent **paper claims only** to be audited against the official codebase in Stage 2.

---

### 1.1 Exact Citation & Provenance (Paper-Claimed)

| Field | Paper-Claimed Value |
| :--- | :--- |
| **Paper ID** | `01_seq2synth` |
| **Title** | *Seq2Synth: Benchmarking Temporal Fidelity in Synthetic Sequential Tabular Data* |
| **Authors** | Kiwan Kwon$^*$ (UNIST), Kangmin Kim$^*$ (UNIST), Hojin Lee (UNIST), Yeseong Jung (UNIST), Hyeongwoo Kong (HUFS), Vamsi K. Potluru (Independent Researcher, NY, USA), Saerom Park$^\dagger$ (UNIST), Yongjae Lee$^\dagger$ (UNIST; LinqAlpha, NY, USA). ($^*$Equal contribution; $^\dagger$Corresponding authors.) |
| **arXiv Identifier & Version** | `arXiv:2607.15606v3` (initial submission `2026-07-17T03:59:35Z`; v3 updated `2026-08-31T04:42:25Z`; primary `cs.LG`, secondary `stat.ML`) |
| **Venue & Year** | Accepted at **CIKM '26** (*Proceedings of the 35th ACM International Conference on Information and Knowledge Management*, November 07–11, 2026, Rome, Italy) |
| **DOI / ISBN** | DOI: `10.1145/3799682.3841108` \| ISBN: `979-8-4007-2539-5/2026/11` |
| **License** | Creative Commons Attribution 4.0 International (`CC BY 4.0`) |
| **Document Scope** | 26 pages, 10 figures, 25 tables. Extended arXiv version: main text identical to CIKM '26 camera-ready; Appendix A appears in CIKM '26 proceedings; Appendices B–F consolidate the online supplementary material. |
| **Paper-Claimed Project / Code URL** | `https://seq2synth.github.io/` (Abstract: *"Project page and online appendices are available at: https://seq2synth.github.io/."*). **No direct GitHub repository URL** is given in the compiled text or PDF. |
| **BibTeX File** | [citation.bib](citation.bib) |

---

### 1.2 Benchmark & Paradigm Summary

- **Scope & Problem Formulation:** Seq2Synth is a **taxonomy-guided evaluation benchmark** (not a new generative model) for *synthetic sequential tabular data*—defined as relational datasets $\mathcal{T} = \{T_1, \ldots, T_D\}$ containing a target timestamped table $T = \{(x^{\text{key}}_i, x^{\text{time}}_i, \mathbf{r}_i)\}_{i=1}^N$, where $x^{\text{key}}_i$ identifies a persistent entity, $x^{\text{time}}_i \in \Omega$ is a timestamp, and $\mathbf{r}_i = (\mathbf{x}^{\text{num}}_i, \mathbf{x}^{\text{cat}}_i)$ mixes numerical and categorical attributes. Records grouped by entity $k$ and ordered by timestamp form trajectories $T(k) = \{(x^{\text{time}}_{k,j}, \mathbf{r}_{k,j})\}_{j=1}^{L_k}$ with $x^{\text{time}}_{k,1} \le \cdots \le x^{\text{time}}_{k,L_k}$.
- **4-Axis Dataset Taxonomy (Appendix B):**
  1. **Time Representation:** *Absolute* (shared global calendar $\mathbb{T}_{\text{global}}$) vs. *Relative* (per-trajectory lifecycle normalized to $x^{\text{time}}_{k,1} = 0$).
  2. **Sampling Regularity (Periodicity):** *Regular* (fixed canonical inter-arrival interval $c$) vs. *Irregular* (stochastic $\Delta t_{k,j} \sim P(\Delta t)$); Google Cluster is labeled `Both`.
  3. **Trajectory Dependence:** *Dependent* (entities share macro/calendar dynamics across trajectories; requires Absolute Time to evaluate) vs. *Independent* (isolated entities, $P(T(k), T(k')) = P(T(k))P(T(k'))$).
  4. **Schema Structure:** *Single* (one table, no external FK), *Linear* (one parent table $\to$ one child trajectory table), *Multi-Child* (`M-Child`, one parent $\to \ge 2$ child tables), *Multi-Parent* (`M-Parent`, child references $\ge 2$ parent tables), and combined *Multi-Child & Multi-Parent* (`M-C&P`, e.g., Coupon).
- **Evaluated Generative Models (10 total across paper + appendix, despite abstract/main text stating "eight generators"):**
  - **Core 8 models (Section 4.1, Table 3):**
    1. `ClavaDDPM` (Pang et al., NeurIPS 2024) — cluster-guided multi-relational diffusion
    2. `RCTGAN` (Gueye et al., ICASSP 2023) — row-conditional tabular GAN for relational DBs
    3. `RDBDiff` (Ketata et al., NeurIPS 2025/2026) — graph-conditional diffusion for relational DBs
    4. `REaLTabFormer` (`RTF`, Solatorio & Dupriez, 2023) — Seq2Seq Transformer for 1-hop linear schemas
    5. `RGCLD` (Hudovernik, NeurIPS 2024 TRL Workshop) — GNN + latent diffusion
    6. `RelDiff` (Hudovernik et al., 2025) — graph-based relational diffusion
    7. `SDV` (Patki et al., DSAA 2016) — hierarchical statistical/copula relational synthesizer
    8. `TabDiT` (Garuti et al., ICLR 2025) — autoregressive diffusion Transformer for tabular time series (**NOT trained by Seq2Synth authors**; evaluated on only 3 datasets—Rossmann, Berka, Airbnb—using pre-generated samples released by TabDiT's authors!)
  - **2 Additional Single-Table Models (Appendix F.1, Tables 13, 15, 16, 18, 21–25; evaluated ONLY on Citi Bike & CMAPSS):**
    9. `CPAR` (Zhang et al., 2022, in SDV) — conditional probabilistic autoregressive model
    10. `TabularARGN` (`TabARGN`, Tiwald et al., 2025) — autoregressive tabular generator
- **Metric Families (27 benchmark metrics in Table 9/10 + 8 static-distribution baseline metrics in Table 21 + 2 row-level privacy baselines `DCR`/`NNDR`):**
  1. **Static Distribution (`SD`, baseline from SynthCity/SyntheRela/SDMetrics):** 8 sub-metrics (`KSComplement`, `TVComplement`, `StatisticSimilarity`, `CorrelationSimilarity`, `RangeCoverage`, `CategoryCoverage`, `ContingencySimilarity`, `Statistic MSAS`) computed on raw outputs.
  2. **Timestamp Fidelity (`TS`, 7 sub-metrics: 5 new, 2 adapted):** `TemporalOrderConsistency`, `TimestampUniqueness`, `TemporalRangeCompliance`, `RegularityConsistency`, `GridCompleteness`, `TimeIntervalDistributionSimilarity`, `TrajectoryDurationSimilarity`. Computed on **raw generator outputs** before post-processing.
  3. **Cross-Sectional Fidelity (`CS`, 7 sub-metrics: all 7 adapted from SDMetrics):** Time-sliced `CS-KSComplement`, `CS-StatisticSimilarity`, `CS-RangeCoverage`, `CS-TVComplement`, `CS-CategoryCoverage`, `CS-CorrelationSimilarity`, `CS-ContingencySimilarity`. Applicable only to `Absolute Time` + `Dependent Trajectories`; computed on default `sparse` (NaN-fill) post-processed outputs.
  4. **Longitudinal Fidelity (`LG`, 5 sub-metrics: 4 adapted, 1 adopted):** Step-level `FirstDifferenceKSComplement` (numerical) and `TransitionMatrixTVDComplement` (categorical); trajectory-level `AutocorrelationSimilarity` (numerical), `TT-WassersteinDistance` (multivariate numerical spectral OT, fixed-length regular series only), and `MLD-TS` (adopted from TabDiT, binary real-vs-synthetic XGBoost detector). Computed on `interp-fill` post-processed outputs where complete trajectories are required.
  5. **Structural Fidelity (`ST`, 3 sub-metrics: 1 adopted, 2 adapted):** `SequenceLengthSimilarity` (all schemas, raw output), plus `TemporalCardinalityShapeSimilarity` (multi-child, raw output) and `DynamicKHopCorrelationSimilarity` (multi-child + regular + dependent, sparse variant).
  6. **Privacy (3 temporal + 2 row-level baselines):** Time-agnostic baselines `DCR`, `NNDR`; cross-sectional `CS-DCR`, `CS-NNDR` (adapted); sequential $n$-gram privacy `NGP(n) = 1 - NgramExposure(n)` for $n \in \{1, 3\}$ (new).
  7. **Utility (2 metrics):** `MLE-TS` (adopted from TabDiT, trajectory-level TSTR AUC with random 8:2 split) and `MLE-Temporal` (new, record-level TSTR AUC/$R^2$ under chronological split using history $\le t$).
- **Mixed-Type & Sequential Structure Handling:** Numerical and categorical attributes are handled via separate univariate/bivariate metric branches (KS/Statistic/Range/Correlation/FirstDiff/AutoCorr/TTW for numerical; TV/CategoryCoverage/Contingency/TransMatrix for categorical; joint embeddings for MLD-TS/MLE-TS/MLE-Temporal/privacy). A deterministic 5-stage post-processing repair pipeline (Sort $\to$ Time Alignment $\to$ Boundary Trimming $\to$ Deduplication $\to$ Selective Imputation) converts raw generator outputs into grid-aligned trajectories before computing `CS`, `LG`, `ST` (k-hop), and privacy metrics.

---

### 1.3 Complete Inventory of Tables & Figures

#### A. All 25 Tables (Verbatim CSVs in `tables_paper/`)

> **Seed / Variance Reporting Note:** Across **all 25 tables**, the paper reports **zero standard deviations (`± SD`), zero confidence intervals, and zero seed counts**. Every metric cell is a single point estimate.

| Table # | CSV File | LaTeX Label & Section | Caption Summary | Datasets | Models | Metrics & Direction |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Table 1** | [table_01.csv](tables_paper/table_01.csv) | `tab:benchmark_comparison` (Sec 3) | Comparison of existing synthetic tabular evaluation frameworks across 6 dimensions | — | 9 frameworks (SynthCity, SynthEval, SynMeter, RelBench, SyntheRela, SDV, TabularARGN, TabDiT, Seq2Synth) | Categorical support (`Yes` / `Partial` / `No`) |
| **Table 2** | [table_02.csv](tables_paper/table_02.csv) | `tab:dataset_taxonomy` (Sec 4.2) | Taxonomy of 13 sequential tabular datasets (first 7 = Core set, last 6 = Additional) | All 13 datasets | — | Domain, Time Rep., Periodicity, Traj. Indep., Data Struct. |
| **Table 3** | [table_03.csv](tables_paper/table_03.csv) | `tab:per-dataset` (Sec 4.2 / `main_table.tex`) | Per-dataset aggregate fidelity scores on the 7 core datasets across 5 dimensions | 7 core datasets | 8 core models (TabDiT on Rossmann/Berka/Airbnb only) | `SD`, `TS`, `CS`, `LG`, `ST` (all `↑`, in `[0,1]`) |
| **Table 4** | [table_04.csv](tables_paper/table_04.csv) | `tab:rank_disagreement` (Sec 4.2) | Rank disagreement between `SD` and temporal dimensions (`TS`, `CS`, `LG`, `ST`) | 7 core datasets + `Mean (per-ds)` + `Pooled` | Computed across models per dataset | Spearman $\rho$ and pair inversion rate (`Inv.`) |
| **Table 5** | [table_05.csv](tables_paper/table_05.csv) | `tab:ts-rossmann` (Sec 4.2) | Timestamp sub-metric scores on Rossmann before post-processing | Rossmann | 8 core models | `Order`, `Unique`, `Duration`, `Regularity`, `Grid` (all `↑`, `[0,1]`) |
| **Table 6** | [table_06.csv](tables_paper/table_06.csv) | `tab:cs-rossmann` (Sec 4.2) | Cross-sectional sub-metric profiles on Rossmann | Rossmann | 8 core models | `CS-KSComp`, `CS-TVComp`, `CS-StatSim`, `CS-CatCov`, `CS-ContSim` (all `↑`, `[0,1]`) |
| **Table 7** | [table_07.csv](tables_paper/table_07.csv) | `tab:privacy-rossmann` (Sec 4.2) | Privacy metric profiles on Rossmann | Rossmann | 8 core models | `DCR`, `CS-DCR` (`↑` raw dist); `NNDR`, `CS-NNDR`, `NGP(1)`, `NGP(3)` (`↑`, `[0,1]`) |
| **Table 8** | [table_08.csv](tables_paper/table_08.csv) | `tab:rho_corr_mle_ts_temporal` (Sec 4.2) | Spearman correlation between fidelity (`SD`, `long`, `all`) and utility (`MLE-TS`, `MLE-Temporal`) | 4 regular abs-time core datasets (Rossmann, Fannie Mae, Walmart, Freddie Mac) + `Average` | Computed across evaluated models | $\rho_{\mathrm{SD}}, \rho_{\mathrm{long}}, \rho_{\mathrm{all}}$ (`↑`) |
| **Table 9** | [table_09.csv](tables_paper/table_09.csv) | `tab:metric_applicability` (App A) | Applicability conditions, feature scope (`U`/`B`/`M`), and provenance of 27 metrics | — | — | Metadata catalog (7 New, 17 Adapted, 3 Adopted) |
| **Table 10** | [table_10.csv](tables_paper/table_10.csv) | `tab:metric_provenance` (App C) | Provenance, basis measure, citation, and exact modification for all 27 metrics | — | — | Provenance catalog |
| **Table 11** | [table_11.csv](tables_paper/table_11.csv) | `tab:dataset_statistics` (App E.3) | Detailed structural statistics of all 13 sequential tabular datasets | All 13 datasets | — | `# tables`, `# rows`, `# columns`, `# trajectories`, `avg traj. length` |
| **Table 12** | [table_12.csv](tables_paper/table_12.csv) | `tab:xgb_hparams` (App E.6) | XGBoost hyperparameter search grid for MLD-TS and MLE-TS | — | XGBoost evaluator | `max_depth`, `learning_rate`, `min_child_weight`, `n_estimators` |
| **Table 13** | [table_13.csv](tables_paper/table_13.csv) | `tab:single_table_results` (App F.1) | Aggregate fidelity scores for single-table datasets | Citi Bike, CMAPSS | 6 models (`ClavaDDPM, CPAR, RCTGAN, RTF, SDV, TabARGN`) | `SD`, `TS`, `CS`, `LG`, `ST` (all `↑`, `[0,1]`) |
| **Table 14** | [table_14.csv](tables_paper/table_14.csv) | `tab:complex_data_results` (App F.1) | Aggregate fidelity scores for complex-schema datasets | Coupon, Google Cluster, H&M, Home Credit | 6 relational models (SDV `--` on Home Credit) | `SD`, `TS`, `CS`, `LG`, `ST` (all `↑`, `[0,1]`) |
| **Table 15** | [table_15.csv](tables_paper/table_15.csv) | `tab:per-dataset-all` (App F.1) | Consolidated per-dataset aggregate fidelity scores across all 13 datasets | All 13 datasets | All 10 models | `SD`, `TS`, `CS`, `LG`, `ST` (all `↑`, `[0,1]`) |
| **Table 16** | [table_16.csv](tables_paper/table_16.csv) | `tab:mle_ts_whole` (App F.2) | Trajectory-level downstream utility (`MLE-TS`) across all 13 datasets | All 13 datasets | `Original` + 10 models | AUC (`↑`) |
| **Table 17** | [table_17.csv](tables_paper/table_17.csv) | `tab:mle_temporal_results` (App F.3) | Chronological record-level utility (`MLE-Temporal`) | Rossmann, Fannie Mae, Walmart, Freddie Mac | 8 models (TabDiT on Rossmann only) | $R^2$ (Rossmann, Walmart), AUC (Fannie Mae, Freddie Mac) (all `↑`) |
| **Table 18** | [table_18.csv](tables_paper/table_18.csv) | `tab:mld_ts_whole` (App F.4) | Trajectory detection test accuracy (`MLD-TS`) for `child` and `merged` settings | All 13 datasets (× 2 settings) | `Original` + 10 models | Binary detection accuracy (`↓`, closer to `0.5` is better) |
| **Table 19** | [table_19.csv](tables_paper/table_19.csv) | `tab:privacy-online` (App F.5) | Privacy metric profiles on the 6 remaining core datasets | Berka, Airbnb, PTB-XL, Fannie Mae, Freddie Mac, Walmart | 7–8 core models per dataset | `DCR`, `CS-DCR` (`↑` raw dist); `NNDR`, `CS-NNDR`, `NGP(1)`, `NGP(3)` (`↑`, `[0,1]`) |
| **Table 20** | [table_20.csv](tables_paper/table_20.csv) | `tab:tt_wasserstein` (App F.6) | `TT-Wasserstein` distance after `Interpolation-fill` | Rossmann, Walmart, PTB-XL | `Original` + 7–8 core models | Raw `TT-W` distance (`↓`) |
| **Table 21** | [table_21.csv](tables_paper/table_21.csv) | `tab:submetric-sd` (App F.6 / `all_submetric_tables.tex`) | All 8 static-distribution (`SD`) sub-metrics across all 13 datasets | All 13 datasets | 5–8 models/dataset (87 rows) | 8 SDMetrics sub-metrics (all `↑`, `[0,1]`) |
| **Table 22** | [table_22.csv](tables_paper/table_22.csv) | `tab:submetric-ts` (App F.6 / `all_submetric_tables.tex`) | All 7 timestamp (`TS`) sub-metrics across all 13 datasets | All 13 datasets | 5–8 models/dataset (87 rows) | 7 timestamp sub-metrics (all `↑`, `[0,1]`) |
| **Table 23** | [table_23.csv](tables_paper/table_23.csv) | `tab:submetric-cs` (App F.6 / `all_submetric_tables.tex`) | All 7 cross-sectional (`CS`) sub-metrics across 8 applicable datasets | Rossmann, Berka, Fannie Mae, Walmart, Freddie Mac, Citi Bike, Coupon, H&M | 6–8 models/dataset (55 rows) | 7 CS sub-metrics (all `↑`, `[0,1]`) |
| **Table 24** | [table_24.csv](tables_paper/table_24.csv) | `tab:submetric-long` (App F.6 / `all_submetric_tables.tex`) | All 4 non-MLD longitudinal (`LG`) sub-metrics across all 13 datasets | All 13 datasets | 5–8 models/dataset (87 rows) | `FirstDiff`, `TransMat`, `AutoCorr`, `TT-Wasserstein [1 - TT-W]` (all `↑`, `[0,1]`) |
| **Table 25** | [table_25.csv](tables_paper/table_25.csv) | `tab:submetric-struct` (App F.6 / `all_submetric_tables.tex`) | All 3 structural (`ST`) sub-metrics across all 13 datasets | All 13 datasets | 5–8 models/dataset (87 rows) | `SequenceLength`, `TemporalCardinalityShape`, `DynamicKHopCorrelation` (all `↑`, `[0,1]`) |

#### B. All 10 Figures (Full Extraction in [figures_paper.md](figures_paper.md))

| Figure # | File | LaTeX Label & Section | Type | Summary & Key Visual/Numeric Takeaway |
| :---: | :--- | :--- | :--- | :--- |
| **Figure 1** | `figs/motivation.pdf` | `fig:motivation` (Sec 1) | Conceptual + illustrative | 4-panel motivation (Marginal vs. Timestamp, CS, Trajectory-level) illustrating ClavaDDPM temporal failures hidden by marginal distributions. |
| **Figure 2** | `figs/metrics_overview.pdf` | `fig:metrics_overview` (Sec 3) | Schematic | 4-column overview of Timestamp, Cross-Sectional, Longitudinal, and Structural fidelity dimensions. |
| **Figure 3** | `figs/rossmann_lg_heatmap.pdf` | `fig:rossmann_lg_heatmap` (Sec 4.2) | Empirical heatmap | 8 models × 3 LG sub-metrics captioned as Rossmann (`interp-fill`). **Severe anomaly:** 7 non-TabDiT models plot Fannie Mae's `FirstDiff`/`AutoCorr` values instead of Rossmann's (contradicting Table 24). |
| **Figure 4** | `figs/st_walmart.pdf` | `fig:st_walmart` (Sec 4.2) | Empirical bar chart | 7 models × 3 ST sub-metrics on Walmart; bar labels match Table 25 and average exactly to Table 3/15 `ST`. `RTF` collapses (`0.322 / 0.420 / 0.811`); `RDBDiff` leads (`1.000 / 0.709 / 0.953`). |
| **Figure 5** | `figs_extended/post_processing.pdf` | `fig:postprocessing_online` (App D) | Schematic | 5-stage deterministic temporal repair pipeline (`Sort` $\to$ `Align` $\to$ `Trim` $\to$ `Dedup` $\to$ `Selective Imputation`); badges skip `ρ_4` (`ρ_1, –, ρ_3, ρ_5, ρ_6`). |
| **Figure 6** | `figs_extended/imputation_sensitivity.pdf` | `fig:imputation_sensitivity` (App E.2) | Empirical rank plot | Longitudinal model ranks across 4 Stage-5 variants (`default, id_fill, prev_fill, interp_fill`) on Rossmann & Walmart; ranks largely stable (`interp_fill` matches Table 3/15 `LG` ranks exactly). |
| **Figure 7** | `figs_extended/rossmann_tabdit_ttw.png` | `fig:rossmann_tabdit_ttw` (App F.6) | Empirical 2×2 line plot | Rossmann `Sales`/`Customers` raw & first-differenced trajectories (`t = 1..61`) for Real + 8 models. Legend TTW values contradict Table 20 on `RDBDiff` (`0.096` vs `0.136`) and `RGCLD` (`0.118` vs `0.096`). |
| **Figure 8** | `figs_extended/case_study_1.png` | `fig:case_duplicate_missing` (App F.7.1) | Empirical dot-stack | Single trajectory (`Aug–Oct 2014`, 62 daily slots): Real `unique=62` vs. Synthetic `unique=33, dup=29, missing=29, out-left=0, out-right=0`. |
| **Figure 9** | `figs_extended/case_study_2.png` | `fig:case_out_of_range` (App F.7.1) | Empirical dot-stack | Single trajectory (`2011-Dec`, 5 weekly slots): Real `unique=5` vs. Synthetic `unique=5, dup=0, out-left=1, out-right=0` (left-boundary violation; alt-text erroneously says right-hand boundary). |
| **Figure 10** | `figs_extended/case_study_3.png` | `fig:case_span_truncation` (App F.7.1) | Empirical dot-stack | Single trajectory (`Aug–Oct 2014`, 62 daily slots): Real `unique=62` vs. Synthetic `unique=17, dup=0, missing=0, out-left=0, out-right=0` (concentrated in final 17 days). |

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### A. Datasets & Raw Sources (Table 2, Table 11, Appendices E.3–E.5, `references.bib`)

| # | Dataset | Subset | Domain | Raw Source Cited | Taxonomy (Time / Period / Dep / Struct) | # Tables | # Rows (Total) | # Cols | # Trajectories | Avg Traj. Length | Claimed Subsampling / Restructuring (App E.5) |
| :-: | :--- | :---: | :--- | :--- | :--- | :-: | --: | :-: | --: | --: | :--- |
| 1 | **Rossmann** | Core | Retail | TabDiT~\cite{tabdit} | Abs / Reg / Dep / Linear | 2 | 13,826 | 20 | 223 | 61.00 | **TabDiT test-set split** used directly as real dataset for all 7 baselines (`223` parent + `223×61 = 13,603` child = `13,826`); pre-generated TabDiT samples reused directly. |
| 2 | **Berka** | Core | Finance | TabDiT~\cite{tabdit} | Abs / Irreg / Dep / Linear | 2 | 45,666 | 19 | 900 | 49.74 | **TabDiT test-set split** used directly as real dataset (`900` parent + `44,766` child = `45,666`); pre-generated TabDiT samples reused directly. |
| 3 | **Fannie Mae** | Core | Finance | Fannie Mae Single-Family Loan Perf. (updated Jan 30, 2026) | Abs / Reg / Dep / Linear | 2 | 2,992,782 | 47 | 183,777 | 15.28 | Loan records reported **after 2024**; original single table split into parent (static loan attributes) + child (time-varying records). |
| 4 | **Walmart** | Core | Retail | SyntheRela~\cite{syntherela} | Abs / Reg / Dep / M-Child | 3 | 15,317 | 20 | 45 | 334.38 | Subsampled Walmart dataset from SyntheRela (3 tables: 1 parent `stores` + 2 child tables; prose calls it "fixed-length trajectories", though avg length is `334.38`). |
| 5 | **AirBnB** | Core | Retail | TabDiT~\cite{tabdit} | Rel / Irreg / Dep / Linear | 2 | 40,281 | 32 | 1,942 | 19.74 | **TabDiT test-set split** used directly as real dataset (`~1,942` parent + `~38,339` child = `40,281`); pre-generated TabDiT samples reused directly. |
| 6 | **PTB-XL** | Core | Health | PhysioNet v1.0.3 (`10.13026/kfzx-aw45`) | Rel / Reg / Indep / Linear | 2 | 101,000 | 35 | 1,000 | 100 | Official preprocessing code; 100 Hz recordings (1,000 steps) downsampled to **100 steps** with added relative `step` column; **1,000 `ecg_id`s** randomly subsampled; high-NaN columns dropped; split into parent metadata (`1,000`) + child ECG (`100,000`). |
| 7 | **Freddie Mac** | Core | Finance | Freddie Mac Single-Family Loan-Level (Release 46, 2026) | Abs / Reg / Dep / Linear | 2 | 536,578 | 39 | 43,966 | 11.20 | Loan records reported **after 2024**. |
| 8 | **Citi Bike** | Add. | Transport | Kaggle (`sujan97/citibike-system-data`, 2013) | Abs / Irreg / Dep / Single | 1 | 559,644 | 15 | 5,793 | 96.61 | Single table of bike trip sessions (`5,793 × 96.61 ≈ 559,644`); no further subsampling details specified in App E.5. |
| 9 | **CMAPSS** | Add. | Industry | NASA Prognostics Data Repository (2008) | Rel / Reg / Indep / Single | 1 | 160,359 | 26 | 709 | 226.18 | All **four simulation subsets** (FD001–FD004) merged into a single unified table (`709 × 226.18 ≈ 160,359`). |
| 10 | **Coupon** | Add. | Retail | Kaggle (`coupon-purchase-prediction`, 2015) | Abs / Irreg / Dep / M-C&P | 5 | 259,833 | 38 | 22,873 | 5.41 | 5-table multi-parent, multi-child 2-hop schema (users, coupons, views, purchases); no subsampling details specified in App E.5. |
| 11 | **Google Cluster** | Add. | IT | Google Cluster Traces v2 (May 2011) | Rel / Both / Indep / M-Child | 5 | 756,167 | 47 | 498 | 1,019.20 | First **5 shards** taken; **500 machine IDs** randomly subsampled (`498` trajectories remain); static job columns separated into root table `jobs`; `machine_events` & `machine_attributes` dropped. Relative 600-second units. |
| 12 | **H&M** | Add. | Retail | Kaggle (`h-and-m-personalized-fashion-recommendations`, 2022) | Abs / Irreg / Dep / M-Parent | 3 | 297,879 | 36 | 10,000 | 24.03 | **10,000 customer IDs** randomly subsampled; images excluded; only matching subsampled articles retained in `articles` table (2 parents + 1 child). |
| 13 | **Home Credit** | Add. | Finance | Kaggle (`home-credit-default-risk`, 2018) | Rel / Reg / Dep / M-Child | 7 | 1,263,300 | 218 | 10,000 | 36.35 | **10,000 IDs** randomly subsampled from full dataset; 7 tables (218 columns total; >120 in `application` table). |

#### B. Data Preprocessing & Post-Processing (Appendices D & E.1)

- **Input Preprocessing (Appendix E.1):**
  - Numerical missing values: **mean-imputed** (rounded for integer columns).
  - Categorical missing values: filled with placeholder **`?`**.
  - Hash-based IDs: globally integerized to maintain relational integrity.
  - Subsampling: performed at the trajectory (primary key) level on large datasets; **no random seeds** are reported for subsampling.
  - Scaling / Rare-category grouping: **Not mentioned** in the paper; generators are claimed to run with *"default hyperparameters and configurations from their official repositories or the SyntheRela benchmark"*.
  - Hardware: NVIDIA RTX 6000 Ada GPUs.
- **Deterministic 5-Stage Evaluation Post-Processing Pipeline (Appendix D, Figure 5):**
  - **Pre-pipeline (Raw outputs):** Static Distribution (`SD`), all Timestamp metrics (`TS`), and 2 of 3 Structural metrics (`SequenceLengthSimilarity`, `TemporalCardinalityShapeSimilarity`) are evaluated on raw generator outputs.
  - **Stage 1 — Chronological Sorting:** Ascending sort by $(x^{\text{key}}, x^{\text{time}})$.
  - **Stage 2 — Time Representation Alignment:** Snap synthetic timestamps to canonical grid at interval $c$ anchored to canonical period boundaries (e.g., first day of month); non-calendar outputs anchored at earliest real period with $c$-spaced increments.
  - **Stage 3 — Temporal Boundary Trimming:** Remove records outside real support $[T_{\min}, T_{\max}]$.
  - **Stage 4 — Deduplication:** Retain first occurrence of duplicate $(x^{\text{key}}, x^{\text{time}})$ pairs.
  - **Stage 5 — Selective Imputation (regular series only, within each trajectory's observed range):** Four variants:
    - `sparse` (default; NaN insertion — used for `CS`, `ST` Dynamic K-Hop, and irregular/independent datasets).
    - `id-fill` (within-trajectory mean/mode).
    - `prev-fill` (forward-fill, backward-fill for leading gaps).
    - `interp-fill` (linear interpolation for numerical, forward/backward fill for categorical — used for `LG` when complete trajectories are required, and for `TT-Wasserstein` in Table 20).
  - Intervention ratio logged at each stage: $\rho_s = (N^{\text{mod}}_s + N^{\text{drop}}_s) / N^{\text{in}}_s$, though **zero $\rho_s$ values are actually reported anywhere in the paper** despite Appendix D.2 stating *"the intervention ratio $\rho_5$ must always be reported alongside metric scores"*.

#### C. Split Topology & Authors' Explicit Motivation (Per Dataset / Protocol Layer)

Seq2Synth operates with **three distinct split layers** across generation, fidelity/privacy evaluation, and downstream utility evaluation—and mixes split conventions across dataset subsets:

| Dataset Group / Evaluation Layer | Split Topology Classification | Exact Paper Claim & Authors' Explicit Motivation |
| :--- | :--- | :--- |
| **Generator Training vs. Fidelity/Privacy Evaluation — Rossmann (`223` stores), Berka (`900` accounts), AirBnB (`1,942` users)** | **`ENTITY_HOLDOUT` (upstream TabDiT split reused as a `NO_HOLDOUT_POPULATION` real-data target for the other 7 baselines!)** | Appendix E.5 states verbatim: *"For Rossmann, AirBnB, and Berka, we consider test-set splits that authors of TabDiT [8] provided are used as the real datasets for evaluating all seven baseline models, while TabDiT-generated samples are directly used."* **Motivation:** TabDiT did not release inference code (confirmed in commented-out footnote `appendix_online.tex:1290`), only pre-generated synthetic datasets matching its held-out test splits (`223` stores for Rossmann, `900` accounts for Berka, `~1,942` users for AirBnB). To compare the other 7 models against TabDiT's released samples, the authors treat TabDiT's **test split** as the complete real dataset on which all 7 baselines are trained and evaluated (**critical caveat:** whether the 7 baselines were trained on the TabDiT *test* split itself—i.e., `NO_HOLDOUT_POPULATION` on that subset—or trained on TabDiT's *train* split and evaluated against the *test* split is ambiguous in the prose and must be checked in Stage 2!). |
| **Generator Training vs. Fidelity/Privacy Evaluation — All Other 10 Datasets (Walmart, Fannie Mae, Freddie Mac, PTB-XL, Citi Bike, CMAPSS, Coupon, Google Cluster, H&M, Home Credit)** | **`NO_HOLDOUT_POPULATION` / `RELATIONAL_RDB`** *(no generator train/test holdout is mentioned anywhere for fidelity or privacy)* | The paper describes subsampling trajectories into a single curated relational database per dataset (Table 11) and comparing real table $T$ against synthetic table $\hat{T}$ directly for all `SD`, `TS`, `CS`, `LG`, `ST`, and privacy metrics (`DCR`, `CS-DCR`, `NNDR`, `CS-NNDR`, `NGP(n)`). **Authors' Implicit Motivation:** Follows the SyntheRela (`syntherela`) relational generation evaluation paradigm where a generator fits a curated relational population $T$ and generates a synthetic population $\hat{T}$ of matching schema/scale to assess distributional, temporal, relational, and memorization fidelity against $T$. *(Exception: `Original` baseline in Table 20 TT-Wasserstein is computed between "two randomly split subsets of the real data" to measure natural entity heterogeneity.)* |
| **Evaluator Layer 1 — `MLD-TS` (Table 18, App E.6)** | **Post-hoc Random 8:2 Split (Real + Synthetic Combined)** | Real and synthetic trajectories are combined, embedded via $z_k = \psi(T(k))$, and randomly split **8:2** (train:test) for a binary XGBoost discriminator. **Motivation:** Adopted unchanged from TabDiT to test whether a learned trajectory classifier can distinguish synthetic from real sequences. |
| **Evaluator Layer 2 — `MLE-TS` (Table 16, App A.5 & E.6)** | **Post-hoc Random 8:2 TSTR Split (Entity/Trajectory Level)** | Training set uses synthetic trajectory embeddings only; test set uses held-out real trajectory embeddings only, following an **8:2** split ratio (train on synthetic, test on real; entity-level binary classification AUC). **Motivation:** Adopted from TabDiT to measure whether synthetic trajectories preserve predictive entity-level structure across all 13 datasets. |
| **Evaluator Layer 3 — `MLE-Temporal` (Table 17, Sec 4.2, App A.5 & F.3)** | **`CHRONOLOGICAL_SPLIT` (Record Level; 4 regular absolute-time core datasets only)** | Evaluated exclusively on **Rossmann** ($R^2$), **Walmart** ($R^2$), **Fannie Mae** (AUC), and **Freddie Mac** (AUC). For each trajectory $k$ and prediction time $t$, embedding $z_{k,t}^a = \psi(T^a(k)_{\le t})$ uses only history up to $t$; predictor trained on earlier synthetic observations is tested on held-out real observations from **later timestamps**. **Authors' Exact Motivation:** *"MLE-Temporal conditions on the history observed up to a prediction time under a chronological split, which requires absolute time and a regular observation grid... provides a stricter test than the random-split MLE-TS protocol because synthetic data must support forward-looking temporal prediction."* **Omission:** Exact cutoff dates/ratios, feature embeddings $\psi$, target column definitions for `MLE-Temporal`, and regression/classification model family for `MLE-Temporal` are **NOT specified** in the paper text! |

#### D. Evaluation Protocol & Exact Metric Formulas (Appendices A & E.6)

- **Aggregation Formula (Claimed in Section 3.2 & Appendix A.1):**
  - Univariate (`U`) metrics are averaged uniformly over applicable features $\mathcal{F}$; bivariate (`B`) metrics uniformly over applicable feature pairs $\mathcal{P}$; multivariate (`M`) metrics operate jointly.
  - Dimension-level aggregate scores (`SD`, `TS`, `CS`, `LG`, `ST` in Tables 3, 13, 14, 15) are claimed to be the **uniform unweighted arithmetic mean** of the sub-metrics applicable to that dataset, all oriented higher-is-better in $[0,1]$.
- **Timestamp Fidelity (`TS`, Appendix A.2 — raw outputs):**
  - `TemporalOrderConsistency`: $1 - \frac{\sum_k \sum_{j=2}^{L_k} \mathbb{I}(\Delta t_{\text{synth},k,j} < 0)}{\sum_k (L_k - 1)}$.
  - `TimestampUniqueness`: $1 - \frac{\sum_k \sum_{j=2}^{L_k} \mathbb{I}(\Delta t_{\text{synth},k,j} = 0)}{\sum_k (L_k - 1)}$.
  - `TemporalRangeCompliance`: $1 - \frac{1}{N_{\text{synth}}} \sum_k \sum_j V_{k,j}$ (within $\Omega_{\text{real}}$; relative time also requires $x^{\text{time}}_{k,1} = 0$).
  - `RegularityConsistency` (regular only): $1 - \frac{\sum_k \sum_{j=2}^{L_k} \mathbb{I}(|\Delta t_{\text{synth},k,j} - c| > \epsilon)}{\sum_k (L_k - 1)}$, with $\epsilon = 0.01 c$.
  - `GridCompleteness` (regular only): $\frac{\sum_g \min(M_{\text{real}}(g), M_{\text{synth}}(g))}{\sum_g M_{\text{real}}(g)}$.
  - `TimeIntervalDistributionSimilarity` (irregular only): $1 - \sup_{\Delta t} |F_{\text{real}}(\Delta t) - F_{\text{synth}}(\Delta t)|$.
  - `TrajectoryDurationSimilarity`: $1 - \sup_D |F_{\text{real}}(D) - F_{\text{synth}}(D)|$, where $D_k = x^{\text{time}}_{k,L_k} - x^{\text{time}}_{k,1}$.
- **Cross-Sectional Fidelity (`CS`, Appendix A.3 — sparse variant):**
  - Temporal domain partitioned into $\Omega = \bigsqcup_{l=1}^B \Omega_l$; base SDMetrics measure $\mu$ lifted as $\mu_{\text{CS}}(T, \hat{T}) = \frac{1}{B} \sum_{l=1}^B \mu(T|_l, \hat{T}|_l)$ (exact partition granularity $B$ / bin width per dataset is **not specified** in the paper).
  - 7 sub-metrics: `CS-KSComplement` ($1 - \sup_x |F_{T_l} - F_{\hat{T}_l}|$), `CS-StatisticSimilarity` ($1 - \frac{|S(T_l) - S(\hat{T}_l)|}{\max_{l'} S(T_{l'}) - \min_{l'} S(T_{l'}) + \epsilon}$ for $S \in \{\text{mean, median, std}\}$), `CS-RangeCoverage`, `CS-TVComplement` ($1 - \frac{1}{2}\sum_c |P_{T_l}(c) - P_{\hat{T}_l}(c)|$), `CS-CategoryCoverage` ($\frac{|C_{T_l} \cap C_{\hat{T}_l}|}{|C_{T_l}|}$ excluding empty real partitions), `CS-CorrelationSimilarity` ($1 - \frac{|\rho_{T_l} - \rho_{\hat{T}_l}|}{2}$), `CS-ContingencySimilarity` ($1 - \frac{1}{2}\sum_{a,b} |P_{T_l}(a,b) - P_{\hat{T}_l}(a,b)|$).
- **Longitudinal Fidelity (`LG`, Appendix A.4 — interp-fill where required):**
  - `FirstDifferenceKSComplement`: $1 - \sup_\delta |F^\Delta_{\text{real}}(\delta) - F^\Delta_{\text{synth}}(\delta)|$ on pooled $\Delta x_{k,j} = x_{k,j} - x_{k,j-1}$.
  - `TransitionMatrixTVDComplement`: $1 - \frac{1}{2|C||\mathcal{T}|}\sum_{t \in \mathcal{T}} \sum_{i,j \in C} |P^r_t(j|i) - P^s_t(j|i)|$.
  - `AutocorrelationSimilarity`: $1 - \frac{1}{2H}\sum_{h=1}^H |\rho^{\text{real}}_h - \rho^{\text{synth}}_h|$, $H = \min(L/4, 50)$; computed per-trajectory and averaged for independent trajectories, or on the cross-sectional mean trajectory for dependent trajectories with shared absolute time.
  - `TT-WassersteinDistance`: z-score normalize each $X \in \mathbb{R}^{L_k \times C}$, first-difference, compute DFT magnitudes $\phi^{(c)}(X) = |\mathrm{DFT}(z^{(c)}_t - z^{(c)}_{t-1})_{1:F}|$, concatenate $\phi(X)$, compute 2-Wasserstein distance $D_{\text{TTW}} = (\min_{\Gamma \in \Pi(a,b)} \sum_{i,j} \Gamma_{ij} \|\phi(X^{\text{real}}_i) - \phi(X^{\text{synth}}_j)\|^2)^{1/2}$. Reported raw (`↓`) in Table 20; claimed to be converted to $1 - \mathrm{TT\text{-}W}$ (`↑`) when entering `LG` (Table 24).
  - `MLD-TS`: Adopted from TabDiT (trajectory embedding $z_k = \psi(T(k))$ — paper does not explicitly name `tsfresh` or the exact feature extractor inside $\psi$, only says it reuses TabDiT's embedding; classifier is **XGBoost** with hyperparameters sampled per seed from Table 12: `max_depth` $\in \{3,5,7,9\}$, `learning_rate` $\in \{0.01,0.03,0.05,0.10\}$, `min_child_weight` $\in \{1,3\}$, `n_estimators` $= 50$; evaluated in both `child` and `merged` settings; **number of seeds and folds are NOT stated**).
  - **Note on `LD-SR`:** Seq2Synth does **NOT** include `LD-SR` anywhere in the paper.
- **Structural Fidelity (`ST`, Appendix A.5):**
  - `SequenceLengthSimilarity`: $1 - \sup_L |F_{\text{real}}(L) - F_{\text{synth}}(L)|$ (all schemas).
  - `TemporalCardinalityShapeSimilarity`: $1 - \sup_s |F_{\text{real}}(s) - F_{\text{synth}}(s)|$ over child counts $s$ inside aligned temporal windows (multi-child schemas).
  - `DynamicKHopCorrelationSimilarity`: $1 - \frac{1}{|\mathbb{T}_{\text{eval}}|} \sum_{t \in \mathbb{T}_{\text{eval}}} \frac{|\rho_{\text{real}}(t) - \rho_{\text{synth}}(t)|}{2}$, default $k=1$ (multi-child + regular + dependent).
- **Privacy (Appendix A.5):**
  - `DCR`: $\operatorname{Median}_i (\min_j \|X^{(i)}_{\text{real}} - X^{(j)}_{\text{synth}}\|_2)$ over numerical feature vectors (raw unnormalized Euclidean distance; higher = safer).
  - `NNDR`: Median ratio of 1st- to 2nd-nearest synthetic neighbor distance per real record (higher = safer).
  - `CS-DCR` / `CS-NNDR`: Restrict neighbor search to records with identical timestamp / temporal partition $\hat{x}^{\text{time}}_j = x^{\text{time}}_i = t$, taking median over $t$ of within-slice medians.
  - `NGP(n)`: $1 - \mathrm{NgramExposure}(n)$, where $\mathrm{NgramExposure}(n) = \frac{1}{|\hat{\mathcal{K}}|} \sum_{k \in \hat{\mathcal{K}}} \frac{1}{|G_k^{(n)}|} \sum_{g \in G_k^{(n)}} \mathbb{I}(g \in \mathcal{G}_{\text{real}}^{(n)})$ over discretized synthetic trajectory $n$-grams ($n \in \{1,3\}$; exact discretization bins/encoding are **not specified** in the paper).
- **Utility (`MLE-TS` & `MLE-Temporal`, Appendix A.5 & E.6):**
  - `MLE-TS`: XGBoost (same grid as Table 12), TSTR AUC on 13 binary entity-level tasks explicitly defined in Appendix E.6 (`Airbnb: n_sessions_ge_17`, `Berka: region_is_moravia`, `Citi Bike: mode_gender_is_1`, `CMAPSS: final_s11_high_regime`, `Coupon: sex_is_m`, `Fannie Mae & Freddie Mac: property_type_is_4`, `Google Cluster: scheduling_class_ge_2`, `H&M: fashion_news_regularly`, `Home Credit: TARGET`, `PTB-XL: sex`, `Rossmann: Promo2`, `Walmart: store_type_is_A`).
  - `MLE-Temporal`: Record-level chronological TSTR (`R^2` on Rossmann and Walmart; `AUC` on Fannie Mae and Freddie Mac). Exact target variables, time cutoffs, history window/embedding $\psi$, and predictor architecture are **omitted** from the paper text.

---

#### E. Paper-Claimed Code/Data Availability & Severe Paper-Internal Anomalies Discovered in Stage 1

**Code & Data Availability (Paper Claims):**
- The abstract links `https://seq2synth.github.io/` for the project page and online appendices. No direct GitHub URL, commit hash, Zenodo DOI, or license for the code itself is printed in the PDF (the paper carries `CC BY 4.0`).
- TabDiT inference code was unavailable to the authors (explicitly noted in Appendix E.5 and commented LaTeX footnote); pre-generated TabDiT synthetic outputs were reused directly on 3 datasets.

**Critical Paper-Internal Anomalies & Self-Contradictions (Verified Directly From `tex_src/` & Figures):**

1. **Aggregate Table 3 / Table 15 Cannot Be Reproduced from Sub-Metric Tables 21–25 (`CS`, `LG`, and `ST` Fail Unweighted-Mean Check):**
   - **Exact matches:** `SD` (Table 21 $\to$ Table 15: **87/87** pairs match to $\le 0.0006$) and `TS` (Table 22 $\to$ Table 15: **87/87** pairs match to $\le 0.0007$) verify the unweighted-mean aggregation rule.
   - **`CS` mismatch (30/55 pairs fail, max diff `0.4139`):**
     - On **Rossmann**, **Table 6** (`tab:cs-rossmann`) and **Table 23** (`tab:submetric-cs`) report **completely different numbers** for all categorical CS metrics (`CS-TVComp`, `CS-CatCov`, `CS-ContSim`) and a small discrepancy on SDV `CS-KSComp` (`0.562` vs `0.565`). Example (`ClavaDDPM`): Table 6 has `TV=0.912, CatCov=0.969, ContSim=0.828`, whereas Table 23 has `TV=0.547, CatCov=0.556, ContSim=0.269`; for `SDV`, Table 6 has `0.496 / 0.734 / 0.263`, whereas Table 23 has **`0.000 / 0.000 / 0.000`**! Combining Table 6 with Table 23's `Corr` and `Range` reproduces Table 3/15 Rossmann `CS` to $\le 0.001$ for all 8 models (`ClavaDDPM=0.912, TabDiT=0.965, SDV=0.635`), proving Table 23 came from a different/corrupted run!
     - On **Fannie Mae**, Table 23 reports signed zeros (`-0.000` / `0.000`) for `TV`, `CatCov`, `ContSim` on 5 of 7 models (`ClavaDDPM, RCTGAN, RDBDiff, RelDiff, SDV`), yielding a 7-metric mean of `0.414–0.551`, yet Table 3/15 reports `0.772–0.965`!
     - On **Walmart**, Table 23 reports `ContSim = 0.000` for `ClavaDDPM` and `RDBDiff` (`--` for `SDV`), yielding 7-metric means `~0.61–0.63`, yet Table 3/15 reports `0.867` and `0.896`.
     - Smaller discrepancies also appear on **Berka** (6/8 models, max diff `0.020`) and **H&M** (4/6 models, max diff `0.109`).
   - **`LG` mismatch (64/87 pairs fail, max diff `0.4665`):**
     - On **CMAPSS**, Table 24 has 2 sub-metrics averaging `0.834–0.913`, yet Table 13/15 reports `LG = 0.425–0.618`!
     - On **Google Cluster**, Table 24 has 2 sub-metrics averaging `0.708–0.800`, yet Table 14/15 reports `LG = 0.455–0.516`!
     - On **Coupon**, `RelDiff` (`0.908`) and `SDV` (`0.837`) in Table 14/15 match `mean(Table 24)` **exactly** (dividing by 3), whereas `ClavaDDPM, RCTGAN, RDBDiff, RGCLD` (`0.636, 0.626, 0.668, 0.674`) are $\approx 3/4$ of their Table 24 means (`0.843, 0.829, 0.884, 0.891`) — an **inconsistent denominator/sub-metric set within the same dataset** that artificially ranks `SDV` (`0.837`) above `RGCLD` (`0.674`) and `RDBDiff` (`0.668`)!
     - On **Rossmann**, Table 24's 4-metric means (`0.831–0.981`) exceed Table 3/15 (`0.789–0.975`) on all 8 models (e.g., `SDV`: `0.831` vs `0.789`; commented-out draft text in `extended_version.tex:1279` reveals `SDV LG-TransMat` was `0.701` when Table 3 was built, giving `(0.900+0.701+0.675+0.880)/4 = 0.789`!).
   - **`ST` mismatch (6/87 pairs fail — exclusively Coupon, all 6 models, max diff `0.032`):** Every other dataset (81/87 pairs, including Walmart) matches `mean(Table 25)` exactly, but all 6 models on Coupon disagree with Table 25 (`ClavaDDPM 0.974` vs `0.968`, `RGCLD 0.949` vs `0.972`, `SDV 0.895` vs `0.863`).
2. **Table 3 vs. Table 15 Transposition Error on Berka `ST`:**
   - **Table 3** (`main_table.tex:473`) reports Berka `ST` as `RTF = 1.000` (bold) and `RelDiff = 0.952`.
   - **Table 15** (`appendix_online.tex:831`) and **Table 25** (`all_submetric_tables.tex:536–538`) report **`RelDiff = 1.000`** (bold) and **`RTF = 0.952`**.
   - **Table 4** (`tab:rank_disagreement`) reports Berka `SD vs ST` Spearman $\rho = 0.497$, which matches **Table 15** (`0.497`), NOT Table 3 (`0.982`). Thus Table 3 contains a manual swap typo.
3. **Figure 3 (`figs/rossmann_lg_heatmap.pdf`) Plots Fannie Mae Data Under a "Rossmann" Caption:**
   - All 7 non-TabDiT models in Figure 3 display **Fannie Mae's** exact `FirstDiff` and `AutoCorr` values from Table 24 (e.g., `SDV AutoCorr = 0.932`, `RTF AutoCorr = 0.693`), whereas Table 24 **Rossmann** has the opposite ordering (`SDV AutoCorr = 0.675` worst, `RTF AutoCorr = 0.941` second-best). Section 4.2 prose explicitly interprets these erroneous Fannie Mae numbers as Rossmann findings!
4. **Three-Way `TT-Wasserstein` Contradiction (Table 20 vs. Figure 7 vs. Table 24):**
   - **Figure 7** legend (Rossmann): `RDBDIFF (TTW=0.096)`, `RGCLD (TTW=0.118)`.
   - **Table 20** (Rossmann): `RDBDiff = 0.136`, `RGCLD = 0.096` (`0.096` shifted between models; `0.118` vanished).
   - **Table 24** (`1 - TT-W` column): **0 out of 22 entries** across Rossmann, Walmart, and PTB-XL equal `1 - Table20` (e.g., Rossmann `TabDiT`: `1 - 0.045 = 0.955` vs. Table 24 `0.991`; PTB-XL `ClavaDDPM`: `1 - 0.016 = 0.984` vs. Table 24 `0.965`).
5. **Table 8 (`tab:rho_corr_mle_ts_temporal`) `ρ_all` Unreproducible from Table 15:**
   - `ρ_SD` and `ρ_long` in Table 8 match Spearman correlations of Table 15 (`SD`, `LG`) against Table 16 (`MLE-TS`) and Table 17 (`MLE-Temporal`) exactly across all 4 datasets, but `ρ_all` matches neither the 4-temporal-dimension mean nor the 5-dimension mean (e.g., Fannie Mae `MLE-TS`: reported `0.107` vs. computed `-0.321`; Fannie Mae `MLE-Temporal`: reported `-0.214` vs. computed `-0.571`).
6. **Taxonomy vs. Execution Contradictions:**
   - **Table 9** lists `RegularityConsistency` as Periodicity `Both` (contradicting Appendix A.2 *"regular series only"* and Table 22 where irregular datasets are `--`).
   - **Table 9** footnotes all 7 `CS` metrics as *"For multi-table data only"*, yet single-table **Citi Bike** is evaluated on `CS` in Tables 13, 15, and 23.
   - **Home Credit** is classified `Regular` in Table 2, yet Table 22 populates **all 7** `TS` columns (including irregular-only `TimeIntervalDistributionSimilarity`); **Google Cluster** is classified `Both`, yet Table 22 populates only irregular `TimeIntervalDistributionSimilarity`.
   - **Table 9** allows `TT-Wasserstein` for all `Regular` series, yet Tables 20 and 24 only run it on 3 of 7 regular datasets (Rossmann, Walmart, PTB-XL).
   - **Model count mismatch:** Main text repeatedly claims "eight generators", while Appendix F evaluates **10** models (`+ CPAR, TabARGN` on single-table datasets); `SDV` is silently `--` on Home Credit.
   - **Minor formatting/editorial errors:** Figure 5 skips $\rho_4$ (`ρ_1, –, ρ_3, ρ_5, ρ_6`); Figure 9 alt-text says right-hand boundary while plot/text show left-hand boundary (`out-left=1`); Table 16 omits bold on tied `1.000` (`RGCLD` on Airbnb); Table 18 underlines one model among six tied `1.000` entries on Fannie Mae; zero Stage-1–5 intervention ratios $\rho_s$ are reported despite Appendix D.2 mandating them; zero seeds/SDs are reported.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Licensing & Structural Scope
- **Official Repository URL:** `https://github.com/KiwanKwon/Seq2Synth` (linked from paper project page `https://seq2synth.github.io/`)
- **Branch:** `main`
- **Commit SHA (`git rev-parse HEAD`):** `8346a95d6d84876a9ddf9196eb2758082619bd9` (commit message: `"Update figures and online appendix"`)
- **Code License:** **NONE.** There is **no root `LICENSE` file** anywhere in the repository (standard all-rights-reserved copyright by default). The only license file in the tree is `data/real/ptbxl/LICENSE.txt` (`CC BY 4.0`, covering the upstream PhysioNet PTB-XL dataset only).
- **Companion PDF (`Online_Appendix.pdf`):** 14 pages, `7,549,071` bytes, rasterized/non-text-extractable anonymized CIKM '26 appendix (`Anon.`, Appendices B–E, Figures 5–10, Tables 10–24). Visual inspection confirms identical content and identical table anomalies to arXiv v3 Appendices B–F (table numbers shifted by $-1$ because arXiv v3 prepends an additional table and Appendix A).
- **Repository Scope (34 `.py` files — Evaluation-Only):**
  - Root scripts: `main.py` (516 lines), `configs.py` (223 lines), `paths.py` (17 lines), `aggregate_benchmark_results.py` (477 lines).
  - Package `seq2synth/`:
    - `processing/`: `preprocess.py` (80 lines), `process_google_cluster.py` (219 lines), `process_ptbxl.py` (91 lines), `temporal_postprocessing.py` (1,055 lines).
    - `sdmetric/`: `sdmetric.py` (921 lines).
    - `metrics/timestamp/`: `timestamp_metrics.py` (825 lines), `run_timestamp_fidelity.py` (620 lines).
    - `metrics/cross_sectional/`: `run_cross_sectional.py` (1,008 lines).
    - `metrics/longitudinal/`: `longitudinal_metrics.py` (1,476 lines), `run_longitudinal.py` (627 lines).
    - `metrics/structural/`: `base.py` (37 lines), `sequence_length_similarity.py` (174 lines), `temporal_cardinality_shape_sim.py` (299 lines), `dynamic_khop_correlation_sim.py` (369 lines), `run_structural.py` (642 lines).
    - `metrics/privacy/`: `privacy_metrics.py` (1,275 lines), `run_privacy.py` (192 lines), `spectral_embedding.py` (629 lines — **dead/unimported code**).
    - `utility/`: `mld_ts.py` (190 lines), `mle_ts.py` (636 lines), `utils.py` (954 lines), plus `config/{mld_ts,mle_ts,tt_wasserstein_post}.json`.
  - **Zero generator training or sampling code exists** for any of the 8–10 baselines (`ClavaDDPM, RCTGAN, RDBDiff, RTF, RGCLD, RelDiff, SDV, TabDiT, CPAR, TabARGN`).
  - **Zero `MLE-Temporal` or `LD-SR` implementation exists** anywhere in the repository.
  - **Accidental scratch artifact committed:** `data/synthetic/walmart/CLAVADDPM/efa_check.ipynb` (a debugging notebook inspecting `features_postprocessed_interp_fill.csv['IsHoliday'].nunique() == 7`).

---

### 2.2 Data Acquisition, Shipped Files & Loaders (`data/`, `paths.py`, `configs.py`)
- **Only 2 of 13 datasets (`ptbxl`, `walmart`) are shipped** in `data/real/` and `data/synthetic/` (each with 7 model folders: `CLAVADDPM, RCTGAN, RDBDIFF, REALTABFORMER, RGCLD, RelDiff, SDV`).
- **11 of 13 datasets are completely absent** (`airbnb_tabdit, berka_tabdit, rossmann_tabdit, citi_bike, cmapss, coupon, fanniemae, freddiemac, google_cluster, hnm, home_credit`): only orphaned taxonomy JSON files exist under `data/configs/*.json` — zero real CSVs, zero synthetic CSVs, and zero download scripts.
- **Only 2 raw data preparation scripts exist**, and one does not match shipped data:
  1. `seq2synth/processing/process_google_cluster.py:1-219`: Uses `seed=42`, first 5 shards, 500 machine IDs (`jobs`, `job_events`, `task_constraints`, `task_events`, `task_usage`). Raw GCS/Kaggle shards are not bundled or auto-downloaded.
  2. `seq2synth/processing/process_ptbxl.py:1-91`: Requires `wfdb` (missing from `requirements.txt`/`environment.yml`), reads the **entire** 100 Hz PTB-XL corpus (`21,799` records × `1,000` timesteps = `~21.8M` rows, `step=0..999`), performs **neither** the 1,000-entity subsampling **nor** the 10× temporal downsampling to 100 steps claimed in Paper Appendix E.5, and does **not** create the `diagnostic_superclass` column present in `data/real/ptbxl/records.csv`.
  3. Zero preprocessing/splitting scripts exist for the remaining 11 datasets (`Rossmann, Airbnb, Berka, Walmart, CMAPSS, Citi Bike, Fannie Mae, Freddie Mac, Home Credit, Coupon, H&M`).
- **Forensic Audit of Shipped Real Data (`data/real/`):**
  - **`data/real/ptbxl/`:**
    - `ptbxl_database.csv`: `1,000` rows × `18` cols (`ecg_id, age, sex, height, weight, nurse, site, device, recording_date, report, scp_codes, heart_axis, infarction_stadium1, validated_by, second_opinion, initial_autogenerated_report, validated_by_human, strat_fold`). Missing values are stored as literal `'?'` strings (`nurse: 76`, `site: 1`, `heart_axis: 377`, `infarction_stadium1: 743`, `validated_by: 415`), not `NaN`.
    - `records.csv`: `100,000` rows × `15` cols (`ecg_id, lead_0..lead_11, diagnostic_superclass, step`), exact `100` rows per `ecg_id`, `step` strictly monotonic `0..99` across all 1,000 entities, zero NaNs.
    - `metadata.json`: Marks `step` as `"sdtype": "numerical"` (not `"datetime"`) and defines **no** `"timestamp_fidelity"` section.
  - **`data/real/walmart/`:**
    - `stores.csv`: `45` rows × `3` cols (`Store, Type, Size`), zero NaNs.
    - `features.csv`: **`225` rows** × `12` cols (`Store, Date, Temperature, Fuel_Price, MarkDown1..5, CPI, Unemployment, IsHoliday`) — `45` stores × **only 5 weekly dates (`2011-12-02` to `2011-12-30`)**, zero NaNs. The paper never discloses that Walmart was truncated to a single 5-week December 2011 slice!
    - `depts.csv`: **`15,047` rows** × `5` cols (`Store, Dept, Date, Weekly_Sales, IsHoliday`), `45` stores, `81` unique `Dept`s, same 5 weekly dates (`2011-12-02` to `2011-12-30`). Sorted by `(Store, Dept, Date)` — **NOT** sorted by `(Store, Date)`.
    - `metadata.json`: Declares `"timestamp_fidelity"` **only** for table `"features"` (`225` rows), silently omitting `"depts"` (`15,047` rows).
- **Forensic Audit of Shipped Synthetic Data (`data/synthetic/`):**
  - **Real Parent Table Copied Verbatim by REaLTabFormer on PTB-XL:** `data/synthetic/ptbxl/REALTABFORMER/ptbxl_database.csv` (`233,968` bytes, SHA-256 prefix `14175bf82aad030e`) is **byte-for-byte identical** (`df.equals == True`) to `data/real/ptbxl/ptbxl_database.csv`. All other 6 models on `ptbxl` and all 7 models on `walmart` have distinct parent CSVs.
  - **Undocumented Post-Processed Variants & `IsHoliday` Corruption:** Every shipped model directory contains 16+ files, including both `*_postprocessed*.csv` and an undocumented `*_cat_postprocessed*.csv` (`"imputation_scope": "categorical_only"`, e.g. `data/synthetic/ptbxl/CLAVADDPM/records_cat_postprocessed_metrics.json:14`) that `temporal_postprocessing.py` cannot produce. In `data/synthetic/walmart/CLAVADDPM/features_postprocessed_interp_fill.csv`, binary `IsHoliday` was corrupted by linear interpolation into **7 floating-point values** (`{0.0: 232, 1.0: 42, 0.5: 6, 0.3333: 2, 0.6667: 2, 0.25: 1, 0.75: 1}`), while `features_cat_postprocessed_interp_fill.csv` restores binary `{0.0, 1.0}` by leaving `61` `NaN`s in every numeric column. Furthermore, `features_postprocessed.csv` inflates raw `225`-row synthetic tables to `280–308` rows across models (`CLAVADDPM: 286`, `RCTGAN: 300`, `RDBDIFF: 285`, `RGCLD: 280`, `RelDiff: 308`, `SDV: 287`).

---

### 2.3 Preprocessing, Post-Processing, Scaling & Split Construction
- **Global Mean-Imputation Leakage (`seq2synth/processing/preprocess.py:60-66`):** `preprocess.py` fills missing numeric values using full-table `df[col].mean()` (rounded for integer columns) and fills missing categoricals with `'?'` over the **entire dataset prior to any split**.
- **Broken `configs.py` & Orphaned `data/configs/*.json` (`configs.py:63-183`):**
  - `load_dataset_config()` (`configs.py:92-183`) reads **only** `data/real/<dataset>/metadata.json` and **never reads `data/configs/<dataset>.json`** (a grep across all 34 `.py` files confirms zero code references to `data/configs/` — only docstrings in `timestamp_metrics.py:145,185`).
  - Consequently, `DatasetConfig` (`configs.py:63-88`) defines `timestamp_repr=None` and `timestamp_periodicity=None` (`lines 76-77`), and **completely lacks** the attributes `supports_cross_sectional`, `table_time_cols`, `data_structure`, `time_representation`, and `periodicity` accessed by `main.py` and all five metric runners.
- **Temporal Post-Processing (`seq2synth/processing/temporal_postprocessing.py:1-1055`):**
  - Implements **4 stages** (`stage1_sort`, `stage2_time_handling`, `stage3_dedup`, `stage4_grid_imputation` at `lines 925-928`) after `filter_invalid_synth_dates` (`line 923`), rather than the 5-stage pipeline described in Paper Appendix D.
  - **`prev_fill` omits backward fill (`line 591`):** Executes `.ffill()` only (no `.bfill()` for leading gaps, contradicting Paper Appendix D.1).
  - **Real per-entity endpoint leakage in `make_grid` (`lines 550-573`):** Looks up each synthetic entity `key` inside `real_per_key` (built from `real_df`) and imputes grid timestamps up to the matching real entity's `end` timestamp, leaking real per-entity lengths/endpoints into synthetic grid construction.
  - **Per-dataset deduplication overrides:** `citi_bike` sets `dedup="none"` (`line 184`); `cmapss` sets `dedup="full_row"` (`line 190`).
  - **No stage-wise intervention ratios $\rho_s$:** `compute_metrics` (`lines 931-941`) outputs only total `rows_removed`, `imputed_rows`, and `imputation_ratio`, not the per-stage $\rho_1, \dots, \rho_5$ mandated by Paper Appendix D.2.
- **Split Construction, Feature Extraction & Pre-Split Leakage in `seq2synth/utility/`:**
  - **Feature extractor (`utils.py:37-39, 408-411, 611-623, 916-953`):** Uses **`tsfresh` `MinimalFCParameters()`** on continuous channels + one-hot sequence encoding (`"onehot_sequence_plus_other"`) on categoricals. The paper never mentions `tsfresh` or `MinimalFCParameters`.
  - **`MLD-TS` split (`mld_ts.py:51-109, 137`):** Uses **5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` across 3 seeds (`1, 2, 3`)** — contradicting Paper Appendix E.6's claim of a single 8:2 split.
  - **`MLE-TS` split & synthetic-data discard (`mle_ts.py:392-513, 555`):** Runs **3 seeds (`1, 2, 3`)**, applies stratified 80/20 split to real data (`splitRealTrainTest`), AND calls `split_synthetic_train_only` (`lines 406-411`), which **discards 20% of the synthetic training entities** as well. Hyperparameters are selected deterministically via `selectSeededParams` (`(seed * 2654435761) & 0xFFFFFFFF % 32` indexing the 32-combo grid, `n_estimators=50`, `tree_method="hist"`, `tune_hyperparameters=False`).
  - **Pre-split label & vocabulary leakage:**
    - `CMAPSS` computes the median `s_11` threshold across **all** real units before splitting (`mle_ts.py:161-166`, `utils.py:842`).
    - `Walmart` computes the median `Size` threshold across all 45 real stores (`utils.py:813-815`).
    - Categorical reference vocabularies are fit on full `real_flow` before train/test splitting (`utils.py:327-330, 916-919`; `mle_ts.py:87-107`).
  - **Broken paths & schema mismatches:** Both `mld_ts.py` and `mle_ts.py` expect an unreleased directory tree `--data-root ./datas_revised` with `original/<dataset>/` and `synthetic/<dataset>/<method>/1/sample1/*.csv` (`utils.py:333-339`, `mle_ts.py:53, 192-193, 240-244`) and `_subsampled` names (`rossmann_subsampled, walmart_subsampled, ptbxl_subsampled, hnm_subsampled, fanniemae_subsampled`). `mle_ts.py:242` expects column `"timestamp"` on `ptbxl_subsampled` (shipped `records.csv` uses `"step"`), and `mle_ts.py:314` hardcodes `year=2014` on Rossmann.

---

### 2.4 Model Training & Sampling Code
- **Completely absent.** There are **zero** scripts, configs, wrappers, or instructions to train or sample `ClavaDDPM, RCTGAN, RDBDiff, REaLTabFormer, RGCLD, RelDiff, SDV, TabDiT, CPAR`, or `TabularARGN`. The repository provides no CLI commands, model hyperparameters, seed definitions, or hardware scripts for generator execution.

---

### 2.5 Evaluation & Aggregation Code Forensic Audit
1. **Static Distribution (`seq2synth/sdmetric/sdmetric.py:1-921`):**
   - `StatisticSimilarity` (`lines 81-95`) computes **mean ONLY** (`1 - |real_mean - synth_mean| / (max(|real_mean|, |synth_mean|) + 1e-6)`), not SDMetrics mean/median/std.
   - Evaluates on flattened child+parent tables including `datetime_numeric` columns (`lines 516-603`), capping contingency pairs at `max_card_product=500` (`lines 201, 693`).
   - `aggregate_benchmark_results.py:381` reads `sd` from `DEFAULT_VARIANT` (**`_postprocessed`**), contradicting Paper Section 4.1's claim that `SD` is evaluated on raw outputs.
2. **Timestamp Fidelity (`seq2synth/metrics/timestamp/{run_timestamp_fidelity,timestamp_metrics}.py`):**
   - `run_timestamp_fidelity.py:93,110` accesses `dataset_cfg.time_representation` and `dataset_cfg.periodicity` -> **`AttributeError` crash** on module startup for any dataset without `"timestamp_fidelity"` in `metadata.json` (including shipped `ptbxl`).
   - `run_timestamp_fidelity.py:312` explicitly hardcodes `if cfg.name != "home_credit"`, omitting Home Credit despite Paper Table 22 reporting Home Credit TS scores.
3. **Cross-Sectional Fidelity (`seq2synth/metrics/cross_sectional/run_cross_sectional.py:1-1008`):**
   - Crashes immediately at `line 883` (`AttributeError: 'DatasetConfig' object has no attribute 'supports_cross_sectional'`), mirrored in `main.py:217`.
   - **Empty synthetic slices are silently skipped** (`lines 496, 586, 618, 736`) in `KS`, `Range`, `TV`, and `Contingency` (only `CatCov` scores missing slices as `0.0`).
   - Merges sibling tables by summing numeric columns on `id_only` (`_merge_sibling_aggregates`, `lines 386-431`).
   - Strips the **year** from Rossmann `Date` to `MM-DD` (`lines 283-287`).
4. **Longitudinal Fidelity & `TT-Wasserstein` (`seq2synth/metrics/longitudinal/{run_longitudinal,longitudinal_metrics}.py`):**
   - `run_longitudinal.py:95,389-392` checks `getattr(cfg, "table_time_cols", None)` -> always `None` -> silently skips ALL datasets (`[WARN] No config time_col tables found`) with exit code `0` and zero output files.
   - **Static-field distortion (`run_longitudinal.py:270-279` + `longitudinal_metrics.py:124-126`):** `flatten_table` merges all static parent attributes onto every child row and scores `FirstDifferenceKSComplement`, `TransitionMatrixTVDComplement`, `AutoCorrelationSimilarity`, and `TT-Wasserstein` over them. Every static numeric parent column has $\Delta x \equiv 0$, triggering `std == 0` -> exact **`1.0`** (`longitudinal_metrics.py:124-126`) — directly causing the inflated `1.000` `FirstDiff` scores across all 7 Airbnb models in Paper Table 24.
   - **`AutoCorrelation` lag & mode mismatch (`run_longitudinal.py:295-301, 377, 527`):** Sets `max_lag = median_length // 8` (no cap at `50`, contradicting Paper App A.4 `min(L/4, 50)`) and hardcodes `flow_independence="dependent"` globally for all datasets.
   - **`TT-Wasserstein` mathematical & scope discrepancies (`longitudinal_metrics.py:30-31, 428-536, 964-995, 1073-1084, 1248`):**
     - Computes **1-Wasserstein** (`cost_metric="euclidean"`, `np.sum(gamma * cost_matrix)`, no squaring and no square root), contradicting Paper Eq. 12's 2-Wasserstein $(\min \sum \Gamma_{ij} \|\phi_i - \phi_j\|^2)^{1/2}$.
     - Ignores `n_fft_components` (`F`): retains **all** `rfft` bins and applies **per-trajectory L1 normalization** (`l1_normalize_rows`, `lines 428, 485`).
     - Deterministically subsamples up to `max_flows=2000` trajectories (`seed=20240506` / `20240507`).
     - Writes **raw `TTWassersteinDistance`** (`↓`, `line 1248`) into `summary`.
     - `seq2synth/utility/config/tt_wasserstein_post.json` reveals Paper Table 20 (`tab:tt_wasserstein`) came from an **unreleased standalone script** restricted to `rossmann_tabdit` (`Customers, Sales`), `walmart_subsampled` (`features.csv` only — 9 numeric cols, excluding `depts.csv`), and `ptbxl_subsampled` (`lead_0..11`), whereas `run_longitudinal.py` runs on flattened parent+child tables — explaining the Stage 1 three-way contradiction (`Table 20` vs. `Figure 7` vs. `Table 24`).
5. **Structural Fidelity (`seq2synth/metrics/structural/`):**
   - `run_structural.py:527` crashes with `AttributeError: 'DatasetConfig' object has no attribute 'data_structure'` immediately after computing `sequence_length_similarity` and before saving JSON.
   - **Deleted 4th metric (`MultiParentConditionalSimilarity`):** `aggregate_benchmark_results.py:34, 86, 325, 341` averages `MultiParentConditionalSimilarity` into `ST`, but its implementation file was deleted from `seq2synth/metrics/structural/`. This directly explains why **Coupon** (`M-C&P`) in Table 15 (`ST`) was the sole dataset (`6/87` pairs) failing the 3-metric unweighted-mean check against Table 25 in Stage 1.
6. **Privacy (`seq2synth/metrics/privacy/`):**
   - `privacy_metrics.py:239,263` accesses `dataset_cfg.table_time_cols` -> **`AttributeError` crash** on every dataset except the 3 hardcoded `DATASET_CONFIGS` (`airbnb_tabdit, berka_tabdit, rossmann_tabdit`), skipping both shipped datasets (`ptbxl`, `walmart`).
   - `spectral_embedding.py` (629 lines, implementing exact Paper Eq. 12 `F=8` DFT magnitudes via `np.fft.fft`) is **completely unused dead code** — imported nowhere in the repository.
   - Outputs `mean_over_T` for `CS-DCR`/`CS-NNDR` (`run_privacy.py:62-66`, `privacy_metrics.py:568, 649, 1185-1187`), contradicting Paper App A.5 `Median_t`.
   - Outputs **raw `ngram_exposure`** (`privacy_metrics.py:856-888`, 10 equi-width bins fit on filtered real rows, skipping numeric cols with `nunique <= 10`, hashing trajectories of length $< n$ as a single tuple), not `NGP(n) = 1 - NgramExposure(n)`.
   - Output directory mismatch: `run_privacy.py:152` writes `results/{dataset}/{model}/privacy/{variant}.json`, while `aggregate_benchmark_results.py:370` reads `results/{dataset}/{model}/trajectory_privacy/{variant}.json`.
7. **Utility (`seq2synth/utility/{mld_ts,mle_ts,utils}.py`):**
   - Both `mld_ts.py:16` and `mle_ts.py:19` execute `from seq2syn.utils import ...` -> immediate **`ModuleNotFoundError: No module named 'seq2syn'`** (actual module is `seq2synth.utility.utils`). Additionally, `__init__.py`, `mld_ts.py`, and `mle_ts.py` start with a UTF-8 BOM (`U+FEFF`).
   - `mld_ts.py:29` loads `"mld_ts_v2.json"` -> **`FileNotFoundError`** (only `config/mld_ts.json` exists).
   - `config/mld_ts.json` covers only **4 of 13 datasets** (`cmapss_combined, freddiemac, rossmann_subsampled, walmart_subsampled`); `config/mle_ts.json` covers **10 of 13**, omitting `coupon`, `google_cluster`, and `home_credit`.
8. **Aggregator Bugs (`aggregate_benchmark_results.py:1-477`):**
   - **Raw distance averaged with `[0,1]` complements (`lines 91-99, 409-415`):** `LONGITUDINAL_KEYS` directly averages **raw `TTWassersteinDistance` (`↓`)** with `FirstDifferenceKSComplement`, `TransitionMatrixTVDComplement`, and `AutoCorrelationSimilarity` (`↑`) **without `1 - TTW`**.
   - **Unbounded distances averaged with `[0,1]` ratios (`lines 101-115, 449`):** `tprivacy_avg` averages unbounded raw Euclidean `dcr` and `cs_dcr` together with `[0,1]` `nndr`, `cs_nndr`, and raw `ngram_n1`/`ngram_n3`.

---

### 2.6 Dependencies, Build Risk & Read-Only Empirical Smoke Checks
- **`environment.yml` (70 lines):** Pins Linux-64 system packages (`python=3.10.18`, `ld_impl_linux-64=2.44`, `libgcc=15.2.0`, `xorg-libx11`) -> **`conda env create` fails on macOS**.
- **`requirements.txt` (32 lines):** Uses unpinned `>=` lower bounds (`numpy>=1.24`, `pandas>=2.0`, `scipy>=1.10`, `scikit-learn>=1.3`, `POT>=0.9`, `sdmetrics>=0.13`, `statsmodels>=0.14`, `tqdm>=4.66`). No C++/CUDA compiler extensions are needed on macOS/Linux.
- **3 Undocumented Missing Dependencies:** `xgboost`, `tsfresh` (imported in `seq2synth/utility/utils.py:13, 37-39`), and `wfdb` (`seq2synth/processing/process_ptbxl.py:3`) are omitted from both `requirements.txt` and `environment.yml`.
- **Empirical Read-Only Smoke Tests Executed on Commit `8346a95d` (macOS, `python3 -B`):**
  1. `python3 -B main.py --metrics all --dry-run` -> `rc=1`: `AttributeError: 'DatasetConfig' object has no attribute 'supports_cross_sectional'` (`main.py:217`).
  2. `python3 -B seq2synth/metrics/cross_sectional/run_cross_sectional.py --datasets ptbxl --dry_run` -> `rc=1`: `AttributeError: 'DatasetConfig' object has no attribute 'supports_cross_sectional'` (`run_cross_sectional.py:883`).
  3. `python3 -B seq2synth/metrics/longitudinal/run_longitudinal.py --datasets ptbxl walmart --dry_run` -> `rc=0`: `[WARN] No config time_col tables found for ptbxl` / `walmart` (silent skip, 0 jobs built).
  4. `python3 -B seq2synth/metrics/timestamp/run_timestamp_fidelity.py --datasets ptbxl walmart --dry_run` -> `rc=1`: `AttributeError: 'DatasetConfig' object has no attribute 'time_representation'` (`run_timestamp_fidelity.py:93`).
  5. `python3 -B seq2synth/metrics/structural/run_structural.py --dataset ptbxl --model SDV --out_root /tmp/seq2synth_smoke_ignore` -> `rc=1`: prints `sequence_length_similarity__records = 1.0000`, then crashes with `AttributeError: 'DatasetConfig' object has no attribute 'data_structure'` (`run_structural.py:527`).
  6. `python3 -B seq2synth/metrics/privacy/run_privacy.py --dataset ptbxl --model SDV --results_base /tmp/seq2synth_smoke_ignore` -> `rc=0`: `SKIP [ptbxl]: 'DatasetConfig' object has no attribute 'table_time_cols'` (`privacy_metrics.py:239,263`).
  7. `python3 -B seq2synth/utility/mld_ts.py --help` & `mle_ts.py --help` -> `rc=1`: `ModuleNotFoundError: No module named 'seq2syn'` (`mld_ts.py:16`, `mle_ts.py:19`).
  8. `ast.parse` on all 34 `.py` files under Python 3.9 and Python 3.14 -> 31 clean; 3 files (`seq2synth/utility/{__init__,mld_ts,mle_ts}.py`) contain leading UTF-8 BOM (`U+FEFF`).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Category | Stage 1 (Paper Claim) | Stage 2 (Repo Reality — Exact `file:line`) | Impact / Root Cause |
| :--- | :--- | :--- | :--- |
| **Generator Training & Sampling Code** | Benchmarks 8–10 generative models (`ClavaDDPM, RCTGAN, RDBDiff, RTF, RGCLD, RelDiff, SDV, TabDiT, CPAR, TabARGN`) with default hyperparams on RTX 6000 Ada (App E.1). | **0 lines of generator training/sampling code** anywhere in repo (`8346a95d`). Evaluation scripts only. | Cannot reproduce any baseline model from the Seq2Synth repo alone. |
| **Repository License** | Paper carries `CC BY 4.0`; implies open benchmark release via `seq2synth.github.io`. | **No root `LICENSE` file**; only `data/real/ptbxl/LICENSE.txt` (`CC BY 4.0` for PTB-XL data). | Legal ambiguity for direct code reuse without upstream clarification. |
| **Dataset Availability** | 13 public sequential tabular datasets evaluated across all tables (Table 2, App E.4–E.5). | Only **2/13 datasets (`ptbxl`, `walmart`)** shipped in `data/real` & `data/synthetic`; 11/13 have only orphaned `data/configs/*.json` and 0 download scripts. | 11/13 benchmark datasets cannot be run out of the box. |
| **PTB-XL Prep & Parent Copy** | App E.5: 100 Hz ECGs downsampled 10× to 100 steps, 1,000 random `ecg_id`s; `REaLTabFormer` generates synthetic data. | `seq2synth/processing/process_ptbxl.py:1-91` outputs all 21,799 × 1,000 steps without `diagnostic_superclass`. Shipped `data/synthetic/ptbxl/REALTABFORMER/ptbxl_database.csv` is **SHA-256 identical (`14175bf82aad030e`)** to real `ptbxl_database.csv`! | Shipped PTB-XL cohort is unreproducible from `process_ptbxl.py`; RTF leaks exact real parent table (explaining its outlier `0.672` `MLE-TS` score on `sex` in Table 16). |
| **Walmart Truncation, Ordering & Metadata** | Table 2 / App E.5: SyntheRela subsampled Walmart (`15.3k` rows, regular weekly). | Shipped `data/real/walmart/{features,depts}.csv` contains **only 5 weekly dates (`2011-12-02` to `2011-12-30`)**; `depts.csv` (`15,047` rows) is sorted `(Store, Dept, Date)` not `(Store, Date)`; `metadata.json` applies `timestamp_fidelity` only to 225-row `features`. | Undisclosed 1-month slice; `depts` omitted from `TS` and `TT-Wasserstein`; non-chronological default sort in `depts.csv`. |
| **Config Wiring (`data/configs/*.json`)** | Unified taxonomy-aware benchmark runner across 13 datasets (`README.md`). | `configs.py:63-183` never reads `data/configs/*.json`. `main.py:217`, `run_cross_sectional.py:883`, `run_timestamp_fidelity.py:93`, `run_structural.py:527`, `privacy_metrics.py:239`, `run_longitudinal.py:95` all crash (`AttributeError`) or silently skip. | **Every single metric CLI in `seq2synth/metrics/` fails out-of-the-box** on commit `8346a95d`. |
| **Missing-Value Imputation Scope** | App E.1: numerical mean-imputation & `'?'` categorical fill before training. | `seq2synth/processing/preprocess.py:60-66` computes global `df[col].mean()` across the entire real dataset before any split. | Pre-split statistical leakage whenever a downstream train/test split follows. |
| **Temporal Post-Processing** | App D: 5 deterministic stages; `prev_fill` = forward+backward fill; stage-wise $\rho_s$ always reported; `sparse` default. | `temporal_postprocessing.py:550-591, 923-941`: 4 stages after invalid-date filter; `prev_fill` does `.ffill()` only (`line 591`); `make_grid` leaks real entity endpoints via `real_per_key` (`lines 550-573`); `citi_bike` `dedup="none"` (`line 184`); 0 per-stage $\rho_s$. Shipped `walmart/CLAVADDPM/features_postprocessed_interp_fill.csv` interpolates binary `IsHoliday` into 7 floats (`efa_check.ipynb`); undocumented `*_cat_postprocessed*.csv` shipped. | Leaks real entity endpoints; corrupts boolean columns under `interp_fill`; shipped post-processed files cannot be recreated by `temporal_postprocessing.py`. |
| **`SD` Metric & Variant** | Sec 4.1 & App A.1: `SD` computed on **raw** outputs; `StatisticSimilarity` uses SDMetrics (mean/median/std). | `aggregate_benchmark_results.py:381` reads `sd` from **`_postprocessed`**; `sdmetric.py:81-95` computes **mean only**; evaluates flattened child+parent incl. `datetime_numeric` (`lines 516-603`) with `max_card_product=500` (`line 201`). | `SD` aggregates reflect post-processed, not raw, data and under-test higher moments. |
| **`CS` Metric Execution** | App A.3: uniform slice average $\frac{1}{B}\sum_{l=1}^B \mu(T|_l, \hat{T}|_l)$. | `run_cross_sectional.py:496, 586, 618, 736` **skips empty synthetic slices** in `KS/Range/TV/Contingency`; sums sibling numeric cols on `id_only` (`lines 386-431`); drops Rossmann **year** (`MM-DD`, `lines 283-287`). | Models with poor temporal coverage are artificially unpenalized on 4 of 7 `CS` metrics. |
| **`LG` Static-Field Distortion & `AutoCorr`** | App A.4: longitudinal dynamics on temporal features; `AutoCorr` $H = \min(L/4, 50)$ with taxonomy-dependent `independent`/`dependent` mode. | `run_longitudinal.py:270-279` merges static parent columns onto every child row and scores `LG` metrics over them (`longitudinal_metrics.py:124-126` gives `1.0` when `std==0`); `AutoCorr` uses `median_length // 8` (no cap at 50) and hardcodes `flow_independence="dependent"` (`lines 295-301, 377, 527`). | Static parent columns inflate `FirstDiff` (explaining Airbnb `1.000` across all 7 models in Table 24); `independent` trajectory mode is never exercised. |
| **`TT-Wasserstein` Math, Scope & Raw Aggregation** | App A.4 Eq. 12: 2-Wasserstein on truncated DFT magnitudes `1:F`; enters `LG` as `1 - TT-W` (Table 24); raw `TT-W` in Table 20. | `longitudinal_metrics.py:428-536, 964-995, 1248`: **1-Wasserstein** (`cost_metric="euclidean"`, no square/sqrt), ALL `rfft` bins + **L1-normalization**, `max_flows=2000` subsample (`seed=20240506/7`), outputs **raw `TTWassersteinDistance` (`↓`)**. `aggregate_benchmark_results.py:97, 409-415` averages raw `TTW` directly with `[0,1]` complements **without `1 - TTW`**! `utility/config/tt_wasserstein_post.json` reveals Table 20 used a separate unreleased script on subsets of columns (`features` only on Walmart, `Customers/Sales` on Rossmann). | **Direct root cause** of Stage 1's `LG` aggregation failure and the 3-way `Table 20` vs `Figure 7` vs `Table 24` contradiction. |
| **Structural Fidelity (`ST`) Missing 4th Metric** | Table 9 & Table 25: 3 structural metrics (`SeqLen`, `TempCard`, `DynKHop`). | `aggregate_benchmark_results.py:34, 86, 325, 341` averages a **4th metric `MultiParentConditionalSimilarity`** into `ST`, whose code file was deleted from `seq2synth/metrics/structural/`. | **Direct root cause** of Stage 1's Coupon `ST` mismatch (the only dataset failing Table 15 vs. Table 25 mean check). |
| **Privacy Metrics & Aggregation** | App A.5: `CS-DCR`/`CS-NNDR` use `Median_t`; `NGP(n) = 1 - NgramExposure(n)`; spectral embedding $\phi(X)$ for trajectory privacy. | `privacy_metrics.py:568, 649, 856-888` outputs **`mean_over_T`** and **raw `ngram_exposure`** (10 equi-width bins, skips `nunique <= 10`). `spectral_embedding.py` (629 lines) is **dead code**. `run_privacy.py:152` writes `privacy/`, while `aggregate_benchmark_results.py:370` reads `trajectory_privacy/` and averages unbounded `dcr`/`cs_dcr` with `[0,1]` ratios (`line 449`). | Privacy aggregator mixes incomparable scales and reads the wrong directory; `NGP` inversion happens outside the metric script. |
| **`MLD-TS` & `MLE-TS` Protocol, Bugs & Coverage** | App E.6: XGBoost (Table 12 grid), 8:2 split for both `MLD-TS` and `MLE-TS`, all 13 datasets; embedding $\psi$ "adopted from TabDiT" (never mentions `tsfresh`); no seeds/folds stated. | `mld_ts.py:16`, `mle_ts.py:19`: crash (`ModuleNotFoundError: seq2syn`); `mld_ts.py:29` loads nonexistent `mld_ts_v2.json`. Uses **`tsfresh MinimalFCParameters()`** (`utils.py:37-39`), **5-fold CV × 3 seeds (`1,2,3`)** for `MLD-TS` (`mld_ts.py:57,137`), 3 seeds + **discards 20% of synthetic data** in `MLE-TS` (`mle_ts.py:406-411`), leaks CMAPSS `s_11` median threshold & categorical vocab across full real data before split (`mle_ts.py:161-166`, `utils.py:327-330`). Expects unreleased `./datas_revised` tree; `mld_ts.json` covers only **4/13** datasets; `mle_ts.json` omits `coupon, google_cluster, home_credit`. | Scripts cannot execute without patching; split counts, synthetic sample sizes, and feature extractors diverge from paper text. |
| **`MLE-Temporal`** | Sec 4.3 & Table 17: Chronological TSTR (`R^2` on Rossmann/Walmart, `AUC` on Fannie Mae/Freddie Mac). | **0 lines of code anywhere in repository** (and target/cutoff/architecture omitted from paper). | Completely unreproducible black box. |
| **Dependencies** | Reproducible Python/conda env (`README.md`). | `environment.yml` pins Linux-64 binaries (broken on macOS); `xgboost`, `tsfresh`, and `wfdb` omitted from both `requirements.txt` and `environment.yml`. | Clean install from repo env files fails on macOS and fails to run `utility/` or `process_ptbxl.py`. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Group A — `P02` (`Rossmann`, `Airbnb`, `Berka`) — Entity-Level Mixed-Type Tables
1. **Does DISB need Seq2Synth's exact split for a fair head-to-head comparison?**
   - **No — we must NOT replicate Seq2Synth's test-split-only evaluation.** As documented in Stage 1 (Paper Appendix E.5), Seq2Synth did **not** perform an entity holdout on Rossmann, Airbnb, or Berka: because TabDiT inference code was unavailable, the authors treated TabDiT's **held-out test splits** (`223` Rossmann stores, `1,942` Airbnb users, `900` Berka accounts) as the *entire* training-and-evaluation population for all 7 other baselines (`NO_HOLDOUT_POPULATION` on test splits).
   - For a scientifically valid, leak-free head-to-head comparison across `TabDiT, TabularARGN, REaLTabFormer, ClavaDDPM, RDBDiff, RelDiff, SDV-PAR`, and **DISB**, `P02` must adopt TabDiT's true **`ENTITY_HOLDOUT`** split (`892/223` Rossmann, `8,000/2,000` Airbnb, `3,600/900` Berka via `protocol/prepare.py`): every model is trained strictly on the train entities and evaluated against the disjoint test entities to test generalization and prevent entity memorization.
2. **Methodological flaws mandating a clean canonical pipeline (`protocol/prepare.py` + `evaluate.py`):**
   - **Unreproducible published aggregates:** Seq2Synth Table 3/15 cannot be trusted or mixed with new runs due to raw `TT-W` averaging bugs (`aggregate_benchmark_results.py:97, 409-415`), corrupted Table 23 Rossmann/Fannie Mae CS cells, Table 3 Berka `ST` swap, and Figure 3 plotting Fannie Mae data under a Rossmann caption.
   - **Missing generator code & test-split training:** Seq2Synth ships zero baseline training scripts and evaluated non-TabDiT models on the test split itself.
   - **Evaluator artifacts:** Static parent columns inflate `FirstDifferenceKSComplement` (`Airbnb = 1.000` across all 7 models via `run_longitudinal.py:270-279`), `SD` aggregates read `_postprocessed` instead of raw (`aggregate_benchmark_results.py:381`), `CS` skips empty synthetic slices and strips Rossmann's year (`run_cross_sectional.py:283-287, 496`), `make_grid` leaks real entity endpoints (`temporal_postprocessing.py:550-573`), `preprocess.py:60-66` leaks global means, and `mle_ts.py:406-411` discards 20% of synthetic entities while fitting vocabularies pre-split.
   - **Decision:** Run all `P02` baselines from their verified upstream repos on shared `protocol/prepare.py` entity splits and score all physical banks with our canonical `evaluate.py` (`MLD-TS` CatBoost+tsfresh, `LD-SR` RF/LR, dynamic-only `F/T/A/1-D1`, daily `W1`, Sunday persistence, leak-free `MLE-TS`).
3. **Exact DISB WindowAxial Packing Contract (`P02`):**
   - **Rossmann (`892/223` stores):**
     - `W`: `61` daily steps (exact canonical horizon of the TabDiT/Seq2Synth 61-day window; fixed regular calendar).
     - `p / q`: `p = 9` static `store`-level attributes (`StoreType, Assortment, CompetitionDistance, CompetitionOpenSinceMonth/Year, Promo2, Promo2SinceWeek/Year, PromoInterval`) + `q = 6` dynamic daily `historical` channels (`Customers, Sales, Open, Promo, StateHoliday, SchoolHoliday`).
     - Active mask `m`: All-ones mask $m \in \{1\}^{61}$ (regular daily grid; closure days retained explicitly via `Open=0`).
     - Supplied design `D`: Deterministic calendar grid `Date` + `DayOfWeek` (`61` known calendar steps).
     - Encoder choice: Mixed-type DISB codec — Quantile/Box-Cox + standard scaling (fit strictly on `892` train stores) for continuous (`Sales, Customers, CompetitionDistance`), simplex/one-hot + dequantization or discrete bridge channel for categoricals (`StoreType, Assortment, StateHoliday, Open, Promo, SchoolHoliday`), with zero-clamping on `Open=0` days post-decode.
     - Blockwise recoupling grouping: Group 1 = static `store` block ($p$); Group 2 = daily demand/activity block (`Sales, Customers, Open`); Group 3 = promotional/calendar-coupled dynamic categoricals (`Promo, StateHoliday, SchoolHoliday`).
     - Conditioning / SMC: **Unconditional** joint generation of `(store, 61-day trajectory)` conditioned on supplied deterministic calendar design `D` (no frozen-network SMC needed for unconditional `P02`; conditional store-to-trajectory evaluation, if added, uses direct paired training on static `store` features).
   - **Airbnb (`8,000/2,000` users):**
     - `W`: Variable-length sessions padded to `W = 64` (covering 95%+ of session trajectories; mean `19.74` steps) with explicit per-step validity mask.
     - `p / q`: `p = 15` static `users` parent features (demographics, signup/affiliate/device metadata, `country_destination`) + `q = 5` dynamic `sessions` channels (`action, action_type, action_detail, device_type`, plus relative `secs_elapsed` / `log1p(secs_elapsed)`).
     - Active mask `m`: Binary trajectory-length mask $m_{1:W} \in \{0,1\}^W$ (generated jointly via sequence-length/stop-token channel or active-mask channel, masking inactive padded steps in loss and attention).
     - Supplied design `D`: Relative step index $t \in \{0, \dots, W-1\}$ (no shared global calendar).
     - Encoder choice: Mixed-type DISB codec with `log1p` + quantile transform on heavy-tailed `secs_elapsed` and high-cardinality categorical embedding/frequency-grouped vocabulary fit strictly on `8,000` train users.
     - Blockwise recoupling grouping: Group 1 = static user demographics/outcome block; Group 2 = dynamic action hierarchy (`action, action_type, action_detail`); Group 3 = device & inter-event duration (`device_type, secs_elapsed, active_mask`).
     - Conditioning / SMC: **Unconditional** joint parent+child trajectory synthesis (no SMC).
   - **Berka (`3,600/900` accounts):**
     - `W`: Variable-length transaction histories padded to `W = 128` (mean `49.74` steps) with explicit active mask `m`.
     - `p / q`: `p = 5` static `account`/district attributes (`district_id, frequency`, district demographics) + `q = 6` dynamic `trans` channels (`type, operation, amount, balance, k_symbol`, plus inter-transaction $\Delta t$ / calendar timestamp encoding).
     - Active mask `m`: Binary transaction validity mask $m_{1:W} \in \{0,1\}^W$.
     - Supplied design `D`: Optional calendar anchor / relative transaction order; absolute `Date` synthesized via start-date + nonnegative $\Delta t$ increments (strictly enforcing temporal monotonicity without post-hoc sorting).
     - Encoder choice: Mixed-type codec with signed-log / quantile scaling on `amount` and `balance` (fit strictly on `3,600` train accounts), explicit missing-state token for partial-NaN `k_symbol`.
     - Blockwise recoupling grouping: Group 1 = static account block; Group 2 = transaction timing (`start_date, Δt, active_mask`); Group 3 = financial flow (`type, operation, k_symbol, amount, balance`).
     - Conditioning / SMC: **Unconditional** joint synthesis (no SMC).

---

### 4.2 Group B — `P03` (`CMAPSS`, `PTB-XL`, `Citi Bike`, `Walmart`) — Fixed Reference Cohorts
1. **Does DISB need Seq2Synth's exact split for a fair head-to-head comparison?**
   - **Yes for the `NO_HOLDOUT_POPULATION` split topology** (every dataset is a fixed reference cohort testing in-population temporal and structural fidelity; train/test splits exist only inside post-hoc `MLD-TS` / `LD-SR` / `MLE-TS` evaluators).
   - **No for Seq2Synth's flawed file layouts and undocumented subsampling:** On `Citi Bike` and `Walmart`, we must enforce canonical `(entity, time)` sorting (`walmart/depts.csv` is shipped sorted by `(Store, Dept, Date)`). On `Walmart`, we must replace Seq2Synth's undisclosed 5-week Dec 2011 slice (with `features`-only `timestamp_fidelity` and `IsHoliday` interpolation corruption) with a clean, version-hashed canonical Walmart roster (`protocol/prepare.py`). On `PTB-XL`, because `process_ptbxl.py` does not reproduce `data/real/ptbxl/records.csv`, `protocol/prepare.py` must deterministically subsample & downsample directly from PhysioNet PTB-XL v1.0.3 (or pin exact SHA-256 of the fixed 1,000 × 100 cohort) and ensure **no** baseline copies the real parent table verbatim (fixing REaLTabFormer's `ptbxl_database.csv` leak).
2. **Methodological flaws mandating a clean canonical pipeline:**
   - `CMAPSS`: `mle_ts.py:161-166` leaks the `s_11` median label threshold across all real engines before train/test splitting; Paper Table 15 `LG` (`0.425–0.618`) is irreconcilable with Table 24 (`0.834–0.913`); `temporal_postprocessing.py:190` uses `dedup="full_row"` instead of `key_time`.
   - `PTB-XL`: `process_ptbxl.py` mismatches shipped `records.csv`; `mle_ts.py:242` expects `"timestamp"` instead of `"step"`; `REALTABFORMER/ptbxl_database.csv` is byte-identical to real data.
   - `Citi Bike`: `temporal_postprocessing.py:184` disables deduplication (`dedup="none"`); Seq2Synth Table 9 classifies single-table datasets as ineligible for `CS` yet scores `Citi Bike` on `CS`.
   - `Walmart`: Undisclosed 5-week Dec 2011 truncation (`features.csv` = 225 rows), non-chronological `depts.csv` sort, `IsHoliday` interpolated to 7 floats under `interp_fill`, and `depts` excluded from `timestamp_fidelity` and `tt_wasserstein_post.json`.
   - **Decision:** Run `TabularARGN, REaLTabFormer, ClavaDDPM, RDBDiff`, (`TimeBridge` on CMAPSS continuous-only), and **DISB** on shared `P03` `protocol/prepare.py` cohorts and score uniformly with canonical `evaluate.py` (dynamic-only `F/T/A/1-D1`, leak-free `MLD-TS`/`LD-SR`/`MLE-TS`, key-uniqueness & roster integrity).
3. **Exact DISB WindowAxial Packing Contract (`P03`):**
   - **CMAPSS (`FD001–FD004` combined, `709` engines):**
     - `W`: Variable engine lifetime padded to `W = 362` (or `max_L` of combined cohort; mean `226.18` cycles) with binary active mask `m`.
     - `p / q`: `p = 1` optional regime/subset indicator (or `p = 0` purely dynamic single-table) + `q = 24` dynamic channels (`3` operational settings + `21` sensor measurements, dropping strictly zero-variance sensors inside codec while preserving schema on decode).
     - Active mask `m`: Binary run-to-failure mask $m_{1:W} \in \{0,1\}^W$ (`1` for cycles `1..L_k`, `0` post-failure).
     - Supplied design `D`: Relative cycle index $t \in \{1, \dots, W\}$ (`time_cycles`).
     - Encoder choice: Continuous quantile/standard scaler (fit on cohort; zero-variance sensors mapped deterministically); regime-aware continuous bridge.
     - Blockwise recoupling grouping: Group 1 = operating settings (`setting_1..3`) + lifetime mask `m`; Group 2 = correlated degradation sensors (`s_1..s_21`, partitioned by physical subsystem / correlation cluster).
     - Conditioning / SMC: **Unconditional** full-trajectory generation (no SMC).
   - **PTB-XL (`1,000` ECGs × `100` steps):**
     - `W`: Fixed `W = 100` regular steps (`step = 0..99`).
     - `p / q`: `p = 17` static `ptbxl_database` attributes (`age, sex, height, weight, nurse, site, device, heart_axis, infarction_stadium1, validated_by, second_opinion, initial_autogenerated_report, validated_by_human, strat_fold`, excluding free-text `report`/`scp_codes` or encoding `diagnostic_superclass` cleanly as static label) + `q = 12` continuous ECG leads (`lead_0..lead_11`). *(Note: `diagnostic_superclass` is constant across `step=0..99` per `ecg_id`, so packing it in `p` rather than duplicating it across `q` avoids static-field longitudinal distortion!)*
     - Active mask `m`: All-ones mask $m \in \{1\}^{100}$.
     - Supplied design `D`: Relative step index $t \in \{0, \dots, 99\}$.
     - Encoder choice: Continuous z-score / robust scaling on 12 ECG leads; mixed-type tabular codec on `ptbxl_database` with explicit `'?'`/missing category token.
     - Blockwise recoupling grouping: Group 1 = static patient & diagnostic metadata (`ptbxl_database` + `diagnostic_superclass`); Group 2 = limb leads (`lead_0..5`); Group 3 = precordial leads (`lead_6..11`).
     - Conditioning / SMC: **Unconditional** joint `(metadata, 12-lead ECG)` synthesis (no SMC; optional class-conditional generation uses direct paired training on `diagnostic_superclass`).
   - **Citi Bike (`5,793` bikes, irregular event trips):**
     - `W`: Variable trip counts padded to `W = 192` (mean `96.61` trips) with active mask `m`.
     - `p / q`: `p = 0` (single-table `bikeid` trajectories) + `q = 13` dynamic trip channels (`tripduration`, `start_station_id`, `end_station_id`, lat/lon, `usertype`, `birth_year`, `gender`, plus monotone inter-trip $\Delta t$ / `starttime` encoding).
     - Active mask `m`: Binary trip-count mask $m_{1:W} \in \{0,1\}^W$.
     - Supplied design `D`: Relative trip order $j \in \{0, \dots, W-1\}$; canonical ascending `(bikeid, starttime)` enforced before encoding and preserved via nonnegative $\Delta t$ decoding.
     - Encoder choice: Mixed-type codec (`log1p` on `tripduration` & $\Delta t$, discrete/frequency-capped station IDs, categorical `usertype`/`gender`).
     - Blockwise recoupling grouping: Group 1 = trip timing (`start_time_0, Δt, tripduration, active_mask`); Group 2 = spatial origin/destination (`start/end station & coords`); Group 3 = rider attributes (`usertype, birth_year, gender`).
     - Conditioning / SMC: **Unconditional** trip-sequence synthesis (no SMC).
   - **Walmart (Revised Canonical Roster Design — `45` stores × weekly horizon):**
     - `W`: Canonical full or multi-month weekly grid `W` (e.g., `W = 52` or `143` weeks in revised roster; NOT Seq2Synth's 5-week Dec 2011 stub, though the same contract scales cleanly to `W = 5` if running a diagnostic check on the shipped slice).
     - `p / q`: `p = 2` static `stores` attributes (`Type, Size`) + `q = 10` store-level weekly `features` channels (`Temperature, Fuel_Price, MarkDown1..5, CPI, Unemployment, IsHoliday`) + canonical store-level department sales roster (`Weekly_Sales` pivoted across fixed department roster or aggregated/two-stage conditional `depts` child synthesis with explicit `Dept` presence mask).
     - Active mask `m`: All-ones store-week mask $m \in \{1\}^W$ for `features`; explicit `(Store, Dept, Date)` roster active mask $m_{\text{dept}} \in \{0,1\}^{N_{\text{dept}} \times W}$ for `depts` so department rosters are strictly preserved without duplicate keys.
     - Supplied design `D`: Deterministic weekly calendar `Date` + known `IsHoliday` calendar flags (preventing `interp_fill` boolean corruption!).
     - Encoder choice: Continuous quantile/robust scaling on `Size, Temperature, Fuel_Price, MarkDown1..5, CPI, Unemployment, Weekly_Sales`; discrete categorical codec on `Type` and `IsHoliday` (never linearly interpolated).
     - Blockwise recoupling grouping: Group 1 = static `stores` (`Type, Size`); Group 2 = weekly macro/promo `features`; Group 3 = weekly department `Weekly_Sales` & roster mask.
     - Conditioning / SMC: **Unconditional** joint store-week synthesis conditioned on deterministic weekly calendar `D`; if modeling `depts` in a second stage conditioned on generated `(stores, features)`, use **direct paired conditional training** (no SMC required).

---

### 4.3 Group C — Remaining 6 Seq2Synth Datasets (`Fannie Mae`, `Freddie Mac`, `Home Credit`, `Google Cluster`, `Coupon`, `H&M`)
- **Decision:** Exclude from Paper 4's primary shared pipelines. Five of six have **zero** data or preprocessing scripts in the repository (only `process_google_cluster.py` exists, without shards); `mld_ts.json` covers only `freddiemac` among them; `mle_ts.json` omits `coupon, google_cluster, home_credit`; `MultiParentConditionalSimilarity` (required for `Coupon`/`H&M`) is deleted from code; `run_timestamp_fidelity.py:312` explicitly drops `home_credit`; and published aggregates exhibit unresolved corruption (Coupon 3/4 denominator bug, Fannie Mae signed-zero CS, Home Credit missing SDV).

---

## Stage 5: Reproducibility Verdict (Per Experiment / Component)

| Component / Experiment (`Paper, Dataset, Task`) | Verdict | Strict Evidence & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **Seq2Synth Published Main Benchmark Aggregates (`Table 3`, `Tables 13–15` across all 13 datasets)** | **`BLACK_BOX_AVOID`** | Zero generator training/sampling code in repo (`8346a95d`); 11/13 datasets unshipped; unresolvable table contradictions caused by raw `TTW` averaged without `1 - TTW` (`aggregate_benchmark_results.py:97, 409-415`), deleted `MultiParentConditionalSimilarity` (`line 86`), corrupted `Table 23` CS cells, Coupon 3/4 `LG` denominator inconsistency, `Table 3` Berka `ST` swap, and `Fig 3` plotting Fannie Mae data as Rossmann. **Never copy or compare against Seq2Synth published Table 3/15 numbers.** |
| **End-to-End Baseline Training & Sampling from Seq2Synth Repo Alone (all 13 datasets × 8–10 baselines)** | **`BLACK_BOX_AVOID`** | Repository is evaluation-only — contains **0** training/sampling scripts, configs, or checkpoints for any generator. Baselines must be run from their own audited upstream repos under `P02` / `P03`. |
| **`MLE-Temporal` Chronological Forecasting (`Table 17` — Rossmann, Fannie Mae, Walmart, Freddie Mac)** | **`BLACK_BOX_AVOID`** | **0 lines of code** anywhere in repository; target variables, chronological cutoffs, history windows, and predictor architectures are also omitted from the paper text. |
| **Published `TT-Wasserstein` Table (`Table 20` — Rossmann, Walmart, PTB-XL)** | **`BLACK_BOX_AVOID`** | Standalone script corresponding to `utility/config/tt_wasserstein_post.json` is not released; 3-way numeric contradiction across `Table 20`, `Figure 7`, and `Table 24`; `longitudinal_metrics.py:428-536` computes 1-Wasserstein over L1-normalized full `rfft` bins instead of Paper Eq. 12's 2-Wasserstein over truncated `1:F` DFT. |
| **Published `MLD-TS` (`Table 18`) & `MLE-TS` (`Table 16`) Numbers Across All 13 Datasets** | **`BLACK_BOX_AVOID`** | `mld_ts.py:16` & `mle_ts.py:19` crash on import (`No module named 'seq2syn'`); `mld_ts.py:29` references missing `mld_ts_v2.json`; scripts require unreleased `./datas_revised` layout, omit 9/13 (`mld_ts.json`) and 3/13 (`mle_ts.json`) datasets, use 5-fold CV × 3 seeds (vs. claimed 8:2 split), discard 20% of synthetic data in `MLE-TS`, and omit `xgboost`/`tsfresh` from env files. |
| **Seq2Synth Metric Library (`seq2synth/metrics/*`, `sdmetric.py`) on Shipped `PTB-XL` & `Walmart` (`P03` Diagnostic Evaluation Only)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Real + 7-model synthetic CSVs (`CLAVADDPM, RCTGAN, RDBDIFF, REALTABFORMER, RGCLD, RelDiff, SDV`) and core metric math exist on commit `8346a95d`, but require documented patches before execution: (1) load `data/configs/*.json` into `configs.py` `DatasetConfig` to fix 5 `AttributeError`/silent-skip crashes; (2) fix `privacy/` vs `trajectory_privacy/` path; (3) fix `1 - TTW` inversion & stop averaging unbounded `dcr`/`cs_dcr` in `aggregate_benchmark_results.py`; (4) filter static parent cols out of `LG` metrics and remove `make_grid` endpoint leakage; (5) install `POT`, `sdmetrics`, `xgboost`, `tsfresh` on macOS/Linux (do not use Linux-only `environment.yml`). *Note: Do NOT reuse shipped `REALTABFORMER/ptbxl_database.csv` (real parent copy) or Walmart's 5-week Dec 2011 slice for Paper 4 main tables.* |
| **Patched Seq2Synth Evaluator Suite (`TS, CS, LG, ST, Privacy, SD, MLD-TS, MLE-TS`) Applied to `P02` (`Rossmann, Airbnb, Berka`) & `P03` (`CMAPSS, PTB-XL, Citi Bike, Walmart`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Metric modules can be invoked as secondary diagnostic evaluators on physical banks generated via `protocol/prepare.py` + upstream baseline repos once patched for: (1) `configs.py` wiring; (2) `seq2syn` -> `seq2synth.utility` import + `mld_ts.json` path + unified data loader; (3) `1 - TTW`, `2-Wasserstein` vs `1-Wasserstein`, static-field exclusion, leak-free split/vocab/threshold fitting, and `IsHoliday` categorical preservation; (4) pip install of `POT, sdmetrics, xgboost, tsfresh`. Primary Paper 4 scoring uses canonical `evaluate.py`. |
| **Remaining 6 Unshipped Datasets (`Fannie Mae`, `Freddie Mac`, `Home Credit`, `Google Cluster`, `Coupon`, `H&M`)** | **`BLACK_BOX_AVOID`** | Zero real/synthetic data shipped; zero prep scripts (except `process_google_cluster.py` without shards); deleted `MultiParentConditionalSimilarity` (`Coupon`/`H&M`); `home_credit` explicitly excluded in `run_timestamp_fidelity.py:312`; missing `mld_ts`/`mle_ts` configs; corrupted/unreproducible published tables (`Table 15`, `Table 23`, `Table 24`, `Table 25`). |
