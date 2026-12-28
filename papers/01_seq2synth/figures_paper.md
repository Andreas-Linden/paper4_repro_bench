# Seq2Synth (`arXiv:2607.15606v3`) — Complete Figure Extraction (Stage 1: Paper-Only)

This document inventories **all 10 compiled figures** from the extended arXiv version (`extended_version.tex` / `2607.15606v3.pdf`). Every empirical and schematic figure was inspected directly via both its LaTeX caption/alt-text/prose and its rendered image/PDF file (`figs/*`, `figs_extended/*`). Numeric values read directly from rendered plots are explicitly distinguished from values stated in captions or body prose.

---

## Figure 1 — Motivation for Temporal Fidelity Evaluation
- **LaTeX label / Source file:** `fig:motivation` | `figs/motivation.pdf` (Section 1, Introduction)
- **Type:** Conceptual + illustrative 4-panel diagnostic figure (referred to in Section 1 prose as illustrating ClavaDDPM failure modes).
- **Caption (verbatim):** *"Motivation for temporal fidelity evaluation. (a) Synthetic data may appear similar to real data when evaluated only by marginal distributions. However, temporal views reveal mismatches in (b) timestamp fidelity, (c) cross-sectional distributions across time, and (d) trajectory-level evolution."*
- **Axes & Plotted Series (read from PDF):**
  - **Panel (a) Marginal Distribution:** x-axis `distribution` (ticks: `50, 150, 250, 350, 450, 550`), y-axis `customers` (unlabelled scale). Two nearly identical bimodal density curves: `Real Data` (blue filled curve) and `Synthetic Data` (orange outline). Warning box: *"Marginal distribution may not be enough to explain the data!"*
  - **Panel (b) Timestamp Fidelity:** Two timeline sub-panels spanning `t_0` to `t_5` (`Real Data` blue, `Synthetic Data` orange). Top sub-panel highlights `duplicate timestamps` (two stacked points at `t_1` and `t_4`); bottom sub-panel highlights `missing timestamps` (empty dashed boxes at `t_2` and `t_4`).
  - **Panel (c) Cross-Sectional Distribution:** x-axis `time` (ticks: `2014-08-01`, `2014-11-01`, `2015-02-01`, `2015-04-01`), y-axis `customers` (unlabelled numeric scale). Real (blue) vs. synthetic (orange) series diverge noticeably at aligned calendar dates; shaded pink gap labeled `discrepancy on cross-sectional distribution`.
  - **Panel (d) Trajectory-Level Distribution:** x-axis `time` (`2014-08-01` to `2015-04-01`), y-axis `customers` (unlabelled numeric scale). Smooth upward real trajectory (blue) vs. fluctuating synthetic trajectory (orange); red arrows highlight `first difference misalignment` and `discrepancy on trajectory-level distribution`.
- **Plotted Datasets / Models:** Prose (Section 1) states this illustrates ClavaDDPM on sequential retail/customer data (date range `2014-08-01` to `2015-04-01` matches Rossmann-style customer counts, though panels (b)–(d) are stylized/illustrative diagrams rather than exact quantitative benchmarks).
- **Scientific Claim:** Generators (e.g., ClavaDDPM) can achieve near-perfect marginal fidelity while simultaneously violating basic timestamp validity, cross-sectional dynamics, and trajectory-level evolution.

---

## Figure 2 — Overview of Proposed Temporal Fidelity Evaluation Metrics
- **LaTeX label / Source file:** `fig:metrics_overview` | `figs/metrics_overview.pdf` (Section 3, Seq2Synth Benchmark)
- **Type:** 4-column schematic architecture diagram.
- **Caption (verbatim):** *"Overview of proposed temporal fidelity evaluation metrics. Timestamp Fidelity detects temporal violations. Cross-Sectional Fidelity captures distribution differences at each time step. Longitudinal Fidelity compares step-level differences and global trajectory differences. Structural Fidelity checks similarity in table relationship."*
- **Visual Elements (read from PDF):**
  - **Column 1 — Timestamp:** Three timelines (`t_0`–`t_5`, plus `t_-1` and `t_6` in bottom row) illustrating `Duplication` (stacked points at `t_3` and `t_5`), `Missing Grids` (missing `t_2` and `t_4`), and `Out of Range` (points at `t_-1` and `t_6`). Summary pill: *"Detects timestamp violations"*.
  - **Column 2 — Cross-Sectional:** Multi-trajectory plot over `time (t)` (`1..10`) for Real (blue, top) vs. Synthetic (orange, bottom) with a vertical green dashed slice at `t = 4`, feeding into two histograms (`Real Data` narrow peaked vs. `Synthetic Data` flat/broad). Summary pill: *"Compares distribution per time step"*.
  - **Column 3 — Longitudinal:** Top sub-panel `Step-Level (Δx)` showing smooth real vs. jagged synthetic consecutive changes (*"Evaluates step-level difference"*); bottom sub-panel `Trajectory-Level` comparing global real vs. synthetic trajectory bundles (*"Measures global trajectory difference"*).
  - **Column 4 — Structural:** Parent `Store (id: 1, 2, 3)` linked via `FK (1:N)` to child `Sales` (`id: 1,1,1,2,2,2` real vs. `1,2,2,2,2,2` synthetic) and bottom `Cardinalities` bar charts (`parent ID` vs. `child ID`, uniform real vs. noisy synthetic).
- **Scientific Claim:** Visual taxonomy of Seq2Synth's four complementary temporal fidelity dimensions.

---

## Figure 3 — Longitudinal Sub-Metric Profiles on Rossmann (Heatmap)
- **LaTeX label / Source file:** `fig:rossmann_lg_heatmap` | `figs/rossmann_lg_heatmap.pdf` (Section 4.2, Results — Finding 2)
- **Type:** Empirical annotated heatmap (8 models × 3 sub-metrics).
- **Caption (verbatim):** *"Longitudinal sub-metric profiles on Rossmann under the interpolation-fill variant. All scores lie in $[0,1]$, with higher values indicating better longitudinal fidelity."*
- **Axes & Colorbar (read from PDF):**
  - **Y-axis (Models, top to bottom):** `TabDiT`, `SDV`, `RGCLD`, `RelDiff`, `ClavaDDPM`, `RTF`, `RCTGAN`, `RDBDiff` (8 models).
  - **X-axis (Sub-metrics):** `FirstDiff KSComp`, `TransMat TVComp`, `AutoCorr Sim`.
  - **Colorbar:** `Score`, diverging blue-white-red scale from `0.60` (dark blue) to `1.00` (dark red), tick step `0.05`.
- **Exact Numeric Values Read Directly from Heatmap Cells:**

| Model | `FirstDiff KSComp` (↑) | `TransMat TVComp` (↑) | `AutoCorr Sim` (↑) |
| :--- | :---: | :---: | :---: |
| **TabDiT** | `0.981` | `0.957` | `0.954` |
| **SDV** | `0.738` | `0.923` | `0.932` |
| **RGCLD** | `0.747` | `0.935` | `0.891` |
| **RelDiff** | `0.646` | `0.910` | `0.909` |
| **ClavaDDPM** | `0.622` | `0.859` | `0.980` |
| **RTF** | `0.789` | `0.931` | `0.693` |
| **RCTGAN** | `0.608` | `0.838` | `0.914` |
| **RDBDiff** | `0.627` | `0.858` | `0.857` |

- **Values Mentioned in Caption / Prose:** None numerically in the compiled text; prose (Section 4.2) claims qualitatively that TabDiT has the strongest profile, RTF performs well on order-sensitive metrics, and *"ClavaDDPM and SDV preserve autocorrelation well but are weaker on local changes and transitions, whereas RTF shows the opposite pattern."*
- **CRITICAL PAPER-INTERNAL ANOMALY (Dataset-Swap Contradiction vs. Table 24):**
  - For all **7 non-TabDiT models** (`ClavaDDPM`, `RCTGAN`, `RDBDiff`, `RGCLD`, `RelDiff`, `SDV`, `RTF`), the `FirstDiff KSComp` and `AutoCorr Sim` values printed in Figure 3 are **100% identical to Fannie Mae** in Table 24 (`table_24.csv`), NOT Rossmann!
  - In Table 24 (`tab:submetric-long`), **Rossmann** values are completely different: `FirstDiff` is `0.900–0.998` (not `0.608–0.981`), `TransMat` is `0.868–0.981`, and `AutoCorr` has **SDV = `0.675`** (worst of all 8 models!) and **RTF = `0.941`** (second best of all 8 models!) — the **exact opposite** of Figure 3 (`SDV = 0.932`, `RTF = 0.693`) and the exact opposite of the scientific claim written in Section 4.2!
  - Meanwhile, `TabDiT` in Figure 3 (`0.981, 0.957, 0.954`) only exists on Rossmann/Berka/Airbnb (not Fannie Mae), yet its `FirstDiff` (`0.981`) and `TransMat` (`0.957`) also differ from Table 24 Rossmann (`0.998`, `0.980`), matching only `AutoCorr` (`0.954`). Furthermore, the `TransMat` column for the 7 non-TabDiT models (`0.838–0.935`) matches neither Rossmann (`0.868–0.981`) nor Fannie Mae (`0.786–0.863`) in Table 24.
- **Scientific Claim (Paper Text):** Longitudinal fidelity is multi-faceted: models can preserve autocorrelation while failing on local first-differences/transitions (or vice versa), so longitudinal sub-metrics must be evaluated separately. *(Note: the empirical evidence cited for Rossmann in this figure is severely corrupted by the Fannie Mae data swap.)*

---

## Figure 4 — Structural Fidelity Sub-Metrics on Walmart (Grouped Bar Chart)
- **LaTeX label / Source file:** `fig:st_walmart` | `figs/st_walmart.pdf` (Section 4.2, Results — Finding 2)
- **Type:** Empirical annotated grouped bar chart (7 models × 3 structural sub-metrics).
- **Caption (verbatim):** *"Structural fidelity sub-metrics on Walmart. All scores are normalized in $[0,1]$, with higher values indicating better structural fidelity."*
- **Axes & Legend (read from PDF):**
  - **X-axis (Models, left to right):** `RDBDiff`, `RGCLD`, `ClavaDDPM`, `RelDiff`, `SDV`, `RCTGAN`, `RTF` (7 models; TabDiT not evaluated on Walmart).
  - **Y-axis:** `Score`, range `0.0` to `1.1` (ticks `0.0, 0.2, 0.4, 0.6, 0.8, 1.0`).
  - **Legend (3 bars per model):** Teal = `SequenceLengthSimilarity`, Orange = `TemporalCardinalityShapeSimilarity`, Steel-blue = `DynamicKHopCorrelationSimilarity`.
- **Exact Numeric Values Read Directly from Bar Labels (all verified to match Table 25 `table_25.csv` Walmart rows exactly, and their unweighted 3-metric average matches Table 3 & Table 15 Walmart `ST` exactly!):**

| Model | `SequenceLengthSimilarity` (↑) | `TemporalCardinalityShapeSimilarity` (↑) | `DynamicKHopCorrelationSimilarity` (↑) | Unweighted Mean (= Table 3/15 `ST`) |
| :--- | :---: | :---: | :---: | :---: |
| **RDBDiff** | `1.000` | `0.709` | `0.953` | `0.887` |
| **RGCLD** | `0.967` | `0.729` | `0.950` | `0.882` |
| **ClavaDDPM** | `0.956` | `0.704` | `0.931` | `0.864` |
| **RelDiff** | `1.000` | `0.591` | `0.822` | `0.804` |
| **SDV** | `0.878` | `0.598` | `0.881` | `0.786` |
| **RCTGAN** | `0.844` | `0.547` | `0.801` | `0.731` |
| **RTF** | `0.322` | `0.420` | `0.811` | `0.518` |

- **Protocol Note (from Section 4.2 prose):** `SequenceLengthSimilarity` and `TemporalCardinalityShapeSimilarity` are computed from raw generator outputs, whereas `DynamicKHopCorrelationSimilarity` uses the sparse post-processed variant.
- **Scientific Claim:** Autoregressive sequence generation (`RTF`) collapses on sequence length (`0.322`) and temporal cardinality (`0.420`) in multi-child schemas despite strong timestamp/longitudinal scores on linear schemas, whereas schema-aware relational diffusion models (`RDBDiff`, `RGCLD`, `ClavaDDPM`) preserve structural relationships much better.

---

## Figure 5 — Temporal Post-Processing Pipeline Overview
- **LaTeX label / Source file:** `fig:postprocessing_online` | `figs_extended/post_processing.pdf` (Appendix D)
- **Type:** 5-stage pipeline workflow diagram.
- **Caption (verbatim):** *"Detailed overview of the temporal post-processing pipeline. This deterministic five-stage process is applied to generative model outputs before non-timestamp fidelity evaluation."*
- **Visual Elements & Labels (read from PDF):**
  - Input: `Raw Synthetic Data` → branches immediately upward to blue box `Timestamp Metrics Recording Here` (pre-pipeline recording) and rightward through 5 stages:
    1. **Stage 1** (green, always applied): `Chronological Sorting` — intervention badge `ρ_1 (trajectory-level)`.
    2. **Stage 2** (green, always applied): `Time Representation Alignment` — badge `- (no ρ)`.
    3. **Stage 3** (green, always applied): `Temporal Boundary Trimming` — badge `ρ_3`.
    4. **Stage 4** (green, always applied): `Deduplication` — badge `ρ_5`.
    5. **Stage 5** (orange, regular time-series only): `Selective Imputation` — badge `ρ_6`.
  - Yellow configuration note box: *"Default: Sparse (NaN insertion); Variants: ID-Fill, Prev-Fill, Interp_Fill; → See Section D.2 for configuration details"*.
  - Outputs (4 purple boxes): `Cross-Sectional`, `Longitudinal`, `Structural`, `Privacy`.
- **Internal Consistency Note:** The diagram badges skip `ρ_4` (labeling Stage 4 as `ρ_5` and Stage 5 as `ρ_6`), whereas Appendix D.2 prose refers to Stage 5's intervention ratio as `ρ_5`. Also, the output arrows route `Structural` after Stage 5, even though Section 4.2 states that two of three structural sub-metrics (`SequenceLengthSimilarity`, `TemporalCardinalityShapeSimilarity`) are computed from raw generator outputs.
- **Scientific Claim:** Separates raw timestamp validity evaluation from downstream temporal metrics via a deterministic repair pipeline so basic timestamp errors do not mechanically corrupt non-timestamp scores.

---

## Figure 6 — Imputation Sensitivity Analysis (Model Ranks Across Stage-5 Variants)
- **LaTeX label / Source file:** `fig:imputation_sensitivity` | `figs_extended/imputation_sensitivity.pdf` (Appendix E.2)
- **Type:** Empirical 2-panel rank-trajectory line chart.
- **Caption (verbatim):** *"Model ranks under different post-processing imputation variants on Rossmann and Walmart. Each colored line traces one model across imputation variants. The rank ordering is largely stable across default sparse insertion, ID-fill, previous-fill, and interpolation-fill variants, suggesting that the choice of imputation strategy has limited impact on comparative model evaluation."*
- **Axes & Legend (read from PDF):**
  - **Panels:** Left = `Rossmann | Long` (8 models, y-axis `Rank (1=best)` inverted `1` at top to `8` at bottom); Right = `Walmart | Long` (7 models, y-axis `1` to `8`, only ranks `1..7` occupied).
  - **X-axis (`Variant`):** `default` (sparse/NaN-fill), `id_fill`, `prev_fill`, `interp_fill`.
  - **Legend (8 colored lines):** Blue = `CLAVADDPM`, Orange = `RCTGAN`, Green = `RDBDIFF`, Red = `RGCLD`, Purple = `RelDiff`, Brown = `SDV`, Pink = `REALTABFORMER`, Gray = `TabDiT`.
- **Exact Ranks Read Directly from Plot:**

| Dataset (`Long`) | Model | `default` | `id_fill` | `prev_fill` | `interp_fill` | Matches Table 3/15 `LG` Rank? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Rossmann** | `TabDiT` | 1 | 1 | 1 | 1 | Yes (0.975, #1) |
| **Rossmann** | `REALTABFORMER` | 2 | 2 | 2 | 2 | Yes (0.948, #2) |
| **Rossmann** | `CLAVADDPM` | 4 | 3 | 3 | 3 | Yes at `interp_fill` (0.917, #3) |
| **Rossmann** | `RDBDIFF` | 3 | 4 | 4 | 4 | Yes at `interp_fill` (0.915, #4) |
| **Rossmann** | `RGCLD` | 5 | 5 | 5 | 5 | Yes (0.902, #5) |
| **Rossmann** | `RelDiff` | 6 | 6 | 6 | 6 | Yes (0.882, #6) |
| **Rossmann** | `RCTGAN` | 7 | 7 | 7 | 7 | Yes (0.872, #7) |
| **Rossmann** | `SDV` | 8 | 8 | 8 | 8 | Yes (0.789, #8) |
| **Walmart** | `CLAVADDPM` | 1 | 1 | 1 | 1 | Yes (0.887, #1) |
| **Walmart** | `RGCLD` | 3 | 3 | 2 | 2 | Yes at `interp_fill` (0.872, #2) |
| **Walmart** | `RDBDIFF` | 2 | 2 | 3 | 3 | Yes at `interp_fill` (0.868, #3) |
| **Walmart** | `RelDiff` | 4 | 5 | 4 | 4 | Yes at `interp_fill` (0.852, #4) |
| **Walmart** | `RCTGAN` | 5 | 4 | 5 | 5 | Yes at `interp_fill` (0.844, #5) |
| **Walmart** | `SDV` | 6 | 6 | 6 | 6 | Yes (0.814, #6) |
| **Walmart** | `REALTABFORMER` | 7 | 7 | 7 | 7 | Yes (0.690, #7) |

- **Scientific Claim:** Comparative model rankings under the longitudinal metric group are largely robust to the Stage-5 imputation strategy (`default`/sparse vs. `id_fill` vs. `prev_fill` vs. `interp_fill`), with only minor adjacent-rank swaps (`ClavaDDPM`/`RDBDiff` on Rossmann; `RGCLD`/`RDBDiff` and `RelDiff`/`RCTGAN` on Walmart). *(Note: `interp_fill` ranks in Figure 6 match Table 3/15 `LG` ranks 100%, confirming Table 3/15 used `interp_fill` for `LG`.)*

---

## Figure 7 — TT-Wasserstein Evaluation on Rossmann (Raw & First-Differenced Trajectories)
- **LaTeX label / Source file:** `fig:rossmann_tabdit_ttw` | `figs_extended/rossmann_tabdit_ttw.png` (Appendix F.6)
- **Type:** Empirical 2×2 time-series line plot comparing cross-sectional/representative trajectories of `Sales` and `Customers` on Rossmann.
- **Caption (verbatim):** *"TT-Wasserstein evaluation on the Rossmann dataset. The upper panel shows raw trajectories, while the lower panel shows first-differenced trajectories."*
- **Axes (read from PNG):**
  - **X-axis (all 4 panels):** `Timestamp`, range `0` to `64` (ticks every 8 steps: `0, 8, 16, 24, 32, 40, 48, 56, 64`; curves span timesteps `1..61` — matching Rossmann's 61-day trajectory length in Table 11).
  - **Top-left Y-axis:** `Sales` (`0` to `10000`, ticks every `2000`). Real curve shows sharp weekly periodicity (Sunday closures dropping to `0` at timestamps `7, 14, 21, 28, 35, 42, 49, 56` and Monday/biweekly promo spikes up to `~10,300`).
  - **Top-right Y-axis:** `Customers` (`0` to `1000`, ticks every `200`). Real curve peaks near `900–940` and drops to `0` every 7th day.
  - **Bottom-left Y-axis:** `Δ Sales` (`-6000` to `10000`, ticks every `2000`). Real curve shows sharp negative drops (`~ -5800`) and positive Monday spikes (`~ +6000` to `+10,100`).
  - **Bottom-right Y-axis:** `Δ Customers` (`-600` to `800`, ticks every `200`). Real curve swings between `~ -600` and `+870`.
- **Exact Legend Values Read Directly from Image (`rossmann_tabdit_ttw.png`):**
  - `Real (TTW=0.032)` (black solid)
  - `TabDiT (TTW=0.045)` (blue solid) — tracks peaks and drops very closely
  - `RTF (TTW=0.050)` (orange solid) — captures weekly zero drops accurately, slightly lower sales amplitude (`~4500–7000` vs. real `~5500–10000`)
  - `RDBDIFF (TTW=0.096)` (green solid) — damped amplitude (drops only to `~2000–2500` instead of `0`)
  - `CLAVADDPM (TTW=0.111)` (red solid) — similarly damped drops (`~2500`)
  - `RGCLD (TTW=0.118)` (purple solid) — further damped drops
  - `RCTGAN (TTW=0.136)` (brown solid) — largely flat around `5000–7000`, missing weekly closures
  - `SDV (TTW=0.136)` (pink dashed) — smooth/flat curve around `4200–6700`, missing periodicity completely
  - `RelDiff (TTW=0.138)` (gray solid) — flat/elevated around `6500–8000`, missing weekly closures
- **CRITICAL PAPER-INTERNAL ANOMALY (Contradiction vs. Table 20 & Table 24):**
  - **Figure 7 vs. Table 20 (`tab:tt_wasserstein`):** Figure 7 legend reports **`RDBDIFF (TTW=0.096)`** and **`RGCLD (TTW=0.118)`**, whereas Table 20 reports **`RDBDiff = 0.136`** and **`RGCLD = 0.096`**! All other 7 values (`Real=0.032`, `TabDiT=0.045`, `RTF=0.050`, `ClavaDDPM=0.111`, `RCTGAN=0.136`, `SDV=0.136`, `RelDiff=0.138`) agree between Figure 7 and Table 20.
  - **Figure 7 / Table 20 vs. Table 24 (`tab:submetric-long`, `1 - TT-W`):** NONE of the Rossmann values in Table 24 (`ClavaDDPM=0.905, RCTGAN=0.880, RDBDiff=0.921, RGCLD=0.899, RelDiff=0.880, SDV=0.880, RTF=0.946, TabDiT=0.991`) equal `1 - TTW` from either Figure 7 or Table 20!
- **Scientific Claim:** TT-Wasserstein distance aligns visually with trajectory-level fidelity: lower TTW models (`TabDiT`, `RTF`) reproduce both level, weekly periodicity, and abrupt first-difference jumps, whereas higher TTW models (`RCTGAN`, `SDV`, `RelDiff`) produce overly smoothed or structurally misaligned curves.

---

## Figure 8 — Case Study 1: Duplicate Timestamps and Missing Grid Points
- **LaTeX label / Source file:** `fig:case_duplicate_missing` | `figs_extended/case_study_1.png` (Appendix F.7.1)
- **Type:** Empirical single-trajectory timestamp dot-stack diagnostic plot (dataset and generator model are NOT named in caption or prose, though the daily grid `Aug–Oct 2014` matches Rossmann).
- **Caption (verbatim):** *"Case study of duplicate timestamps and missing grid points. Each point corresponds to one record, so the number of points at each timestamp represents the record count at that timestamp."*
- **Axes & Exact Counts Read Directly from Plot Annotations:**
  - **X-axis:** `Timestamp`, daily vertical gridlines from late July / `Aug 01` through `Sep 30` (`2014-Oct` label at bottom-right; ticks: `Aug, 08, 15, 22, Sep, 08, 15, 22, Oct`).
  - **Top Panel (`Real Support`):** Annotation box: `unique=62  dup=0  missing=0  out-left=0  out-right=0`. Exactly 1 black dot at every single daily grid point (62 points total).
  - **Bottom Panel (`Synthetic Generated`):** Annotation box: `unique=33  dup=29  missing=29  out-left=0  out-right=0`. Orange dots stacked up to 4 records high on some dates (e.g., 4 stacked records around Aug 14, Aug 23, Sep 09, Sep 23; 3 stacked on Jul 31, Aug 31, Sep 21, Sep 30) while leaving 29 daily slots empty (total records = `33 + 29 = 62`, matching sequence length exactly!).
- **Subtle Observation:** Total records = 62 (`unique=62` for Real Support), whereas Table 11 lists Rossmann `avg traj. length = 61.00` (suggesting either an inclusive endpoint convention or a different Rossmann subset/entity).
- **Scientific Claim:** A generator can match total sequence length (`62`) and temporal range (`out-left=0, out-right=0`) while severely violating timestamp uniqueness (`dup=29`) and grid completeness (`missing=29`).

---

## Figure 9 — Case Study 2: Out-of-Range Timestamp Generation
- **LaTeX label / Source file:** `fig:case_out_of_range` | `figs_extended/case_study_2.png` (Appendix F.7.1)
- **Type:** Empirical single-trajectory timestamp dot-stack diagnostic plot (dataset and generator model NOT named; weekly Friday grid in `2011-Dec`, Dec 02, 09, 16, 23, 30 — matches Walmart weekly dates!).
- **Caption (verbatim):** *"Case study of out-of-range timestamp generation. Each point corresponds to one record, so the number of points at each timestamp represents the record count at that timestamp."*
- **Axes & Exact Counts Read Directly from Plot Annotations:**
  - **X-axis:** `Timestamp`, ticks `Dec, 05, 09, 13, 17, 21, 25, 29` (`2011-Dec` at bottom-right). Shaded gray real support spans `Dec 02` to `Dec 30`.
  - **Top Panel (`Real Support`):** Annotation box: `unique=5  dup=0  missing=0  out-left=0  out-right=0`. Five evenly spaced weekly black dots (Dec 02, 09, 16, 23, 30).
  - **Bottom Panel (`Synthetic Generated`):** Annotation box: `unique=5  dup=0  missing=0  out-left=1  out-right=0`. Five orange dots: one at `Dec 01` (to the **left** of the shaded real support window!), one at `Dec 02`, and three irregular points near Dec 20, Dec 27, Dec 28. *(Note: `missing=0` in the box despite empty slots on Dec 09, 16, 23, 30 — likely because this diagnostic was run in irregular-series mode or counts only boundary/dup stats differently.)*
- **Internal Consistency Note:** The LaTeX `\Description` alt-text erroneously states the synthetic trajectory places a record *"beyond the right-hand boundary"*, whereas the body prose (*"before the valid observation window"*) and the rendered plot (`out-left=1  out-right=0`) both show a **left-boundary** violation.
- **Scientific Claim:** Realistic trajectory length (`5` records) and zero duplicates (`dup=0`) do not guarantee temporal range compliance (`out-left=1`).

---

## Figure 10 — Case Study 3: Temporal Span Truncation
- **LaTeX label / Source file:** `fig:case_span_truncation` | `figs_extended/case_study_3.png` (Appendix F.7.1)
- **Type:** Empirical single-trajectory timestamp dot-stack diagnostic plot (dataset and generator model NOT named; same `2014-Aug` to `2014-Oct` 62-day real support as Figure 8).
- **Caption (verbatim):** *"Case study of temporal span truncation. Each point represents a generated record, and the number of points at each timestamp indicates the number of records assigned to that timestamp."*
- **Axes & Exact Counts Read Directly from Plot Annotations:**
  - **X-axis:** `Timestamp`, ticks `Aug, 08, 15, 22, Sep, 08, 15, 22, Oct` (`2014-Oct`).
  - **Top Panel (`Real Support`):** Annotation box: `unique=62  dup=0  missing=0  out-left=0  out-right=0`. 62 consecutive daily black dots.
  - **Bottom Panel (`Synthetic Generated`):** Annotation box: `unique=17  dup=0  missing=0  out-left=0  out-right=0`. 17 consecutive daily orange dots concentrated exclusively in the final subinterval (`Sep 14` through `Sep 30`), leaving `Aug 01–Sep 13` completely uncovered. *(Note: annotation box says `missing=0` because missing grid points are counted only within the synthetic trajectory's own observed span `[t_first, t_last]`, matching Appendix D.1's Stage-5 definition!)*
- **Scientific Claim:** Even when synthetic timestamps are strictly unique, regular, and in-range (`dup=0, out-left=0, out-right=0`), a generator can collapse onto a short temporal subinterval (`17/62` days), underscoring the need for `TrajectoryDurationSimilarity` and `GridCompleteness`.
