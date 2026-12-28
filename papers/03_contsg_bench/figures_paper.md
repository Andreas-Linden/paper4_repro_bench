# Figures Inventory & Extracted Values: ConTSG-Bench (`arXiv:2603.04767v1`)

This document inventories **all 25 figures** rendered in `2603.04767v1.pdf` (`example_paper.tex`), separating **verbatim caption / paper-text facts** from **values visually read and vector-verified from each figure PDF** inside `tex_src/figure/`.

---

## Summary Table of All 25 Figures

| Fig # | PDF Page | LaTeX Label | Source File (`tex_src/`) | Type | Section / RQ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Figure 1** | p. 1 | `fig:task_condition` | `figure/figure_task_condition.pdf` | Conceptual taxonomy diagram | Sec. 1 & 3.1 |
| **Figure 2** | p. 6 | `fig:main_results_rank_groups` | `figure/model_ranking.pdf` | Empirical horizontal bar chart (ranks) | Sec. 4.1 (RQ1) |
| **Figure 3** | p. 6 | `fig:rq2_metrics` | `figure/rq2_combined_comparison.pdf` | Empirical grouped bar chart (log scale) | Sec. 4.2 (RQ2) |
| **Figure 4** | p. 7 | `fig:rq3_finegrained` | `figure/combined_rq3_paper_fig.pdf` | Empirical 3-panel bar + line charts | Sec. 4.3 (RQ3) |
| **Figure 5** | p. 8 | `fig:compositional_generalization` | `figure/retrieval_head_tail_top1_rate_all_datasets_mean.pdf` | Empirical 2-panel scatter + bar chart | Sec. 4.4 (RQ4) |
| **Figure 6** | p. 8 | `fig:substitutability_generated_fraction` | `figure/drop_ratio_boxplot.pdf` | Empirical horizontal boxplots | Sec. 4.5 (RQ5) |
| **Figure 7** | p. 14 | `vis:llm_cap` | `figure/vis_llm_captioning.pdf` | Pipeline diagram | App. A.2.1 |
| **Figure 8** | p. 18 | `vis:airquality` | `figure/vis_airquality.pdf` | Dataset example (3 modalities) | App. A.2.4 |
| **Figure 9** | p. 18 | `vis:telecomTS` | `figure/vis_telecomTS.pdf` | Dataset example (3 modalities) | App. A.2.4 |
| **Figure 10** | p. 18 | `vis:ettm1` | `figure/vis_ettm1.pdf` | Dataset example (3 modalities) | App. A.2.4 |
| **Figure 11** | p. 20 | `vis:instanbul` | `figure/vis_istanbul.pdf` | Dataset example (3 modalities) | App. A.2.4 |
| **Figure 12** | p. 21 | `vis:ptbxl` | `figure/vis_ptbxl.pdf` | Dataset example (paired morph/concept) | App. A.3.1 |
| **Figure 13** | p. 23 | `vis:weather` | `figure/vis_weather.pdf` | Dataset example (paired morph/concept) | App. A.3.2 |
| **Figure 14** | p. 33 | `fig:gen_quality_synthu` | `figure/case_study/SynthU.pdf` | Qualitative case study (10 models, 1 var) | App. D.1.2 |
| **Figure 15** | p. 33 | `fig:gen_quality_synthm` | `figure/case_study/SynthM.pdf` | Qualitative case study (10 models, 2 vars) | App. D.1.2 |
| **Figure 16** | p. 33 | `fig:gen_quality_airquality_beijing` | `figure/case_study/AirQuality_Beijing.pdf` | Qualitative case study (10 models, 3 vars shown) | App. D.1.2 |
| **Figure 17** | p. 33 | `fig:gen_quality_telecomts` | `figure/case_study/TelecomTS.pdf` | Qualitative case study (10 models, 2 vars) | App. D.1.2 |
| **Figure 18** | p. 33 | `fig:gen_quality_ettm1` | `figure/case_study/ETTm1.pdf` | Qualitative case study (10 models, 1 var) | App. D.1.2 |
| **Figure 19** | p. 34 | `fig:gen_quality_istanbul_traffic` | `figure/case_study/Istanbul_Traffic.pdf` | Qualitative case study (10 models, 1 var) | App. D.1.2 |
| **Figure 20** | p. 34 | `fig:gen_quality_ptbxl_conceptual` | `figure/case_study/PTBXL_Conceptual.pdf` | Qualitative case study (10 models, 3 vars shown) | App. D.1.2 |
| **Figure 21** | p. 34 | `fig:gen_quality_ptbxl_morphological` | `figure/case_study/PTBXL_Morphological.pdf` | Qualitative case study (10 models, 3 vars shown) | App. D.1.2 |
| **Figure 22** | p. 34 | `fig:gen_quality_weather_conceptual` | `figure/case_study/WEATHER_Conceptual.pdf` | Qualitative case study (10 models, 3 vars shown) | App. D.1.2 |
| **Figure 23** | p. 35 | `fig:gen_quality_weather_morphological` | `figure/case_study/WEATHER_Morphological.pdf` | Qualitative case study (10 models, 3 vars shown) | App. D.1.2 |
| **Figure 24** | p. 35 | `fig:rq2_rank_scatter` | `figure/rq2_rank_scatter_morphological_vs_conceptual.pdf` | Empirical 4-panel rank scatter plot | App. D.2 (RQ2) |
| **Figure 25** | p. 35 | `fig:temporal_confusion` | `figure/confusion_row.pdf` | Empirical 7-panel 4×4 confusion matrices | App. D.3.2 (RQ3) |

---

## Detailed Figure-by-Figure Extraction

### Figure 1 — Condition Modality & Semantic Abstraction Overview (`fig:task_condition`, p. 1)
- **File:** `figure/figure_task_condition.pdf`
- **Verbatim Caption:** "Conditional time series generation with varying conditioning modalities (text, attribute, class label) and semantic abstraction levels (morphological vs. conceptual)."
- **Visual Elements:**
  - Top band (**Modality**): three conditioning modalities — *Text* (`"Variate 0 is a generally increasing trend with..."`), *Attribute* (key-value table, e.g., `trend: up`), *Class Label* (one-hot vector `[0, ..., 1, ..., 0]^T`).
  - Center flow: `Condition c ∈ C` → `Conditional Generator p_θ(x | c)` → `Time Series x̂ ∈ R^{L × F} ~ p_θ(x | c)` (schematic curve labeled `Temperature` over `Time Step`).
  - Bottom band (**Semantic Abstraction**): *Morphological* (`"Variate 0 is a generally increasing trend with moderate volatility and no clear periodicity..."`) vs. *Conceptual* (`"The current weather is clear... The humidity levels are dropping but remain high."`).
- **Scientific Claim:** Formalizes ConTSG-Bench's two-axis disentanglement of conditions: modality (`class label`, `attribute`, `text`) × semantic abstraction (`morphological`, `conceptual`).

---

### Figure 2 — Overall Model Ranking Across Fidelity & Adherence (`fig:main_results_rank_groups`, p. 6)
- **File:** `figure/model_ranking.pdf`
- **Verbatim Caption:** "Model ranking under two metric groups: (left) generation fidelity that evaluates marginal distribution of generated time series; (right) condition adherence that evaluates joint/conditional alignment between time series and conditions."
- **Axes & Encoding:**
  - **Left panel ("Generation Fidelity"):** x-axis = `Average Rank (lower is better)` (ticks `0, 2, 4, 6, 8`); y-axis = 10 models ordered top-to-bottom from best to worst rank.
  - **Right panel ("Condition Adherence"):** x-axis = `Average Rank (lower is better)` (ticks `0, 2, 4, 6, 8, 10`); y-axis = 10 models ordered top-to-bottom from best to worst rank.
  - **Color encoding:** Blue = `Text-based` (`VerbalTS`, `Text2Motion`, `Bridge`, `DiffuSETS`, `T2S`); Orange = `Attribute-based` (`TEdit`, `TimeWeaver`, `WaveStitch`); Green = `Label-based` (`TimeVQVAE`, `TTSCGAN`).
  - **Error bars:** Horizontal symmetric bars around each bar tip ("error bars reflect cross-dataset variability", Sec. 4.1).
- **Plotted Datasets (Text Claim):** Aggregated across benchmark datasets (exact subset contributing to Figure 2 is not printed on the plot; see discrepancy note below).
- **Plotted Models (10):** `VerbalTS`, `TEdit`, `TimeWeaver`, `Text2Motion`, `WaveStitch`, `Bridge`, `DiffuSETS`, `TimeVQVAE`, `T2S`, `TTSCGAN`.
- **Key Numeric Values:**
  - *From caption/prose:* No numeric rank values are printed in prose or caption.
  - *Read from figure PDF (exact vector bar lengths & error-bar half-widths, visually verified):*

| Rank | Generation Fidelity (Left) | Avg Rank ± Error Bar | Condition Adherence (Right) | Avg Rank ± Error Bar |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `VerbalTS` (Text) | `3.35 ± 1.38` (`[1.97, 4.72]`) | `VerbalTS` (Text) | `3.19 ± 1.83` (`[1.36, 5.03]`) |
| 2 | `TEdit` (Attr) | `3.60 ± 1.23` (`[2.37, 4.83]`) | `DiffuSETS` (Text) | `3.62 ± 2.45` (`[1.17, 6.06]`) |
| 3 | `TimeWeaver` (Attr) | `4.19 ± 0.83` (`[3.36, 5.02]`) | `TEdit` (Attr) | `3.87 ± 0.77` (`[3.10, 4.63]`) |
| 4 | `Text2Motion` (Text) | `4.77 ± 1.45` (`[3.32, 6.23]`) | `TimeWeaver` (Attr) | `4.10 ± 1.27` (`[2.82, 5.37]`) |
| 5 | `WaveStitch` (Attr) | `5.02 ± 1.08` (`[3.95, 6.10]`) | `Text2Motion` (Text) | `5.19 ± 2.69` (`[2.50, 7.88]`) |
| 6 | `Bridge` (Text) | `5.04 ± 1.29` (`[3.75, 6.33]`) | `WaveStitch` (Attr) | `5.24 ± 1.30` (`[3.94, 6.54]`) |
| 7 | `DiffuSETS` (Text) | `5.12 ± 2.34` (`[2.78, 7.46]`) | `Bridge` (Text) | `5.76 ± 1.57` (`[4.19, 7.33]`) |
| 8 | `TimeVQVAE` (Label) | `6.77 ± 1.96` (`[4.82, 8.73]`) | `TimeVQVAE` (Label) | `6.71 ± 2.53` (`[4.19, 9.24]`) |
| 9 | `T2S` (Text) | `7.17 ± 1.72` (`[5.45, 8.88]`) | `T2S` (Text) | `6.91 ± 2.88` (`[4.03, 9.78]`) |
| 10 | `TTSCGAN` (Label) | `7.80 ± 1.26` (`[6.54, 9.06]`) | `TTSCGAN` (Label) | `8.53 ± 1.22` (`[7.32, 9.75]`) |

- **Exact Scientific Claim (Sec. 4.1):**
  1. Good generation fidelity does not guarantee condition adherence (e.g., `DiffuSETS` jumps from #7 in fidelity to #2 in condition adherence).
  2. Text conditioning offers the highest performance ceiling (`VerbalTS` #1 on both) but also the widest variance (`T2S` near bottom #9), while attribute-conditioned models cluster in the upper-middle tier and label-conditioned baselines rank lowest.
  3. Large cross-dataset error bars show no model dominates across all datasets.
- **Paper-Internal Consistency Note (Important for Stage 2):** Recomputing average ranks directly from Appendix **Tables 22–31** (all 10 dataset configurations, 7 fidelity metrics & 4 adherence metrics) yields a **substantially different ranking** from Figure 2:
  - From Tables 22–31 (Generation Fidelity): `VerbalTS` (3.59), `TEdit` (4.20), `Text2Motion` (4.36), `TimeWeaver` (4.81), `Bridge` (5.34), `WaveStitch` (5.54), `DiffuSETS` (5.74), `TimeVQVAE` (6.77), `TTSCGAN` (7.29), `T2S` (7.36).
  - From Tables 22–31 (Condition Adherence): `VerbalTS` (3.28), `TEdit` (4.05), `Text2Motion` (4.25), `TimeWeaver` (4.61), `WaveStitch` (5.05), **`DiffuSETS` (5.20, #6 — NOT #2!)**, `Bridge` (5.79), `TimeVQVAE` (6.78, n=9), `TTSCGAN` (7.60), `T2S` (8.08).
  - Furthermore, the exact rational values in Figure 2 have denominators of `21`/`84` for 8 models and `15`/`5` for `TEdit` & `TTSCGAN`, suggesting Figure 2 may have been computed on a different subset of datasets/metrics or an earlier run snapshot than Tables 22–31. Verify plotting script in Stage 2.

---

### Figure 3 — Morphological vs. Conceptual Conditioning: Absolute Performance (`fig:rq2_metrics`, p. 6)
- **File:** `figure/rq2_combined_comparison.pdf`
- **Verbatim Caption:** "**Morphological vs. conceptual conditioning: absolute performance.** DTW and CRPS on PTB-XL and Weather under the two condition types."
- **Axes & Encoding:**
  - 4 side-by-side grouped bar charts (blue = `Conceptual`, coral/orange = `Morphological`), all on logarithmic y-axes:
    1. `PTB-XL DTW` (y-axis `DTW`, log ticks `10, 100, 1000`, lower is better ↓)
    2. `PTB-XL CRPS` (y-axis `CRPS`, log axis with single labeled tick `1`, lower is better ↓)
    3. `Weather DTW` (y-axis `DTW`, log ticks `10, 100, 1000`, lower is better ↓)
    4. `Weather CRPS` (y-axis `CRPS`, log axis with single labeled tick `1`, lower is better ↓)
- **Plotted Datasets (2 paired):** `PTB-XL` (Morphological vs. Conceptual), `Weather` (Morphological vs. Conceptual).
- **Plotted Methods (11):** All 10 generative models + `retrieval` baseline.
  - PTB-XL x-axis order: `Bridge`, `DiffuSETS`, `VerbalTS`, `TimeVQVAE`, `TEdit`, `TTSCGAN`, `Text2Motion`, `T2S`, `retrieval`, `TimeWeaver`, `WaveStitch`.
  - Weather x-axis order: `Text2Motion`, `TEdit`, `Bridge`, `VerbalTS`, `retrieval`, `TimeWeaver`, `TimeVQVAE`, `WaveStitch`, `TTSCGAN`, `T2S`, `DiffuSETS`.
- **Key Numeric Values:**
  - *From caption/prose:* No exact DTW or CRPS numeric values are printed anywhere in the paper text or tables.
  - *Read from figure PDF (DTW calibrated directly from exact vector positions of log ticks `10, 100, 1000`; CRPS relative position to tick `1` only because only one y-tick `1` is drawn on CRPS panels):*
    - **PTB-XL DTW (↓):**
      - `Bridge`: Conceptual `97.2`, Morphological `97.7`
      - `DiffuSETS`: Conceptual `97.6`, Morphological `97.8`
      - `VerbalTS`: Conceptual `95.8` (lowest Conceptual), Morphological `102.7`
      - `TimeVQVAE`: Conceptual `98.1`, Morphological `98.1`
      - `TEdit`: Conceptual `99.9`, Morphological `99.0`
      - `TTSCGAN`: Conceptual `102.7`, Morphological `98.9`
      - `Text2Motion`: Conceptual `100.9`, Morphological `100.7`
      - `T2S`: Conceptual `103.6`, Morphological `106.8`
      - `retrieval`: Conceptual `104.3`, Morphological `104.6`
      - `TimeWeaver`: Conceptual `143.8`, Morphological `225.7`
      - `WaveStitch`: Conceptual `1386.4`, Morphological `410.2`
    - **PTB-XL CRPS (↓, visual relative to tick `1`):**
      - First 8 models (`Bridge`, `DiffuSETS`, `VerbalTS`, `TimeVQVAE`, `TEdit`, `TTSCGAN`, `Text2Motion`, `T2S`) all cluster well below `1`, with Conceptual and Morphological nearly tied (DiffuSETS lowest on both, Bridge #2 on both).
      - `retrieval` is just below `1` (nearly equal for Conceptual & Morphological).
      - `TimeWeaver` sits just below `1` (Conceptual) and right at `~1.0` (Morphological).
      - `WaveStitch` spikes well above `1` on both (Conceptual dramatically higher than Morphological).
    - **Weather DTW (↓):**
      - `Text2Motion`: Conceptual `10.5`, Morphological `15.2` (best on both)
      - `TEdit`: Conceptual `15.9`, Morphological `25.8`
      - `Bridge`: Conceptual `15.5`, Morphological `19.1`
      - `VerbalTS`: Conceptual `15.9`, Morphological `25.2`
      - `retrieval`: Conceptual `14.1`, Morphological `19.2`
      - `TimeWeaver`: Conceptual `18.6`, Morphological `23.5`
      - `TimeVQVAE`: Conceptual `16.5`, Morphological `19.4`
      - `WaveStitch`: Conceptual `84.7`, Morphological `140.6`
      - `TTSCGAN`: Conceptual `19.2`, Morphological `19.0`
      - `T2S`: Conceptual `50.9`, Morphological `87.1`
      - `DiffuSETS`: Conceptual `116.3`, Morphological `209.3`
    - **Weather CRPS (↓, visual relative to tick `1`):**
      - Conceptual yields clearly lower CRPS than Morphological for almost all models (`Text2Motion`, `TEdit`, `Bridge`, `VerbalTS`, `retrieval`, `TimeWeaver`, `TimeVQVAE`, `WaveStitch` all below `1`; `TTSCGAN` nearly tied below `1`; `T2S` and `DiffuSETS` above `1` on Morphological and at/above `1` on Conceptual).
- **Exact Scientific Claim (Sec. 4.2):** Condition semantics affect generation difficulty in a dataset-dependent manner: on highly regular ECG signals (PTB-XL), morphological and conceptual conditions give nearly identical DTW/CRPS for most models, whereas on complex meteorological series (Weather), conceptual conditions consistently yield substantially lower error than morphological ones.

---

### Figure 4 — Fine-Grained Control Evaluation (`fig:rq3_finegrained`, p. 7)
- **File:** `figure/combined_rq3_paper_fig.pdf`
- **Verbatim Caption:** "**Fine-grained control evaluation.** *Left:* Joint shapelet classification accuracy on Synth-U, where all three segment-level local patterns must be correctly generated. *Middle:* Segment retrieval accuracy (Acc@1) as a function of candidate pool size on TelecomTS-Segment. *Right:* Segment--text temporal order accuracy on TelecomTS-Segment."
- **Axes & Plotted Methods:**
  - **Plotted Methods (8):** 5 text-conditioned models (`VerbalTS`, `Text2Motion`, `Bridge`, `DiffuSETS`, `T2S`) + `Retrieval` baseline + `GT` (ground truth) + `Random` baseline. (Label- and attribute-conditioned models are excluded from RQ3.)
  - **Left panel ("Shapelet Joint Accuracy (Synth-U)"):** y-axis = `Accuracy (log)` (ticks `0.1, 0.2, 0.4, 0.7, 1`, higher is better ↑); 8 color-coded bars sorted descending with vertical error bars.
  - **Middle panel ("Retrieval Accuracy (TelecomTS)"):** x-axis = `Pool Size` (`10, 100, 500, 1000, 3200`, log-spaced); y-axis = `Acc@1` (ticks `0.00, 0.25, 0.50, 0.75`, higher is better ↑); 8 line curves.
  - **Right panel ("Temporal Order Accuracy (TelecomTS)"):** y-axis = `Mean Acc (log)` (ticks `0.1, 0.2, 0.3, 0.4, 0.5`, higher is better ↑); 8 bars sorted descending with vertical error bars.
- **Plotted Datasets (2):** `Synth-U` (left), `TelecomTS-Segment` (middle & right).
- **Key Numeric Values:**
  - *From caption/prose:* Text notes only qualitatively that on Synth-U most text-conditioned generators exceed Random and only `VerbalTS` and `DiffuSETS` beat `Retrieval`; on TelecomTS-Segment temporal order mean accuracy is near chance (`0.25`).
  - *Read from figure PDF (exact vector bar heights / line coordinates, visually verified):*
    - **Left — Synth-U Shapelet Joint Accuracy (↑):**
      - `GT`: `0.999`
      - `VerbalTS`: `0.723` (error bar `[0.690, 0.756]`)
      - `DiffuSETS`: `0.702` (error bar `[0.592, 0.813]`)
      - `Retrieval`: `0.585`
      - `Bridge`: `0.519` (error bar `[0.384, 0.654]`)
      - `Text2Motion`: `0.412` (error bar `[0.396, 0.429]`)
      - `Random`: `0.279` (error bar `[0.275, 0.284]`)
      - `T2S`: `0.208` (error bar `[0.205, 0.210]`, below Random)
    - **Middle — TelecomTS-Segment Retrieval Acc@1 (↑) at Pool Sizes `[10, 100, 500, 1000, 3200]`:**
      - `GT`: `[0.8890, 0.4915, 0.2101, 0.1329, 0.0571]`
      - `Text2Motion`: `[0.5372, 0.1289, 0.0349, 0.0177, 0.0056]` (notably >2× higher than `Retrieval` across all pool sizes)
      - `Retrieval`: `[0.2562, 0.0494, 0.0134, 0.0075, 0.0029]`
      - `DiffuSETS`: `[0.1566, 0.0185, 0.0040, 0.0021, 0.0006]`
      - `VerbalTS`: `[0.1273, 0.0138, 0.0023, 0.0014, 0.0007]`
      - `Bridge`: `[0.1020, 0.0096, 0.0021, 0.0011, 0.0002]`
      - `Random`: `[0.1000, 0.0100, 0.0020, 0.0010, 0.0003]` (exact $1/n$)
      - `T2S`: `[0.0914, 0.0088, 0.0020, 0.0012, 0.0003]`
    - **Right — TelecomTS-Segment Temporal Order Mean Accuracy (↑):**
      - `GT`: `0.533` (`[0.505, 0.562]`)
      - `Retrieval`: `0.297` (`[0.280, 0.313]`)
      - `Text2Motion`: `0.254` (`[0.246, 0.262]`)
      - `Bridge`: `0.251` (`[0.241, 0.261]`)
      - `Random`: `0.250` (exact $1/4$)
      - `DiffuSETS`: `0.250` (`[0.230, 0.269]`)
      - `T2S`: `0.249` (`[0.240, 0.259]`)
      - `VerbalTS`: `0.248` (`[0.245, 0.252]`)
- **Exact Scientific Claim (Sec. 4.3):** Fine-grained controllability does not transfer from simple synthetic signals (`Synth-U`, where `VerbalTS` and `DiffuSETS` surpass `Retrieval`) to real-world segmented telemetry (`TelecomTS-Segment`), where most generators collapse toward random retrieval as candidate pool size grows and all generators sit at chance (~0.25) on segment temporal order.

---

### Figure 5 — Compositional Generalization Analysis (`fig:compositional_generalization`, p. 8)
- **File:** `figure/retrieval_head_tail_top1_rate_all_datasets_mean.pdf`
- **Verbatim Caption:** "**Compositional generalization analysis.** *Left:* normalized retrieval accuracy for head (closest 20% to training distribution) vs. tail (farthest 20%, novel attribute combinations) test samples; points below the diagonal indicate performance degradation on out-of-distribution combinations. *Right:* accuracy gap (tail − head) for each model, where negative values reflect sensitivity to novel attribute combinations."
- **Axes & Encoding:**
  - **Left panel:** x-axis = `Nearest HD Acc_norm (%)` (ticks `20, 30, 40, 50`); y-axis = `Farthest HD Acc_norm (%)` (ticks `20, 30, 40, 50`); dashed diagonal $y=x$.
  - **Right panel:** y-axis = `Farthest - Nearest Acc_norm (%)` (ticks `-5, 0, 5, 10`); 10 color-matched vertical bars sorted from most negative to most positive.
- **Plotted Datasets:** Mean across all datasets (per file name `all_datasets_mean`; exact candidate pool size $n$ and $k$ in $d_{\text{knn}}$ are not stated in text).
- **Plotted Models (10):** `VerbalTS`, `Text2Motion`, `TimeWeaver`, `T2S`, `TEdit`, `WaveStitch`, `TTSCGAN`, `Bridge`, `DiffuSETS`, `TimeVQVAE`.
- **Key Numeric Values:**
  - *From caption/prose:* Defines head = closest 20% by $d_{\text{knn}}$, tail = farthest 20% by $d_{\text{knn}}$, $\text{Acc}_{\text{norm}} = \text{Acc}_{\text{gen}} / \text{Acc}_{\text{ref}}$; no specific per-model numbers in prose.
  - *Read from figure PDF (exact vector scatter centroids & right-panel bar heights, visually verified):*

| Model | Modality | Head `Nearest HD Acc_norm` (%) | Tail `Farthest HD Acc_norm` (%) | Gap `Tail − Head` (%) |
| :--- | :--- | :--- | :--- | :--- |
| `VerbalTS` | Text | `47.06%` | `38.12%` | `-8.94%` |
| `Text2Motion` | Text | `47.04%` | `39.63%` | `-7.42%` |
| `TimeWeaver` | Attribute | `30.47%` | `23.15%` | `-7.33%` |
| `T2S` | Text | `30.94%` | `25.53%` | `-5.40%` |
| `TEdit` | Attribute | `32.31%` | `27.02%` | `-5.29%` |
| `WaveStitch` | Attribute | `28.78%` | `23.75%` | `-5.03%` |
| `TTSCGAN` | Label | `15.38%` | `13.50%` | `-1.88%` |
| `Bridge` | Text | `37.72%` | `36.86%` | `-0.87%` |
| `DiffuSETS` | Text | `19.87%` | `22.38%` | `+2.51%` |
| `TimeVQVAE` | Label | `21.59%` | `32.66%` | `+11.07%` |

- **Exact Scientific Claim (Sec. 4.4):** (1) Most models (8 of 10) degrade from head to tail on novel attribute combinations; (2) stronger condition-adhering models (`VerbalTS`, `Text2Motion`) experience the largest absolute drops yet their tail accuracy (`~38–40%`) still exceeds the head accuracy of weaker models; (3) models with positive tail−head gaps (`TimeVQVAE`, `DiffuSETS`) have low absolute head accuracy (`~20–22%`), suggesting weak condition responsiveness rather than genuine compositional generalization.

---

### Figure 6 — Practical Utility: Drop Rate Distribution (`fig:substitutability_generated_fraction`, p. 8)
- **File:** `figure/drop_ratio_boxplot.pdf`
- **Verbatim Caption:** "Drop rate distribution across datasets and models. Lower drop rate indicates better substitutability of generated data."
- **Axes & Encoding:**
  - x-axis = `Drop Ratio (lower is better)` (ticks `0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4`); red vertical dashed reference line at `1.0` (random-guessing baseline where $\text{acc}_{\text{gen}} = \text{acc}_{\text{rand}}$).
  - y-axis = 10 models ordered top-to-bottom by **median** Drop Rate (ascending): `TEdit`, `TimeWeaver`, `DiffuSETS`, `TimeVQVAE`, `VerbalTS`, `WaveStitch`, `Text2Motion`, `Bridge`, `T2S`, `TTSCGAN`.
  - Color encoding: Blue = `Text-based`, Orange = `Attribute-based`, Green = `Label-based`.
- **Plotted Datasets (10):** The 10 dataset configurations tabulated verbatim in **Table 32** (`table_32.csv`).
- **Key Numeric Values (Exact match to Table 32 across all 10 datasets):**
  - `TEdit`: median `0.311`, range `[0.015, 1.232]` (mean `0.461`)
  - `TimeWeaver`: median `0.409`, range `[0.018, 0.879]` (mean `0.440` — lowest mean, all 10 datasets `< 1.0`)
  - `DiffuSETS`: median `0.535`, range `[0.022, 0.993]` (outliers plotted at `0.022`, `0.918`, `0.993`; mean `0.517`, all 10 `< 1.0`)
  - `TimeVQVAE`: median `0.539`, range `[0.307, 1.210]` (mean `0.626`)
  - `VerbalTS`: median `0.541`, range `[0.012, 1.303]` (mean `0.516`)
  - `WaveStitch`: median `0.596`, range `[0.005, 1.073]` (outlier at `0.005`; mean `0.623`)
  - `Text2Motion`: median `0.719`, range `[0.078, 1.383]` (mean `0.790`)
  - `Bridge`: median `0.725`, range `[0.094, 0.994]` (outlier at `0.094`; mean `0.660`, all 10 `< 1.0`)
  - `T2S`: median `0.852`, range `[0.104, 1.290]` (mean `0.783`)
  - `TTSCGAN`: median `0.903`, range `[0.157, 1.083]` (mean `0.790`)
- **Exact Scientific Claim (Sec. 4.5):** Most models beat the random baseline (`Drop Rate < 1.0`) on most datasets, confirming preservation of discriminative features, but several models exceed `1.0` on complex datasets (harming classifier training relative to random guessing), and downstream utility varies widely across datasets and cannot be reliably predicted from fidelity rankings alone.

---

### Figures 7–13 — Pipeline & Dataset Multimodal Condition Visualizations (Appendix A)

#### Figure 7 — LLM Caption Generation Pipeline (`vis:llm_cap`, p. 14)
- **File:** `figure/vis_llm_captioning.pdf`
- **Verbatim Caption:** "Overall Pipeline of LLM Caption Generation"
- **Visual Details:** Illustrates a univariate ETTm1-like time series (`Time Step 0–120`, `Value 4.0–7.7`, `[5.827..., 5.761..., ...] ∈ R^L`) → *Rounding & Structuring* into JSON (`{"value": [5.827, 5.761, ...], "length": L}`) → combined with `Prompt` → `LLM API` (Gemini logo, Gemini-2.5-flash in text) → morphological `Caption` (`"The series exhibits a general downward trend with significant volatility, marked by a prominent peak followed by a sharp trough, and several smaller, irregular fluctuations thereafter."`).
- **Scientific Claim:** Demonstrates how raw numerical sequences are rounded to 3 decimal places, serialized into JSON, and captioned by Gemini-2.5-flash without domain metadata.

#### Figure 8 — Case Visualization of AirQuality Beijing Data (`vis:airquality`, p. 18)
- **File:** `figure/vis_airquality.pdf`
- **Verbatim Caption:** "Case Visualization of Airquality Beijing Data"
- **Visual Details:** 24-hour multivariate plot (`Time Step 0–23`, `Value 0–210`, legend `PM2.5, PM10, NO2, O3, ...`) ↔ `Caption` (`"The day began with declining levels of PM2.5, PM10, NO2, and CO, while SO2 was relatively low and O3 was minimal. Throughout the morning, PM10 increased while PM2.5, SO2 and NO2 remained relatively stable......"`) ↔ 4-element `Attribute Value Vector [3, 2, 1, 3]` (`Particulate_Matter_Profile: "High and Worsening": 3`, `Ozone_Peak_Intensity: "Strong/Very High Peak": 2`, `Inverse_Relationship_Strength: "Weak Relationship": 1`, `Primary_Pollution_Event Timing: "Evening/Nighttime Peak": 3`) ↔ one-hot `Class Label`.
- **Internal Consistency Note:** (1) Shows **4** attributes matching Table 6, whereas Appendix A.2.4 prose claims *"5 attributes"*. (2) Caption explicitly names pollutant variables (`PM2.5, PM10, NO2, CO, SO2, O3`), despite Appendix A.2.1's general statement that mentioning domain semantics or variable names is not permitted.

#### Figure 9 — Case Visualization of TelecomTS Data (`vis:telecomTS`, p. 18)
- **File:** `figure/vis_telecomTS.pdf`
- **Verbatim Caption:** "Case Visualization of TelecomTS Data"
- **Visual Details:** 2-channel sequence (`Time Step 0–127`, broken y-axis: `UL_SNR` orange `19–22.5`, `RSRP` blue `-118.0` to `-117.0`) ↔ segment-structured `Caption` naming `RSRP`, `UL_SNR`, and `Segment 0..3` ↔ 8-element `Attribute Value Vector [0, 3, 5, 3, 2, 1, 2, 0]` (`rsrp_seg1..4`, `ul_snr_seg1..4`) ↔ one-hot `Class Label`.

#### Figure 10 — Case Visualization of ETTm1 Data (`vis:ettm1`, p. 18)
- **File:** `figure/vis_ettm1.pdf`
- **Verbatim Caption:** "Case Visualization of ETTm1 Data"
- **Visual Details:** Univariate sequence (`Time Step 0–120`, `Value 4.0–7.7`, same series as Fig. 7) ↔ domain-agnostic morphological `Caption` ↔ 5-element `Attribute Value Vector [2, 0, 0, 2, 1]` (`level_shift_presence: "other": 2`, `overall_trend: "downward_trend": 0`, `periodicity: "absent": 0`, `prominent_features: "peaks_and_troughs": 2`, `volatility_level: "high_volatility": 1`) ↔ one-hot `Class Label`.

#### Figure 11 — Case Visualization of Istanbul Traffic Data (`vis:instanbul`, p. 20)
- **File:** `figure/vis_istanbul.pdf`
- **Verbatim Caption:** "Case Visualization of Istanbul Traffic Data"
- **Visual Details:** Univariate step-like sequence (`Time Step 0–144`, integer-like `Value 1–8`) ↔ `Caption` (`"The overall traffic index exhibits step-like level shifts..."`) ↔ 6-element `Attribute Value Vector [2, 4, 3, 0, 3, 2]` (`extreme_points: "present": 2`, `level_shifts: "step_wise": 4`, `overall_trend: "stable": 3`, `periodicity: "absent": 0`, `volatility_change: "stable_volatility": 3`, `volatility_level: "moderate": 2`) ↔ one-hot `Class Label`.

#### Figure 12 — Case Visualization of PTB-XL Data (`vis:ptbxl`, p. 21)
- **File:** `figure/vis_ptbxl.pdf`
- **Verbatim Caption:** "Case Visualization of PTB-XL Data"
- **Visual Details:** 12-lead ECG (`Time Step 0–1000`, `Value -0.3` to `0.7`, leads `I, II, III, ...` shown) ↔ `Caption Pair`: *Morphological* (`"sinus rhythm with normal heart rate and regular intervals; QRS duration wide; QTc interval normal."`) and *Conceptual* (`"ECG from a middle-aged female with normal ECG......"`) ↔ `Attribute Value Vector Pair`: Morphological 8-vector `[7, 1, 2, 2, 1, 4, 4, 4]` (`rhythm: "SVARR": 7`, ...) and Conceptual 4-vector `[1, 1, 36, 5]` (`age_group: "middle_aged": 1`, ...) ↔ `Class Label Pair` (two one-hot vectors).
- **Internal Consistency Note:** Visually, the Morphological caption says `"sinus rhythm"` while the illustrated attribute cell shows `rhythm: "SVARR": 7` (illustrative mismatch in diagram).

#### Figure 13 — Case Visualization of Weather Data (`vis:weather`, p. 23)
- **File:** `figure/vis_weather.pdf`
- **Verbatim Caption:** "Case Visualization of Weather Data"
- **Visual Details:** Multivariate sequence (`Time Step 0–35`, `T (degC)` plotted rising from ~9 to ~37) ↔ `Caption Pair`: *Morphological* (`"Variate 0 is a generally increasing trend with moderate volatility and no clear periodicity..."`) and *Conceptual* (`"It's the early morning of a day in January......."`) ↔ `Attribute Value Vector Pair`: Morphological 10-vector `[6, 3, 6, 2, 0, 4, 4, 1, 2, 2]` (`variate_0: "trend_up": 6`, ...) and Conceptual 7-vector `[2, 0, 4, 1, 4, 1, 3]` (`humidity_level: "high": 2`, ...) ↔ `Class Label Pair`.

---

### Figures 14–23 — Qualitative Generation Quality Comparisons & Case Studies (Appendix D.1.2)

All 10 figures share the exact same layout: 10 columns corresponding to all 10 evaluated models in fixed order (`VerbalTS`, `TEdit`, `TimeWeaver`, `Text2Motion`, `WaveStitch`, `Bridge`, `DiffuSETS`, `TimeVQVAE`, `T2S`, `TTSCGAN`), and rows showing up to 3 variables (`Var 0`, or `Var 0–1`, or `Var 0–2`). Each subplot displays the `Real` reference series (blue line) vs. `Generated Median` (red line) and `Gen 25%–75%` (dark red band) / `Gen 10%–90%` (light red band) computed from **10 generated samples**.

| Fig # | PDF Page | Dataset | Variables Shown | X-axis (`Time`) Range (Visual) | Key Qualitative Visual Observations (Read from PDFs) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Figure 14** | p. 33 | `Synth-U` (`case_study/SynthU.pdf`) | 1 (`Var 0`) | `0` to `~128` (ticks `0, 50, 100`) | Confirms Synth-U length $L \approx 128$ (not explicitly stated in text). `VerbalTS`, `TEdit`, `TimeWeaver`, `Text2Motion`, `Bridge`, `DiffuSETS`, `TimeVQVAE` capture the downward drop near `t=100–128` with positive level offset; `T2S` explodes in scale (`Value` up to `~12` vs real `-2..1.5`); `TTSCGAN` is noisy around 0. |
| **Figure 15** | p. 33 | `Synth-M` (`case_study/SynthM.pdf`) | 2 (`Var 0, Var 1`) | `0` to `~128` (ticks `0, 50, 100`) | Confirms Synth-M length $L \approx 128, F=2$. `VerbalTS`, `TEdit`, `TimeWeaver`, `Text2Motion`, `TimeVQVAE` track both the downward trend (`Var 0`) and late upward jump (`Var 1` at `t≈100`); `WaveStitch` and `T2S` show wider scale excursions (`-5..5`); `TTSCGAN` stays flat near 0. |
| **Figure 16** | p. 33 | `AirQuality Beijing` (`case_study/AirQuality_Beijing.pdf`) | 3 of 6 (`Var 0, 1, 2`) | `0` to `23` (ticks `0, 10, 20`; $L=24$) | **Scaling observation:** Real blue curves in `Var 0, 1, 2` sit strictly inside `[-1, 1]` with flat floors at `-1.0` and peaks at `+1.0`, visually resembling `[-1, 1]` MinMax scaling rather than channel-wise z-score standardization claimed in Appendix B.1 (verify in Stage 2). `TEdit` (`Var 0` down to `-10`), `WaveStitch` (spikes to `+7`), and `T2S` (`-5..+5`) show out-of-range excursions; `TimeVQVAE` IS plotted here despite having `—` in 10/11 metrics of Table 24! |
| **Figure 17** | p. 33 | `TelecomTS` (`case_study/TelecomTS.pdf`) | 2 (`Var 0, Var 1`) | `0` to `127` (ticks `0, 50, 100`; $L=128$) | `Var 0` (RSRP) is discrete step-like around `-1.0`; `VerbalTS`, `TEdit`, `DiffuSETS` stay near `-1.0`, while `TimeWeaver` sits near `+1.5` and `T2S` oscillates wildly. `TEdit` `Var 1` shows an extreme 90th-percentile spike up to `~50`. |
| **Figure 18** | p. 33 | `ETTm1` (`case_study/ETTm1.pdf`) | 1 (`Var 0`) | `0` to `119` (ticks `0, 50, 100`; $L=120$) | Real sample sits smoothly near `-0.7`. `WaveStitch` tracks it closely (`-1.0..-0.5`); `T2S` outputs values around `+10..+20` (massive offset); `VerbalTS`, `TEdit`, `TimeWeaver`, `Text2Motion`, `DiffuSETS` exhibit wide quantile bands (`-2.5..+4`). |
| **Figure 19** | p. 34 | `Istanbul Traffic` (`case_study/Istanbul_Traffic.pdf`) | 1 (`Var 0`) | `0` to `143` (ticks `0, 50, 100, 150`; $L=144$) | Real sample declines smoothly in steps from `+0.4` to `-0.7`. `VerbalTS` and `Text2Motion` closely track both level and downward staircase; `TEdit`, `TimeWeaver`, `WaveStitch` capture downward slope with upward offset; `TimeVQVAE` is spiky; `T2S` oscillates between `-5` and `+3`. |
| **Figure 20** | p. 34 | `PTB-XL Conceptual` (`case_study/PTBXL_Conceptual.pdf`) | 3 of 12 (`Var 0, 1, 2`) | `0` to `999` (ticks `0, 500, 1000`; $L=1000$) | Real ECG has sharp periodic QRS complexes across 1000 steps; **none** of the 10 models' median/quantile bands align with the phase-locked sharp QRS spikes (`Text2Motion` and `TimeVQVAE` medians collapse almost flat at `0`; `WaveStitch` shows extreme scale spikes up to `±50`; `T2S` drifts downward to `-10`). |
| **Figure 21** | p. 34 | `PTB-XL Morphological` (`case_study/PTBXL_Morphological.pdf`) | 3 of 12 (`Var 0, 1, 2`) | `0` to `999` (ticks `0, 500, 1000`; $L=1000$) | Same ground-truth ECG sample as Fig. 20; again median curves miss phase-locked sharp QRS spikes; `DiffuSETS` shows very wide negative/positive quantile bands (`-20..+20`), `WaveStitch` spikes to `±50`, `Text2Motion`/`TimeVQVAE` collapse flat at `0`. |
| **Figure 22** | p. 34 | `WEATHER Conceptual` (`case_study/WEATHER_Conceptual.pdf`) | 3 of 10 (`Var 0, 1, 2`) | `0` to `35` (ticks `0, 10, 20, 30`; $L=36$) | `Var 0` (rising temperature) is tightly tracked by `VerbalTS`, `TEdit`, `Text2Motion`; `Var 1` (small scale `~0.00–0.025`) is tracked by `VerbalTS`, `TimeWeaver`, `Text2Motion`, while `TEdit` has a spike to `~2.5`, `DiffuSETS` to `-5`, and `WaveStitch` `Var 2` to `+20`. |
| **Figure 23** | p. 35 | `WEATHER Morphological` (`case_study/WEATHER_Morphological.pdf`) | 3 of 10 (`Var 0, 1, 2`) | `0` to `35` (ticks `0, 10, 20, 30`; $L=36$) | Same real Weather sample as Fig. 22; visually confirms RQ2 finding — under morphological conditioning, `TEdit`, `TimeWeaver`, `Bridge`, `TimeVQVAE`, `TTSCGAN` lose the clear upward slope on `Var 0` (collapsing flat/wider bands), and `T2S` diverges dramatically (`Var 0` to `+20`, `Var 1` `±25`, `Var 2` `-100`), whereas `VerbalTS` and `Text2Motion` partially retain the upward trend. |

---

### Figure 24 — Morphological vs. Conceptual Conditioning: Rank Stability (`fig:rq2_rank_scatter`, p. 35)
- **File:** `figure/rq2_rank_scatter_morphological_vs_conceptual.pdf`
- **Verbatim Caption:** "**Morphological vs. conceptual conditioning: rank stability.** Each point is a model with ranks computed separately under morphological (x-axis) and conceptual (y-axis) conditions (lower is better). Points near the diagonal indicate stable rankings across condition types, while off-diagonal points indicate sensitivity to condition semantics."
- **Axes & Encoding:**
  - 4 scatter panels: `PTB-XL DTW`, `PTB-XL CRPS`, `Weather DTW`, `Weather CRPS`.
  - x-axis = `Morphological Rank (1 = Best)` (`1..11`); y-axis = `Conceptual Rank (1 = Best)` (`1..11`).
  - Shading: light blue lower-right triangle = `Better at Conceptual`; light beige upper-left triangle = `Better at Morphological`; dashed line = `Equal performance`.
- **Plotted Methods (11):** 10 generative models + `retrieval` baseline (`bridge`, `diffusets`, `retrieval`, `t2s`, `tedit`, `text2motion`, `timevqvae`, `timeweaver`, `ttscgan`, `verbalts`, `wavestitch`).
- **Key Numeric Values (Exact integer `(Morphological Rank, Conceptual Rank)` pairs verified visually against Figure 24 AND exact-matched to Figure 3 bar heights):**

| Method | PTB-XL DTW `(Morph, Conc)` | PTB-XL CRPS `(Morph, Conc)` | Weather DTW `(Morph, Conc)` | Weather CRPS `(Morph, Conc)` |
| :--- | :---: | :---: | :---: | :---: |
| `bridge` | `(1, 2)` | `(2, 2)` | `(3, 3)` | `(5, 5)` |
| `diffusets` | `(2, 3)` | `(1, 1)` | `(11, 11)` | `(10, 10)` |
| `retrieval` | `(8, 9)` | `(9, 10)` | `(4, 2)` | `(9, 7)` |
| `t2s` | `(9, 8)` | `(8, 7)` | `(9, 9)` | `(11, 11)` |
| `tedit` | `(5, 5)` | `(5, 6)` | `(8, 4)` | `(2, 1)` |
| `text2motion` | `(6, 6)` | `(7, 8)` | `(1, 1)` | `(1, 2)` |
| `timevqvae` | `(3, 4)` | `(3, 4)` | `(5, 6)` | `(6, 8)` |
| `timeweaver` | `(10, 10)` | `(10, 9)` | `(6, 7)` | `(4, 4)` |
| `ttscgan` | `(4, 7)` | `(4, 5)` | `(2, 8)` | `(7, 9)` |
| `verbalts` | `(7, 1)` | `(6, 3)` | `(7, 5)` | `(3, 3)` |
| `wavestitch` | `(11, 11)` | `(11, 11)` | `(10, 10)` | `(8, 6)` |

- **Exact Scientific Claim (App. D.2):** Model rankings shift dramatically when switching between morphological and conceptual descriptions (e.g., `verbalts` jumps from Morphological rank #7 to Conceptual rank #1 on PTB-XL DTW, while `ttscgan` shifts from Morphological rank #2 to Conceptual rank #8 on Weather DTW, and `tedit` shifts from Morphological rank #8 to Conceptual rank #4 on Weather DTW). Single-abstraction evaluations do not generalize across semantic abstraction levels.

---

### Figure 25 — Temporal Order Confusion Matrices on TelecomTS-Segment (`fig:temporal_confusion`, p. 35)
- **File:** `figure/confusion_row.pdf`
- **Verbatim Caption:** "**Temporal order confusion matrices on TelecomTS-Segment.** Rows denote generated segments (TS *i*) and columns denote within-series captions (Text *j*); diagonal dominance indicates correct segment--text alignment."
- **Axes & Plotted Methods (7 panels):** `Bridge`, `DiffuSETS`, `T2S`, `Text2Motion`, `VerbalTS`, `Retrieval`, `gt`. Each panel is a 4×4 row-normalized matrix with rows `TS 0, TS 1, TS 2, TS 3` and columns `Text 0, Text 1, Text 2, Text 3` (colorbar `0.15–0.57`).
- **Plotted Dataset:** `TelecomTS-Segment`.
- **Key Numeric Values (Exact matrix entries printed inside every cell of Figure 25 PDF):**
  - **`Bridge`** (diag mean `0.250`):
    - `TS 0`: `[0.25, 0.24, 0.24, 0.27]`
    - `TS 1`: `[0.25, 0.24, 0.24, 0.27]`
    - `TS 2`: `[0.25, 0.24, 0.24, 0.27]`
    - `TS 3`: `[0.25, 0.24, 0.25, 0.27]`
  - **`DiffuSETS`** (diag mean `0.250`):
    - `TS 0`: `[0.23, 0.25, 0.25, 0.27]`
    - `TS 1`: `[0.25, 0.25, 0.23, 0.27]`
    - `TS 2`: `[0.24, 0.25, 0.24, 0.27]`
    - `TS 3`: `[0.24, 0.24, 0.23, 0.28]`
  - **`T2S`** (diag mean `0.250`):
    - `TS 0`: `[0.24, 0.25, 0.25, 0.26]`
    - `TS 1`: `[0.24, 0.24, 0.26, 0.25]`
    - `TS 2`: `[0.25, 0.25, 0.26, 0.25]`
    - `TS 3`: `[0.23, 0.26, 0.25, 0.26]`
  - **`Text2Motion`** (diag mean `0.255`):
    - `TS 0`: `[0.26, 0.25, 0.25, 0.24]`
    - `TS 1`: `[0.25, 0.26, 0.24, 0.24]`
    - `TS 2`: `[0.24, 0.27, 0.25, 0.24]`
    - `TS 3`: `[0.24, 0.25, 0.26, 0.25]`
  - **`VerbalTS`** (diag mean `0.248`):
    - `TS 0`: `[0.25, 0.26, 0.24, 0.26]`
    - `TS 1`: `[0.25, 0.25, 0.24, 0.25]`
    - `TS 2`: `[0.24, 0.26, 0.24, 0.26]`
    - `TS 3`: `[0.25, 0.25, 0.25, 0.25]`
  - **`Retrieval`** (diag mean `0.298`):
    - `TS 0`: `[0.31, 0.25, 0.22, 0.23]`
    - `TS 1`: `[0.25, 0.28, 0.24, 0.23]`
    - `TS 2`: `[0.22, 0.25, 0.28, 0.26]`
    - `TS 3`: `[0.21, 0.23, 0.24, 0.32]`
  - **`gt`** (diag mean `0.533`):
    - `TS 0`: `[0.57, 0.16, 0.13, 0.13]`
    - `TS 1`: `[0.17, 0.54, 0.16, 0.13]`
    - `TS 2`: `[0.16, 0.17, 0.52, 0.14]`
    - `TS 3`: `[0.18, 0.16, 0.16, 0.50]`
- **Exact Scientific Claim (App. D.3.2):** All five text-conditioned generative models produce nearly uniform confusion matrices (`~0.25` in every cell), completely failing to bind segment-level textual descriptions to their correct temporal positions (`TS 0..3`), whereas `gt` (`0.50–0.57` diagonal) and even naive `Retrieval` (`0.28–0.32` diagonal) exhibit clear diagonal dominance—proving that segment-position alignment is learnable in principle but missed by current generators.
