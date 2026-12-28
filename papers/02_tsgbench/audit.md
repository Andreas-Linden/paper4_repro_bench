# Paper Audit: `02_tsgbench` — TSGBench: Time Series Generation Benchmark

> **Audit Stage Completed:** Stage 1 (Paper-Only Extraction — strict Paper-First, Repo-Second epistemic boundary; zero repository or web inspection performed).
> **Primary Local Sources Inspected:** `arxiv_meta.xml`, `2309.03755v2.pdf`, `tex_src/arxiv.tex`, `tex_src/01_title.tex`–`09_conclusions.tex`, `tex_src/tables/{notations,methods,datasets,robustness}.tex`, `tex_src/arxiv.bbl`, and all 16 figure assets in `tex_src/figures/`.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance (Paper-Claimed)

* **Exact Title:** `TSGBench: Time Series Generation Benchmark`
* **Full Author List & Affiliations (`01_title.tex`):**
  1. **Yihao Ang** (ORCID `0009-0009-1564-4937`) — National University of Singapore; NUS Research Institute in Chongqing (`yihao_ang@comp.nus.edu.sg`)
  2. **Qiang Huang*** *(corresponding author)* (ORCID `0000-0003-1120-4685`) — National University of Singapore (`huangq@comp.nus.edu.sg`)
  3. **Yifan Bao** (ORCID `0009-0000-9672-0747`) — National University of Singapore (`yifan_bao@comp.nus.edu.sg`)
  4. **Anthony K. H. Tung** (ORCID `0000-0001-7300-6196`) — National University of Singapore (`atung@comp.nus.edu.sg`)
  5. **Zhiyong Huang** (ORCID `0000-0002-1931-7775`) — National University of Singapore; NUS Research Institute in Chongqing (`huangzy@comp.nus.edu.sg`)
* **arXiv Identifier & Version:** `arXiv:2309.03755v2`
  * Primary category: `cs.LG` (secondary categories: `cs.AI`, `cs.DB`)
  * `v1` published: `2023-09-07T14:51:42Z`
  * `v2` updated: `2023-12-07T13:42:53Z` (stamped `arXiv:2309.03755v2 [cs.LG] 7 Dec 2023` on PDF p. 1)
* **Venue & Publication Status (Paper-Claimed):**
  * `arxiv_meta.xml` `<arxiv:comment>`: `"Accepted and to appear in VLDB 2024"`
  * PVLDB Reference Block (`arxiv.tex` lines 92–97, 118–128; PDF p. 1): `Proceedings of the VLDB Endowment, Vol. 17, No. 3, ISSN 2150-8097` (`PVLDB, 17(3): XXX - XXX, 2023`, placeholder `doi:XX.XX/XXX.XX`).
  * Paper License (PDF p. 1 footnote): Creative Commons BY-NC-ND 4.0 International License (copyright held by authors; publication rights licensed to VLDB Endowment).
* **Paper-Claimed Code & Artifact Availability URL (Unverified in Stage 1):**
  * PVLDB Artifact Availability block (`arxiv.tex` line 102, PDF p. 1): `https://github.com/YihaoAng/TSGBench/` (*"The source code, data, and other artifacts have been made available at https://github.com/YihaoAng/TSGBench/."*)
* **Funding Acknowledgments (`09_conclusions.tex`):** National Research Foundation, Singapore (Strategic Capability Research Centres Funding Initiative) and Ministry of Education, Singapore (MOE AcRF TIER 3 Grant `MOE-MOET32022-0001`).
* **BibTeX File:** [citation.bib](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/02_tsgbench/citation.bib)

---

### 1.2 Benchmark & Paradigm Summary

* **Paper Type & Mission:** TSGBench is a **benchmark and evaluation framework** (not a newly proposed generative architecture) designed to address three stated limitations in Time Series Generation (TSG):
  * **L1:** Siloed baseline comparisons within the same generative model family and task-specific generators.
  * **L2:** Reliance on private or overly simple synthetic datasets and inconsistent preprocessing (e.g., arbitrary 24-step windows, normalization before vs. after windowing).
  * **L3:** Ambiguous, partial, or unstable evaluation measures (especially randomness and architecture sensitivity in post-hoc TSTR Discriminative/Predictive Scores).
* **Three Core Modules (Figure 3, §4):**
  1. **Curated Public Real-World Datasets & Standardized Preprocessing (§4.1):** 10 datasets (`D1–D10`) across 6 domains with standardized windowing, shuffling, 9:1 train/test splitting, and `[0, 1]` normalization.
  2. **Evaluation Measure Suite (§4.2):** 12 measures (`M1–M12`) across 5 dimensions: Model-based (`DS`, `PS`, `C-FID`), Feature-based (`MDD`, `ACD`, `SD`, `KD`), Distance-based (`ED`, `DTW`), Training Efficiency (`Training Time`), and Visualization (`t-SNE`, `Distribution Plot`).
  3. **Domain Adaptation (DA) Generalization Test (§4.3):** Unsupervised domain-shift benchmark across 3 multi-domain datasets (`HAPT`, `Air`, `Boiler`) and 3 training regimes (`Single DA`, `Cross DA`, `Reference DA`).
* **Data Type & Modality Scope (Continuous-Only vs. Mixed-Type):**
  * **Strictly continuous / real-valued multivariate time series** (`T = (s_1, ..., s_N)^T` with length `L`, windowed into tensors of shape `(R, l, N)`).
  * **Explicit exclusions (§2.2):** *"we consider purely time series as the input. Thus, edge cases, such as those involving the input of a missing data-position matrix or the causality determined by causal graphs, are not incorporated."* Static tabular attributes, discrete/categorical columns, multi-table relational keys, and irregular-timestamp missingness masks are **outside TSGBench's scope**.
* **Sequence Length & Conditioning Contract:**
  * Unconditional fixed-length window generation (except AEC-GAN, which internally splits each window `l` into a context prefix `l_c` and generated suffix `l_q = l - l_c`).
  * Evaluated sequence lengths span **6 window lengths**: `l ∈ {14, 24, 125, 128, 168, 192}` (chosen via autocorrelation functions so each window covers at least one period, plus standard `l=24` and long `l=125` variants for Stock and Energy).
  * Dimensions span `N ∈ {6, 8, 11, 14, 20, 28}`.
* **Taxonomy of TSG Models (§3, Figure 2, Table 2):**
  * Surveys **31 TSG methods (2016–2023)** organized around three foundational generative paradigms—**GANs** (20 methods), **VAEs** (3 methods), and **Flow / ODE / Mixed / SGM models** (8 methods: 2 ODE+RNN, 2 ODE+GAN, 1 ODE+VAE, 2 Flow, 1 SGM)—and evaluates **10 general-purpose representative methods (`A1–A10`)** with publicly available code:

| ID | Method | Reference | Taxonomy Category | Backbone Model (Table 2) | Specialty (Table 2) | Paper-Claimed Hyperparameters (§5) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A1** | **RGAN** | Esteban et al., 2017 [20] | Pure GAN | GAN (RNN/LSTM) | General (w/ Medical) TS | Hidden units = `4n` (sic; `4N` / `4*dim`) |
| **A2** | **TimeGAN** | Yoon et al., NeurIPS 2019 [87] | Pure GAN | GAN (3-layer GRU + Embedder/Recovery/Supervisor) | General TS | Suggested settings from [87]; 3-layer GRUs |
| **A3** | **RTSGAN** | Pei et al., ICDM 2021 [66] | Pure GAN | GAN + Autoencoder | General (w/ Incomplete) TS | Complete-series generation mode [66]; `β_1 = 0.9`, `β_2 = 0.999` |
| **A4** | **COSCI-GAN** | Seyfi et al., NeurIPS 2022 [74] | Pure GAN | GAN (channel-coordinated + central discriminator) | General TS | `γ = 5`; MLP-based central discriminator; other defaults from [74] |
| **A5** | **AEC-GAN** | Wang et al., AAAI 2023 [81] | Pure GAN | GAN (autoregressive + adversarial error correction) | Long TS | Context length `l_c=4` if `l=16` *(typo? DLG has l=14)*, `l_c=85` if `l=24` *(impossible typo: l_c > l!)*, `l_c=25` if `l=125`, `l_c=28` if `l=128`, `l_c=56` if `l=168`, `l_c=64` if `l=192`; `l_q = l - l_c` |
| **A6** | **TimeVAE** | Desai et al., 2021 [15] | Pure VAE | VAE (Conv + trend/seasonality decomposition) | General TS | Latent dim = `8`; hidden layer sizes = `50, 100, 200` |
| **A7** | **TimeVQVAE** | Lee et al., AISTATS 2023 [48] | Pure VAE | VQ-VAE + STFT (LF/HF + bidirectional prior) | General TS | Defaults from [48]; `n_fft = 8`; `max_epochs ∈ {2000, 10000}` for the two training stages |
| **A8** | **Fourier Flow** | Alaa et al., ICLR 2021 [2] | Mixed-Type (Flow) | Flow + DFT spectral filters | General TS | Adapted for `N > 1` by applying DFT to each dimension [2]; hidden size = `50`; `num_flows = 3` for Stock & Stock Long, `5` for others |
| **A9** | **GT-GAN** | Jeon et al., NeurIPS 2022 [38] | Mixed-Type (ODE + GAN) | CTFP generator + GRU-ODE discriminator | General (w/ Irregular) TS | Regular TS setting [38]; `P_MLE = 2`; `atol=0.001, rtol=0.01` for Energy & Energy Long, `atol=0.01, rtol=0.001` for others |
| **A10** | **LS4** | Zhou et al., ICML 2023 [89] | Mixed-Type (ODE + VAE) | Deep Latent State Space Model + VAE | General (w/ Forecasting) TS | Latent dim = `5`; batch size = `512` for Air & Boiler, `1024` for others |

* **Notable Coverage Gaps in TSGBench's Method Set:**
  * **Zero diffusion, score-based, flow-matching, or Schrödinger-bridge models** are evaluated (although `TSGM [52]`—Lim et al., 2023—is listed in Table 2 and Figure 4 as `SGM`, it is NOT among `A1–A10`).
  * **No hyperparameter tuning (§2.2, §6.1):** Authors intentionally keep hyperparameters fixed across datasets without per-dataset tuning for fairness and compute constraints.
  * **Parameter counts & NFEs:** Not reported anywhere in the paper for any of `A1–A10`.

---

### 1.3 Complete Inventory of Tables & Figures

#### Paper Tables (4 Rendered Tables — All Extracted Verbatim)
1. **Table 1** (`tables/notations.tex`, p. 3): *List of frequently used notations* (7 notation rows) $\rightarrow$ [table_1.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/02_tsgbench/tables_paper/table_1.csv)
2. **Table 2** (`tables/methods.tex`, p. 4): *Summary of popular TSG methods with their backbone models and specialties (TS: Time Series)* (31 methods spanning 2016–2023) $\rightarrow$ [table_2.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/02_tsgbench/tables_paper/table_2.csv) *(Note: `tables/methods.tex` also contains a commented-out earlier table draft at lines 51–99 that is not rendered in the PDF.)*
3. **Table 3** (`tables/datasets.tex`, p. 5): *The statistics of the ten datasets* (`D1–D10`: `R`, `l`, `N`, `Domain`) $\rightarrow$ [table_3.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/02_tsgbench/tables_paper/table_3.csv)
4. **Table 4** (`tables/robustness.tex`, p. 12): *Robustness test on ten evaluation measures* (synthetic sine-wave Identical vs. Random Sampling at `l=24` and `l=125` across `DS, PS, PS (entire), C-FID, MDD, ACD, SD, KD, ED, DTW`) $\rightarrow$ [table_4.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/02_tsgbench/tables_paper/table_4.csv)

*(Confirmed via full-source inspection and grep: zero inline tables exist outside these 4 files. Notably, TSGBench reports its main 10×10×10 benchmarking results and Domain Adaptation results exclusively as vector PDF bar charts, not tables.)*

#### Paper Figures (8 Numbered Figures across 16 Asset Files — All Documented)
All figures—including axes, plotted models/datasets, text/caption claims, visually read observations, and vector-extracted numerical summaries strictly distinguished from text claims—are documented in [figures_paper.md](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/02_tsgbench/figures_paper.md):
1. **Figure 1** (`rank_all_new_changefont.pdf`, p. 2): Dual radar charts of method average rankings across 10 evaluation measures (left) and 10 datasets (right).
2. **Figure 2** (`generation-gan.drawio.pdf`, `generation-vae.drawio.pdf`, `generation-flow.drawio.pdf`, p. 4): Schematic diagrams of GAN, VAE, and Flow-based generative models.
3. **Figure 3** (`generation-benchmark-3.drawio.pdf`, p. 6): Overall TSGBench system architecture (Data Preprocessing, TSG & DA Generalization Test, 12 Evaluation Measures).
4. **Figure 4** (`eval_heatmap.pdf`, p. 6): 31-method × 8-measure literature adoption heatmap.
5. **Figure 5** (`model_based_score_long.pdf`, `feature_based_score_long.pdf`, `distance_based_score_long_new.pdf`, `time_new_long.pdf`, p. 9): Main quantitative TSG benchmark across 10 methods × 10 datasets × 10 measures (`DS`, `PS`, `C-FID`, `MDD`, `ACD`, `SD`, `KD`, `ED`, `DTW`, `Training Time`).
6. **Figure 6** (`visualization_tsne_with_dist_with_label_changefont_NEW.png`, p. 10): 10×10 qualitative visualization matrix pairing 2D t-SNE scatter plots with 1D Distribution Plots (`blue = T^{tr}`, `orange = T^{gen}`).
7. **Figure 7** (`da_legend.pdf`, `da_hapt_new_changefont.pdf`, `da_air_new_changefont.pdf`, `da_boiler_new_changefont.pdf`, p. 11): Domain Adaptation generalization test across 5 models (`TimeGAN`, `RTSGAN`, `COSCI-GAN`, `TimeVAE`, `LS4`), 3 datasets (`HAPT`, `Air`, `Boiler`), 3 DA regimes (`Single DA`, `Cross DA`, `Reference DA`), and 9 metrics.
8. **Figure 8** (`critical_difference_diagram_new.pdf`, p. 12): Critical Difference (CD) diagram (Friedman + Conover's test) showing exact average ranks (`TimeVQVAE [3.73]` through `RGAN [8.87]`) and statistical equivalence cliques.

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### A. Datasets & Raw Sources (`tables/datasets.tex`, §4.1, §4.3, `arxiv.bbl`)

| ID | Dataset | Raw Source & Cited Provenance | Domain | Table 3 `R` | `l` | `N` | Time Span / Sampling / Notes Claimed in Paper |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **D1** | **DLG** (Dodgers Loop Game) | Hutchins (2006), UCI ML Repo, `DOI: 10.24432/C51P50` [32] | Traffic | `246` | `14` | `20` | Loop sensor data from Glendale on-ramp for 101 North freeway in Los Angeles. Sampling interval & reshaping into `N=20` not stated in paper text. |
| **D2** | **Stock** | Cited via TimeGAN (Yoon et al., 2019) [87] | Financial | `3,294` | `24` | `6` | Daily historical Google stock data (2004–2019): Volume, High, Low, Open, Close, Adj Close. |
| **D3** | **Stock Long** | Same as D2 [87] | Financial | `3,204` | `125` | `6` | Identical to Stock but segmented with `l=125`. |
| **D4** | **Exchange** | Lai et al. (SIGIR 2018) [46] | Financial | `6,715` | `125` | `8` | Daily exchange rates of 8 countries (Australia, Britain, Canada, Switzerland, China, Japan, New Zealand, Singapore), 1990–2016. |
| **D5** | **Energy** | Candanedo (2017), UCI Appliances Energy Prediction, `DOI: 10.24432/C5VC8G` [9] | Appliances | `17,739` | `24` | `28` | Appliance energy use in a low-energy building. Sampling interval (not stated in text) and feature selection (`N=28` out of UCI columns) not detailed. |
| **D6** | **Energy Long** | Same as D5 [9] | Appliances | `17,649` | `125` | `28` | Identical to Energy but segmented with `l=125`. |
| **D7** | **EEG** | Roesler (2013), UCI EEG Eye State, `DOI: 10.24432/C57G7J` [72] | Medical | `13,366` | `128` | `14` | Emotiv EEG Neuroheadset measurements (14 channels). Sampling interval / outlier removal not stated in paper text. |
| **D8** | **HAPT** | Reyes-Ortiz et al. (2012), UCI Human Activity Recognition Using Smartphones, `DOI: 10.24432/C54S4K` [71] | Medical | `1,514` | `128` | `6` | 30 subjects performing daily activities via waist-mounted smartphones with inertial sensors (`N=6` sensor channels). For DA (§4.3): restricted to `'walking'`; Source = `User 14`; Targets = `Users 0, 23, 18, 52, 20`. *(Paper-internal anomaly: UCI HAR/HAPT has 30 subjects, yet `User 52` is listed — likely recording/experiment ID; verify in Stage 2.)* |
| **D9** | **Air** | Zheng et al. (KDD 2015) [88] | Sensor | `7,731` | `168` | `6` | Air quality, meteorological, and weather forecast data from 4 Chinese cities (Beijing, Tianjin, Guangzhou, Shenzhen), `2014/05/01`–`2015/04/30`. For DA (§4.3): Source = Tianjin (`TJ`); Targets = Beijing (`BJ`), Guangzhou (`GZ`), Shenzhen (`SZ`). Which single city/subset yields `R=7,731` in main Table 3 is not specified in paper text. |
| **D10** | **Boiler** | Cai et al. (AAAI 2021, SASA) [7] | Industrial | `80,935` | `192` | `11` | Sensor data from 3 boilers, `2014/03/24`–`2016/11/30`. For DA (§4.3): Source = `Boiler 1`; Targets = `Boiler 2`, `Boiler 3`. Which boiler/subset yields `R=80,935` in main Table 3 is not specified in paper text. |

* **Missing Values & Raw Cleaning:** Missingness rates, imputation rules, and outlier filtering are **not described** for any of D1–D10 (the paper only mentions in §1.1 that MIMIC-III and PhysioNet 2012 require meticulous cleaning for missing values/anomalies and excludes them).
* **Critical Paper-Internal Arithmetic Clue on Table 3's `R`:**
  * Table 1 and §4.1 define `R = L - l + 1` as the total number of stride-1 sub-matrices.
  * However, comparing short vs. long pairs in Table 3 reveals a contradiction with `R = L - l + 1`:
    * `Stock` (`l=24`, `R=3,294`) vs. `Stock Long` (`l=125`, `R=3,204`): `Δl = 101`, yet `ΔR = 90` (not `101`!).
    * `Energy` (`l=24`, `R=17,739`) vs. `Energy Long` (`l=125`, `R=17,649`): `Δl = 101`, yet `ΔR = 90` (not `101`!).
    * Notice `90 / 101 ≈ 0.891 ≈ 0.9` — matching the paper's stated **9:1 train/test ratio** (`floor(0.9 × (L - l))` gives `3,294` & `3,204` for `L = 3,685` and `17,739` & `17,649` for `L = 19,735`!). Thus, **Table 3's `R` almost certainly reports the 90% training-split window count rather than the total pre-split window count `L - l + 1`**. *(Flagged for mandatory Stage 2 verification.)*

#### B. Data Preprocessing Pipeline (Paper Text, §4.1)
The paper specifies the following 5-step pipeline in exact sequential order (`06_benchmark.tex`, lines 64–73):
1. **Sliding-Window Segmentation:** Segment raw time series `T` of shape `(L, N)` into `R = L - l + 1` overlapping sub-matrices `{T_r}` using sequence length `l` and **stride = 1**, following TimeGAN [87] and TimeGCI [35].
2. **Sequence Length Selection:** Determine `l` using **autocorrelation functions (ACF)** [65] so each `T_r` encompasses at least one time-series period (except Stock `l=24` and Energy `l=24`, retained for comparability with prior literature alongside `l=125` long variants).
3. **Shuffling:** Shuffle the windowed sub-matrices to approximate an i.i.d. sample distribution [87].
4. **Train/Test Split:** Divide the shuffled windows into training (`T_s^{tr}`) and testing (`T_s^{te}`) sets in a **9:1 ratio**.
5. **Normalization:** Normalize the dataset to the range **`[0, 1]`** (MinMax-style scaling) for numerical stability and efficiency, producing final tensor shape `(R, l, N)`.
   * **Unstated Preprocessing Details (Flagged for Stage 2):**
     * Whether `[0, 1]` scaling parameters (`min`, `max`) are fit on the **entire raw series before windowing/splitting** (leakage risk), on **`T_s^{tr}` only**, or **per-channel vs. per-window vs. global**. (Ironically, §1.1 explicitly criticizes normalizing before vs. after windowing as a source of discrepancies, yet §4.1 lists normalization *after* windowing/splitting without specifying fit scope!)
     * Whether TimeGAN's notorious chronological row reversal on Stock (`[::-1]`) is preserved or removed.
     * Exact random seed used for shuffling and 9:1 splitting.
     * Whether any post-processing or clamping to `[0, 1]` is applied to synthetic outputs `T^{gen}` before evaluation.

#### C. Split Topology & Authors' Exact Motivation

TSGBench uses **two distinct split topologies** across its two experimental tracks:

1. **Main Benchmarking Track (10 Datasets `D1–D10`, Figures 5, 6, 1, 8):**
   * **Split Topology Classification:** **`NO_HOLDOUT_POPULATION` (specifically: `OVERLAPPING_WINDOW_RANDOM_SPLIT`, a leaky overlapping-window variant of `NO_HOLDOUT_POPULATION`)**.
   * **Exact Mechanics Claimed (§4.1):** Stride-1 overlapping windows of length `l` are extracted from the full series `T`, **shuffled across time**, and then randomly partitioned **9:1** into `T_s^{tr}` and `T_s^{te}`.
   * **Authors' Exact Motivation (Verbatim & Paraphrased from §4.1):**
     * Windowing + shuffling: *"To generate time series in a brief span while preserving meaningful structures, we first follow [35, 87] and segment the long time series T into shorter sub-matrices... The time series is then shuffled to approximate an i.i.d. sample distribution [87]."*
     * 9:1 split: *"To assess the generalization capability of TSG methods, we divide the data into training and testing sets in a 9:1 ratio, allocating a larger portion for training and evaluation as is common in TSG methodology."*
   * **Critical Methodological Ambiguities in the Paper Text:**
     1. **Temporal overlap leakage:** Because stride-1 windowing and shuffling occur *before* the 9:1 split, almost every window in `T_s^{te}` shares up to `(l-1)/l` (92.9% for `l=14` up to 99.5% for `l=192`) of its exact timestamps with neighboring windows in `T_s^{tr}`. Thus, `T_s^{te}` is **not** a temporally disjoint holdout.
     2. **Reference-set inconsistency (`T^{tr}` vs. `T^{te}`):** Despite defining a 9:1 split, the paper's equations and figures repeatedly reference **`T^{tr}`** (training data) rather than `T^{te}` as the real reference set during evaluation:
        * Figure 3 visually aligns `T_s^{gen}` directly under `T_s^{tr}` (not `T_s^{te}`).
        * Equations (1) and (2) (SD and KD) explicitly compare `T_s^{gen}` against `T_s^{tr}`.
        * M11 (ED) explicitly compares `s^{gen}` against `s^{tr}`.
        * Figure 6 caption explicitly states `(blue as T^{tr}, orange as T^{gen})`.
        * Meanwhile, DS and PS state they test on *"a test set"* / *"the original dataset"*. *(Exact real set used by each metric must be audited in Stage 2.)*

2. **Generalization Test Track — Domain Adaptation (3 Multi-Domain Datasets: HAPT, Air, Boiler; Figure 7):**
   * **Split Topology Classification:** **`ENTITY_HOLDOUT` / `DOMAIN_HOLDOUT`** (disjoint user / city / industrial machine domains) across three regimes:
     * **Single DA (Def. 4.1):** Train `G` solely on source domain `T_s^{tr}` $\rightarrow$ generate `T_t^{gen}` $\rightarrow$ evaluate against target ground truth `T_t^{gt}` (zero-shot domain transfer).
     * **Cross DA (Def. 4.2):** Train `G` on source domain `T_s^{tr}` combined with a small target-domain historical subset `T_t^{his}` $\rightarrow$ generate `T_t^{gen}` $\rightarrow$ evaluate against `T_t^{gt}` (few-shot multi-domain adaptation).
     * **Reference DA (Def. 4.3):** Train `G` solely on the small target-domain historical subset `T_t^{his}` $\rightarrow$ generate `T_t^{gen}` $\rightarrow$ evaluate against `T_t^{gt}` (target-only low-data baseline).
   * **Authors' Exact Motivation (§4.3):** Real-world deployments (e.g., a newly installed factory boiler, new patient/user, or new city sensor) suffer from domain shift and limited initial target data; because TSG methods are data-hungry and expensive to train, benchmarking zero-shot (`Single DA`) vs. few-shot combined (`Cross DA`) vs. target-only (`Reference DA`) tests whether a generator can adapt to scarce target data without treating `T_t^{his}` as noise.
   * **Unstated Split Details (Flagged for Stage 2):** Exact proportion/sample count of `T_t^{his}` vs. `T_t^{gt}` is **never stated** in the paper text, nor whether `T_t^{his}` is chronologically separated from `T_t^{gt}` or randomly split from overlapping windows.

#### D. Evaluation Protocol (Paper Text, §4.2, §5, §6.3, §6.4)

* **Direction of All Quantitative Measures (§5):** *"The lower value means the better performance."* ($\downarrow$ for all 10 numeric measures `M1–M8`, `M11–M12`).
* **Repeats & Seeds (§5):** *"For all evaluation measures, we repeat them five times and report their average results."* (Notice: error bars appear in Figure 5 and Figure 7 **only** on `DS`, `PS`, and `C-FID`, and `±SD` appears in Table 4 **only** on `DS`, `PS`, `PS (entire)`, and `C-FID`, while feature-based and distance-based metrics are deterministic given a single synthetic bank—implying **1 generative model training run / 1 synthetic bank**, with 5 post-hoc evaluator repeats! Must verify in Stage 2 whether generators are trained once or 5 times.)
* **Hardware Environment (§5):** Intel Xeon Gold 6342 CPU @ 2.80 GHz, 64 GB RAM, single NVIDIA GeForce RTX 3090 GPU.

| ID | Category | Metric Name | Direction | Exact Architecture / Formula Claimed in Paper | Unstated / Ambiguous Details for Stage 2 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **M1** | Model-based | **Discriminative Score (DS)** [87] | ↓ | Post-hoc **2-layer LSTM** classifier (§5) trained to distinguish real (`real`) vs. generated (`synthetic`) sequences under TSTR; classification error on held-out test set (bounded in `[0, 0.5]`, i.e., `|0.5 - acc|`). Repeated 5 times. | Hidden size, epochs, batch size, lr, optimizer, internal train/test split ratio of discriminator, and whether real set is `T^{tr}` or `T^{te}`. |
| **M2** | Model-based | **Predictive Score (PS)** [87] | ↓ | Post-hoc **2-layer LSTM** predictor (§5) trained on synthetic data (`T^{gen}`), evaluated by **MAE** on real data. Two variants discussed: next-step prediction of remaining features (`PS`, [87, 35]) vs. entire-vector prediction (`PS (entire)`, [38], tested in Table 4). Repeated 5 times. | Exact target column(s) predicted in main Fig. 5 (next-step single-dim vs. all-dims), hidden units, epochs, batch size, optimizer. |
| **M3** | Model-based | **Contextual-FID (C-FID)** [37] | ↓ | Fréchet distance between real and synthetic embeddings extracted via *"ts2vec [23]"*. Repeated 5 times. | **Citation mismatch:** Ref [23] is actually **Franceschi et al. (NeurIPS 2019)** dilated-CNN triplet encoder (not Yue et al. 2022 TS2Vec). Unclear if encoder is trained per dataset on real data or pretrained, and what causes non-zero SD in Table 4 (`0.016±0.001`). |
| **M4** | Feature-based | **Marginal Distribution Difference (MDD)** [59] | ↓ | Empirical histogram per dimension and time step using bin centers/widths from the original series; average absolute difference across bins. | Number of histogram bins, exact aggregation across `(l, N)`, and why Identical `(10,000, 24, 5)` gave `0.001` instead of `0.000` in Table 4. |
| **M5** | Feature-based | **AutoCorrelation Difference (ACD)** [46, 65] | ↓ | Difference between autocorrelation functions (ACF) of original and generated series. | Maximum lag, L1 vs. L2 norm, per-sample vs. pooled ACF, and aggregation across `N`. (Note commented line `% STA ACF: 0.013, 0.058` in `robustness.tex`.) |
| **M6** | Feature-based | **Skewness Difference (SD)** | ↓ | Eq. (1): `SD = \| E[(T_s^{gen} - μ_s^{gen})^3]/(σ_s^{gen})^3 - E[(T_s^{tr} - μ_s^{tr})^3]/(σ_s^{tr})^3 \|` | Axis of expectation/reduction (pooled scalar vs. mean over `N` dimensions and/or `l` timesteps). |
| **M7** | Feature-based | **Kurtosis Difference (KD)** | ↓ | Eq. (2): `KD = \| E[(T_s^{gen} - μ_s^{gen})^4]/(σ_s^{gen})^4 - E[(T_s^{tr} - μ_s^{tr})^4]/(σ_s^{tr})^4 \|` | Same axis-of-reduction ambiguity as SD; also whether excess kurtosis (`-3`) or raw 4th standardized moment is used (difference cancels in subtraction). |
| **M8** | Efficiency | **Training Time** | ↓ | Wall-clock training time on Intel Xeon Gold 6342 + RTX 3090, plotted on log scale in seconds with reference ticks at `1 min.`, `1 hour`, `1 day` (4 segments: `<1m`, `<1h`, `<1d`, `≥1d`). | Whether data loading or sampling time is included; whether total epochs were capped or run to fixed defaults. |
| **M9** | Visualization | **t-SNE** [80] | Qual. | 2D t-SNE projection overlaying `T^{tr}` (blue) and `T^{gen}` (orange) (Figure 6). | Perplexity, sample subsampling size, and feature flattening/averaging across `(l, N)` before t-SNE. |
| **M10** | Visualization | **Distribution Plot** [38] | Qual. | 1D kernel density plot comparing `T^{tr}` (blue solid) and `T^{gen}` (orange dashed) over `[0, 1]` (Figure 6). | Whether values are pooled across all `(R, l, N)` or averaged across time/features first. |
| **M11** | Distance-based | **Euclidean Distance (ED)** | ↓ | `ED = sqrt(sum_{i=1}^l (x_i - y_i)^2)` averaged over all series and all samples. | **Critical pairing ambiguity:** Unconditional synthetic samples have no 1-to-1 pairing with real samples! How `s^{tr}` and `s^{gen}` are paired (nearest neighbor? index-wise? mean series?) is NOT stated. On Table 4 random sine waves (`l=24`), `ED = 0.653` (far below random-pair expectation `~2.45`), strongly hinting at a non-random pairing/aggregation procedure! |
| **M12** | Distance-based | **Dynamic Time Warping (DTW)** [6, 57, 75] | ↓ | Multi-dimensional DTW (`DTAIDistance` [57]) between real and generated series. | Same sample-pairing ambiguity as ED; dependent (`DTW_D`) vs. independent (`DTW_I`) multivariate DTW mode and warping window constraint not specified. |

* **Robustness Test Protocol (§6.3, Table 4):**
  * Generates `R = 10,000` synthetic multivariate sine series (`N = 5`, `l ∈ {24, 125}`): `x_{i,j} = sin(2π η j + θ)` with `η ~ U[0, 1]`, `θ ~ U[-π, π]`, `i ∈ [1, 5]`, `j ∈ [1, l]` (following TimeGAN [87]).
  * Evaluates two conditions: (1) **Identical** (`T^{gen} = T^{real}`, ideal score = `0`), and (2) **Random Sampling** (two independent draws from the same sine distribution with different seeds).
  * Key finding: `DS` and `PS` are non-zero even for identical inputs (`PS = 0.094` at `l=24`, `0.251` at `l=125`) and paradoxically yield *lower* (better) scores on independent random draws than on identical copies at `l=125` (`DS: 0.003 vs. 0.010`; `PS: 0.249 vs. 0.251`; `PS (entire): 0.168 vs. 0.169`), while `C-FID`, feature-based, and distance-based metrics behave monotonically and consistently.
* **Ranking & Statistical Significance Protocol (§6.4, Figures 1 & 8):**
  * Ranks the 10 models (`1` = best, `10` = worst) across all **10 quantitative measures × 10 datasets = 100 cells** (including `Training Time` equally alongside the 9 quality metrics!).
  * Applies the **Friedman test** [24] followed by **Conover's post-hoc multiple-comparison test** [12, 78] implemented in `scikit-posthocs` [78] (note: Conover's test, NOT Nemenyi; significance level `α` is not explicitly stated in text).
  * Identifies 4 tiers:
    * Tier 1: `TimeVQVAE [3.73]`, `TimeVAE [3.83]`, `COSCI-GAN [4.42]`, `LS4 [4.53]`, `RTSGAN [4.61]` (comprising two overlapping 4-model cliques: `{TimeVQVAE, TimeVAE, COSCI-GAN, LS4}` and `{TimeVAE, COSCI-GAN, LS4, RTSGAN}`).
    * Tier 2: `Fourier Flow [5.50]`, `AEC-GAN [5.97]`, `TimeGAN [6.31]` (single clique).
    * Tier 3: `GT-GAN [7.25]` (singleton).
    * Tier 4: `RGAN [8.87]` (singleton).

#### E. Paper-Claimed Code/Data Availability & Caveats
* **Paper-Claimed Repository:** `https://github.com/YihaoAng/TSGBench/` (claimed to host source code, data, and other artifacts; **not inspected in Stage 1**).
* **Caveats Explicitly Acknowledged by Authors:**
  1. No per-dataset hyperparameter tuning (§2.2, §6.1) — fixed defaults inflate training time on large `R` (e.g., TimeVQVAE, GT-GAN > 1 day on 7/10 datasets).
  2. Not an exhaustive set of TSG models (§5) — restricted to 10 representative open-code models (no diffusion models).
  3. Downstream tasks (classification, forecasting, anomaly detection) are not separately run; TSGBench relies on `DS`/`PS`/`C-FID` as proxies (§2.2).
  4. `SD`, `KD`, and `DTW` are noted as less effective for non-periodic datasets such as `Boiler` (§6.2).
* **Key Stage-1 Paper-Internal Red Flags Queued for Stage 2 Repo Forensics:**
  1. Exact formula/pairing code for `ED` and `DTW` on unpaired unconditional synthetic batches.
  2. Exact `R` definition in Table 3 (90% train count vs. total `L - l + 1`) and exact raw lengths `L` and column subsets for all 10 datasets.
  3. Exact `[0, 1]` scaler fit scope (full-dataset vs. train-only; per-feature vs. per-window) and chronological ordering of Stock.
  4. Whether evaluators compare `T^{gen}` against `T^{tr}` or `T^{te}` (and whether `DS`/`PS` are trained with 2-layer LSTM vs. GRU, what hidden size/epochs are used, and whether generators are trained 1× or 5×).
  5. Exact C-FID backbone (Franceschi et al. [23] vs. Yue et al. TS2Vec) and whether `TSGBench` retrains it per run.
  6. Resolution of AEC-GAN typos (`l_c=85` for `l=24`; `l=16` vs. DLG `l=14`) and HAPT `"User 52"` (when UCI HAPT has 30 subjects), plus exact `T_t^{his}` / `T_t^{gt}` split ratio in DA.

---

## Stage 2: Official Repository Forensic Audit

> **Forensic Audit Scope:** Inspected every file in the cloned official repository at `/Users/alfa/.gemini/antigravity/brain/ad917800-e1ea-4d24-a7ef-d4b11008c8d1/scratch/catA_repos/02_tsgbench` (Stages 2–5 completed without modifying sealed Stage 1 above).

### 2.1 Repository Provenance, Licensing & File Inventory

* **Official Repository URL:** `https://github.com/YihaoAng/TSGBench` (`origin`: `https://github.com/YihaoAng/TSGBench.git`)
* **Branch:** `main`
* **Commit SHA:** `3d090e5636882c412acc692af8b6f9c149c141d9` (commit message: `"Update generation.py"`)
* **License:** **NONE** — no `LICENSE` or `LICENSE.md` file exists anywhere in the repository (default *"All Rights Reserved"* on GitHub, contrasting with the CC BY-NC-ND 4.0 license on the PVLDB PDF).
* **Additional Publication Metadata Found in `README.md`:**
  * `README.md:7, 217-225` gives the published PVLDB citation: *Proc. VLDB Endow.*, Vol. 17, No. 3, **pp. 305–318**, 2023 (`https://www.vldb.org/pvldb/vol17/p305-huang.pdf`), noting a *VLDB 2024 Best Research Paper Award Nomination*.
  * `README.md:10, 228-236` also references a follow-up demo paper **TSGAssist** (*Proc. VLDB Endow.*, 17(12): 4309–4312, 2024).
* **Complete Repository File Tree (12 Python files, 1,757 LOC total + 1 YAML + `requirements.txt` + `README.md` + 8 PNG figures):**
  * `main.py` (114 lines): CLI/YAML orchestrator for `preprocess -> generate -> evaluate`.
  * `config/config.yaml` (32 lines): Default pipeline config (`TimeVAE`, `stock`, `seq_length: 125`, `valid_ratio: 0.1`, `method_list: [DS,PS]`, `iter_disc: 2000`, `iter_pred: 5000`, `rnn_name: 'lstm'`).
  * `requirements.txt` (11 lines): Unpinned list of 11 packages (`numpy`, `matplotlib`, `scipy`, `dtaidistance`, `tensorflow`, `scikit-learn`, `torch`, `statsmodels`, `tslearn`, `seaborn`, `mgzip`).
  * `model/__init__.py` (0 lines) and `model/base_model.py` (26 lines): Abstract `BaseModel(nn.Module)` stub only. **Zero model implementations exist.**
  * `src/__init__.py` (0 lines), `src/preprocess.py` (174 lines), `src/generation.py` (66 lines), `src/evaluation.py` (154 lines), `src/ds_ps.py` (379 lines), `src/feature_based_measures.py` (223 lines), `src/ts2vec.py` (618 lines), `src/utils.py` (86 lines), `src/visualization.py` (67 lines).
  * `figures/`: 8 static PNG copies of paper/TSGAssist plots (`benchmark_results.png`, `critical_difference_diagram.png`, `generalization_test_results.png`, `overall_architecture.png`, `ranking.png`, `visualization_results.png`, `tsgassist_sc1.png`, `tsgassist_sc2.png`).

---

### 2.2 Data Acquisition, Loaders, Preprocessing & Split Construction

* **Data Files & Acquisition Scripts:**
  * **ZERO dataset files** and **ZERO download/cleaning/column-selection scripts** exist in the repository. `config/config.yaml:3` sets `original_data_path: YOUR_DATA_PATH_HERE`.
  * `README.md:102-113` lists 8 external landing-page URLs (checked via lightweight `curl -I -L --max-time 8`):
    * `DLG`: `http://archive.ics.uci.edu/dataset/157/dodgers+loop+sensor` $\rightarrow$ `HTTP 200` (landing page only; no script reshaping sensor counts into `N=20, l=14, R=246`).
    * `Stock` / `Stock Long`: `https://finance.yahoo.com/quote/GOOG/history?p=GOOG` $\rightarrow$ **`HTTP 429`** (rate-limited live Yahoo Finance quote page; NOT the frozen 2004–2019 TimeGAN CSV).
    * `Exchange`: `https://github.com/laiguokun/multivariate-time-series-data` $\rightarrow$ `HTTP 200`.
    * `Energy` / `Energy Long`: `http://archive.ics.uci.edu/dataset/374/appliances+energy+prediction` $\rightarrow$ `HTTP 200` (UCI CSV has 29 columns incl. date; no column-selection script included).
    * `EEG`: `https://archive.ics.uci.edu/dataset/264/eeg+eye+state` $\rightarrow$ `HTTP 200` (UCI ARFF has label column; no ARFF-to-CSV stripping script included).
    * `HAPT`: `https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postura+transitions` $\rightarrow$ `HTTP 200`. *(Key provenance discovery: `README.md:111` links **UCI ID 341 (HAPT)**, which contains 61 smartphone recordings `0..60`, whereas the paper bibliography [71] cites **UCI ID 240 (HAR)** with 30 subjects — explaining the paper's `"User 52"` anomaly from Stage 1! Still no walking-extraction or user-split script included.)*
    * `Air`: `https://www.microsoft.com/en-us/research/project/urban-air/` $\rightarrow$ **`curl (28) timeout after 8s`** (Microsoft Research project homepage, not a direct data archive).
    * `Boiler`: `https://github.com/DMIRLAB-Group/SASA/tree/main/datasets/Boiler` $\rightarrow$ `HTTP 200`.
* **Loader & Cleaning Code (`src/preprocess.py:53-143`):**
  * Supports `.csv` (`np.loadtxt(ori_data_path, delimiter=",", skiprows=1)`, `line 81`) and `.pkl` (`mgzip` or standard `pickle`, `lines 82-89`). Does **not** reverse row order (`[::-1]` absent).
  * **Broken UCR/UEA branch (`src/preprocess.py:67-80`):** Line 67 checks `if not os.path.exists(ori_data_path): return None` *before* checking `use_ucr_uea_dataset` (line 72), and line 80 uses `if ext in ['.csv']:` (not `elif`), so enabling `use_ucr_uea_dataset=True` either aborts immediately or overwrites `ori_data` with `ori_data_path`!
  * **Wrong-axis missing-value interpolation (`src/preprocess.py:98-102`):** Calls `df.interpolate(axis=1)` — interpolating **across feature channels (`axis=1`)** instead of along time (`axis=0`)! (Contrast with line 78 inside the UCR/UEA branch, which correctly interpolates each column along time.)
  * **ACF-based `seq_length` bug (`src/preprocess.py:14-29, 105-113`):** `find_length()` (adapted from VUS) runs `statsmodels.tsa.stattools.acf(..., fft=True)` on `data[:min(20000, len(data))]` (`base=3`, fallback `125`) and averages across channels. However, `if seq_length:` (`line 105`) skips the entire block when `seq_length: None` (contradicting the comment in `config/config.yaml:8`) and only triggers auto-ACF if `seq_length` is truthy *and* out of bounds (`< 0` or `> ori_data.shape[0]`)!
* **Windowing, Shuffling, Split & Scaling (`src/preprocess.py:32-51, 118-132`; `src/utils.py:57-86`):**
  * **Windowing (`lines 32-51, 118`):** `sliding_window_view(ori_data, seq_length)` uses stride `1` and returns `B = L - seq_length + 1` overlapping windows of shape `(B, l, N)`.
  * **Shuffling BEFORE split (`lines 121-122`):** `idx = np.random.permutation(len(windowed_data))` — **completely unseeded** (no `np.random.seed` / `RandomState` anywhere in `preprocess.py`).
  * **9:1 Train/Valid Split (`lines 125-127`):** `train_len = int(data.shape[0] * (1 - valid_ratio))` with `valid_ratio = 0.1`, saving `{dataset_name}_train.pkl` (90%) and `{dataset_name}_valid.pkl` (10%) via `mgzip`.
    * **Confirms Stage 1 Arithmetic Deduction:** Table 3's `R` (`Stock: 3,294`, `Stock Long: 3,204`, `Energy: 17,739`, `Energy Long: 17,649`) equals **`train_data.shape[0]`** (`int(0.9 * (L - l + 1))` for `L = 3,684` / `19,734`, i.e., `int(3661*0.9)=3294`, `int(3560*0.9)=3204`, `int(19711*0.9)=17739`, `int(19610*0.9)=17649`), NOT total `L - l + 1`!
  * **Scaler Fit Scope & Axis (`src/preprocess.py:129-132`, `src/utils.py:71-80`):**
    * `scaler = MinMaxScaler()` is fit on `train_data` and applied to `valid_data`.
    * **Per-(timestep, feature) scaling:** `MinMaxScaler.fit()` executes `self.mini = np.min(data, 0)` and `self.range = np.max(data, 0) - self.mini` (`src/utils.py:72-73`) on 3D `train_data` of shape `(R_train, l, N)`, producing an **`(l, N)` min/max matrix** (different min/max at every time index `t` within the window!) rather than a per-feature `(N,)` scaler.
    * **Effective leakage:** Although `scaler.fit()` runs on `train_data`, stride-1 overlapping windows were randomly shuffled *before* the 9:1 split, so `train_data` already contains ~93%–99.5% of the exact timestamps in `valid_data` — and `valid_data` is subsequently **discarded in `src/evaluation.py:82-83`** anyway!

---

### 2.3 Model Training & Sampling Code (`model/`, `src/generation.py`, `main.py`)

* **ZERO of the 10 evaluated TSG methods are present in the repository.**
  * `model/` contains only an empty `__init__.py` and a 26-line abstract `BaseModel(nn.Module)` (`model/base_model.py`, where `def sample_data(): pass` at line 11 even omits `self`).
  * `README.md:58-93` merely links external GitHub/OpenReview URLs of the 31 surveyed papers, and `README.md:205` instructs users to supply their own model under `./model` and pretrained weights under `./pretrain_model/`.
  * No training loops, training scripts, or per-dataset configs exist anywhere (`main.py:92` comments `# assume training process already done`).
* **Guaranteed Import Crash (`src/generation.py:4`):**
  * Line 4 unconditionally executes `from model.timevae_model import initialize_timevae_model`, importing a **non-existent module**. Because `main.py:7` imports `src.generation` at top level, running `python main.py` **always crashes immediately with `ModuleNotFoundError: No module named 'model.timevae_model'`** — even if `do_generation: False`!
* **Additional Bugs in `src/generation.py`, `config/config.yaml`, and `main.py`:**
  * `src/generation.py:36` vs. `line 52`: `generate_data()` writes `f'{dataset_name}_gen.pkl'`, whereas `load_generated_data()` attempts to load `f'{dataset_name}_train.pkl'`!
  * `config/config.yaml:20-21` & `main.py:40-41`: Specify TimeVAE `latent_dim: 64`, `hidden_layer: [32, 64, 128]`, contradicting paper §5 (`latent_dim = 8`, `hidden_layer = [50, 100, 200]`).
  * `main.py:28`: CLI flag typo `"--ucr_uea_dataset_name:"` (trailing colon).
  * `main.py:36`: CLI default `--output_gen_path` points to `"./data/ori/"` instead of `"./data/gen/"`.
  * `main.py:79-82`: CLI `--no_cuda_eval` and `--cuda_device_eval` mistakenly write into `config['generation']` instead of `config['evaluation']`.
  * `main.py:102-103`: Sets `config['evaluation']['evaluation'] = dataset_name` instead of `config['evaluation']['dataset_name'] = dataset_name`.

---

### 2.4 Evaluation Code Audit (`src/evaluation.py`, `src/ds_ps.py`, `src/ts2vec.py`, `src/feature_based_measures.py`, `src/visualization.py`, `src/utils.py`)

* **Real Reference Data (`src/evaluation.py:81-83`) — `valid_data` (`T^{te}`) Discarded Everywhere:**
  ```python
  if isinstance(ori_data, (list, tuple)) and len(ori_data) == 2:
      train_data, valid_data = ori_data
      ori_data = train_data
  ```
  **Every single evaluation metric (`DS`, `PS`, `C-FID`, `MDD`, `ACD`, `SD`, `KD`, `ED`, `DTW`, `t-SNE`, `Distribution`) is evaluated strictly against `train_data` (`T^{tr}`).** The 10% holdout `valid_data` (`T^{te}`) is **never referenced again** anywhere in the codebase!

* **M1 & M2 — `DS` and `PS` (`src/ds_ps.py`, `src/evaluation.py:101-110`):**
  * Adapted directly from TimeGAN (`jsyoon0823/TimeGAN`, `src/ds_ps.py:19`) using **TensorFlow 1.x** (`tf.reset_default_graph`, `tf.placeholder`, `tf.contrib.rnn`, `tf.contrib.layers.fully_connected`, `tf.Session`, `tf.all_variables`).
  * **Single-Layer RNN (NOT 2-layer!):** Uses a single `GRUCell` / `BasicLSTMCell` (`lines 69-79, 179-189`) with **no `MultiRNNCell`** anywhere.
  * **Silent Hardcoded `GRU` Override (`src/ds_ps.py:86-87, 196`):** Even though `config.yaml:32`, `evaluation.py:103,108`, and `ds_ps.py:352` pass `rnn_name='lstm'`, lines 86–87 and 196 **hardcode `rnn_name = 'gru'`** when calling `discriminator(X, T, rnn_name='gru')` and `predictor(X, T, rnn_name='gru')`! The `lstm` branch is **unreachable dead code** (which also would have crashed in `tf.contrib.layers.fully_connected(d_last_states, 1)` on an `LSTMStateTuple`!).
  * **Copy-Paste Iteration Bug (`src/evaluation.py:107`):** `iter_pred = cfg.get('iter_disc', 2000)` reads `iter_disc` instead of `iter_pred` (`5000` in `config.yaml:31`), running PS for 2,000 instead of 5,000 steps when invoked via `main.py`/`evaluation.py`.
  * **Architecture & Training Details (`src/ds_ps.py:43-45, 97, 156-158, 200-237`):** `hidden_dim = int(dim / 2)`, `batch_size = 128`, default `tf.train.AdamOptimizer()` (`lr=1e-3`). DS performs an internal unseeded 80/20 random `train_test_divide` (`line 242`) on `ori_data` (`train_data`) and `generated_data`, outputting `|0.5 - acc|`. PS trains on `generated_data` to predict **only the last feature (`dim-1`)** at `t+1` from features `0..dim-2` at `t` (`lines 214-216`) and computes MAE on `ori_data` (`train_data`, `lines 222-237`). **No `PS (entire)` implementation exists.**
  * **Buggy `extract_time` call (`src/ds_ps.py:38, 151`):** Passes `ori_data` instead of `generated_data` to `extract_time()` for `generated_time`.
  * **Repeats & Seeds:** `evaluation.py:101-110` runs `DS` and `PS` **once** (no 5-repeat loop); only the standalone `if __name__ == "__main__":` block in `src/ds_ps.py:358,367` runs 5 repeats (unseeded).

* **M3 — `C-FID` (`src/evaluation.py:14-27, 111-116`, `src/ts2vec.py:12-618`):**
  * **Backbone Mismatch vs. Citation [23]:** `src/ts2vec.py` implements **Yue et al. (AAAI 2022) TS2Vec** (`TSEncoder` with 10-layer `DilatedConvEncoder`, `hidden_dims=64`, `output_dims=100`, `depth=10`, SWA `AveragedModel`, `hierarchical_contrastive_loss`, `AdamW(lr=0.001)`, `batch_size=8`, `n_iters=200` if `train_data.size <= 100000` else `600`, unseeded) — NOT Franceschi et al. (NeurIPS 2019) cited as `[23]` in the paper!
  * **Trained from scratch per evaluation call** (`src/evaluation.py:112`, explaining the non-zero C-FID SD in Table 4), with only 1 run in `evaluation.py` (no 5-repeat loop).
  * **Critical Axis-Transposition Bug (`src/evaluation.py:112-114`):**
    ```python
    fid_model = initialize_ts2vec(np.transpose(train_data, (0, 2, 1)), device)
    ori_repr = fid_model.encode(np.transpose(ori_data, (0, 2, 1)), encoding_window='full_series')
    gen_repr = fid_model.encode(np.transpose(gen_data, (0, 2, 1)), encoding_window='full_series')
    ```
    `train_data` has shape `(R, l, N)`, and `TS2Vec.fit()` (`src/ts2vec.py:77`) explicitly expects `(n_instance, n_timestamps, n_features)`. Transposing `(0, 2, 1)` produces **`(R, N, l)`**, feeding the `N` feature channels along the temporal convolution axis and setting `input_dims = l` (sequence length)! Thus, C-FID in TSGBench performs dilated convolutions & temporal contrastive learning **across channels instead of across time**!
  * **Deprecated NumPy API (`src/ts2vec.py:553`):** `dtype=np.bool` (removed in NumPy $\ge 1.24$; inside helper `data_dropout`).

* **M4–M7 — Feature-Based Measures (`src/feature_based_measures.py:1-223`):**
  * **M4 `MDD` (`lines 30-94`):** Calls `HistoLoss(ori_data[:, 1:, :], n_bins=50)(gen_data[:, 1:, :])` (`line 93`), **silently dropping timestamp `t = 0`** (`[:, 1:, :]`, inherited from Sig-WGAN). Uses 50 bins per `(t, channel)` and averages absolute density differences. **Boundary-handling bug (`line 37` vs `line 80`):** `histogram_torch` uses closed-interval `torch.histc(..., min=a, max=b)` for real data, while `HistoLoss.compute` uses strict inequality `(relu(delta/2 - |x - loc|) > 0.)` for generated data, dropping points lying on bin boundaries (`a`, `b`, or interior edges) — directly explaining why Table 4 reports `MDD = 0.001` instead of `0.000` on identical `(10,000, 24, 5)` inputs!
  * **M5 `ACD` (`lines 98-161`):** Calls `ACFLoss(ori_data, max_lag=64, stationary=True)(gen_data)` (`min(64, l)`), computing pooled `(batch, time)` autocorrelation at lags `0..max_lag-1`, taking L2 norm across lags (`acf_diff`, `line 133`), and averaging across channels (`Loss.forward`, `line 19`). (Also contains unused `non_stationary_acf_torch` at `lines 111-131`.)
  * **M6 `SD` (`lines 165-191`) & M7 `KD` (`lines 195-223`):** Pool over `(batch, time)` (`dim=(0, 1)`) per channel, take `|fake - real|` per channel, then `.mean()` across channels. Minor estimator inconsistency: `skew_torch` uses `unbiased=True` (`line 168`) while `kurtosis_torch` uses `unbiased=False` (`line 198`, with `excess=True`).

* **M11 & M12 — Distance-Based Measures (`src/evaluation.py:29-53`):**
  * **M11 `ED` (`lines 29-42`):** Loops `for i in range(n_samples): for j in range(n_series): np.linalg.norm(ori_data[i, :, j] - gen_data[i, :, j])`, dividing by `n_series` and averaging over `n_samples`.
    * **Arbitrary index-wise unpaired matching:** Pairs shuffled `train_data[i]` with unconditionally sampled `gen_data[i]` by array index `i`! Mathematically, for independent draws $X \sim p, Y \sim q$, $\mathbb{E}[\|X - Y\|_2]$ is **not minimized at $q = p$**; a mode-collapsed constant mean generator $Y \equiv \mathbb{E}[X]$ achieves a strictly lower score ($\approx 1/\sqrt{2} \approx 0.707\times$ the true distribution's ED!).
    * **Numerical Forensic Proof of Table 4 Sine Formula Mismatch:** Evaluating this exact index-wise `calculate_ed` on 10,000 random sine waves (`N=5`):
      * Paper §6.3 printed formula `sin(2π η j + θ)` (`η ~ U[0,1], θ ~ U[-π, π]`, scaled to `[0,1]`): gives `ED = 2.431` (`l=24`) and `5.583` (`l=125`) — **contradicts Table 4 (`0.653` and `4.350`)**.
      * TimeGAN's `sine_data_generation` formula `(sin(η j + θ) + 1)/2` (`η ~ U[0, 0.1], θ ~ U[0, 0.1]`): gives **`ED = 0.652`** (`l=24`) and **`4.348`** (`l=125`) — matching Table 4's `0.653` and `4.350` to within **0.15%**, proving both that Table 4 used TimeGAN's sine generator (not §6.3's printed formula) and that TSGBench's published numbers were computed with this exact index-wise unpaired `calculate_ed`!
  * **M12 `DTW` (`lines 44-53`):** Calls `dtaidistance.dtw_ndim.distance(ori_data[i].astype(np.double), comp_data[i].astype(np.double), use_c=True)` — dependent multi-dimensional DTW (`DTW_D`), also computed **index-wise (`i` vs `i`)** on unpaired unconditional batches and averaged over `n_samples`.

* **M9 & M10 — Visualization (`src/visualization.py:10-67`):**
  * Randomly subsamples `min(1000, len(ori_data))` windows (`np.random.permutation`, unseeded) and **collapses the time axis via `np.mean(..., axis=1)`** (`lines 17-18, 52-53`) *before* both `TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)` and `sns.kdeplot(prep_data.flatten())`. Figure 6 therefore visualizes only per-window temporal averages, discarding within-window temporal trajectories.

* **Result Serialization Bug (`src/utils.py:41-44`):**
  * `write_json_data(content, path)` creates the directory for `path`, then **ignores `path` and hardcodes `open('data.json', 'w')`** in the working directory (while `evaluation.py:150` falsely logs `Evaluation results saved to {result_path}`).

* **Completely Missing Components in Repo:**
  * No Domain Adaptation (`Single DA`, `Cross DA`, `Reference DA`) splitting, training, or evaluation code.
  * No Robustness Test (`Table 4`) or `PS (entire)` script.
  * No `Training Time` (M8) measurement code (only evaluator timing in `src/ds_ps.py:359-372`).
  * No Friedman / Conover Critical Difference diagram (`Figure 8`) or radar ranking (`Figure 1`) scripts (`scikit-posthocs` is not even listed in `requirements.txt`).

---

### 2.5 Dependencies, Syntax Check & Build Risk (macOS / Linux)

* **Read-Only Syntax Audit (`ast.parse`, zero files modified):** All 12 `.py` files parse with valid Python 3 syntax.
* **Dependency & Environment Risks:**
  1. **Unpinned `requirements.txt` + missing packages:** Contains 11 bare package names without version pins; **omits `pyyaml`** (imported by `main.py:2`) and **`pandas`** (imported by `src/preprocess.py:2`); `README.md:184-186` specifies `python=3.7` and `conda install --file requirements.txt` (fails on default conda channels for `dtaidistance`, `tslearn`, `mgzip`).
  2. **Legacy TensorFlow 1.x hard blocker (`src/ds_ps.py`):** Uses 20+ removed TF 1.x symbols (`tf.reset_default_graph`, `tf.placeholder`, `tf.contrib.rnn`, `tf.contrib.layers.fully_connected`, `tf.Session`, `tf.variable_scope`, `tf.all_variables`). Incompatible with TensorFlow 2.x (which unpinned `tensorflow` in `requirements.txt` installs) and cannot be natively installed on modern Python ($\ge 3.8$) or Apple Silicon macOS.
  3. **Fatal missing module (`src/generation.py:4`):** `from model.timevae_model import initialize_timevae_model` breaks `main.py` before any pipeline stage can execute.
  4. **NumPy $\ge 1.24$ incompatibility (`src/ts2vec.py:553`):** Deprecated `dtype=np.bool` (triggers `AttributeError` if `data_dropout` is called).
  5. **Native C compilation (`src/evaluation.py:48`):** `dtaidistance` with `use_c=True` requires compiled Cython/C extensions.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1: Paper Claim (`2309.03755v2`) | Stage 2: Repo Reality (`3d090e56`) | Exact Code Evidence & Severity |
| :--- | :--- | :--- | :--- |
| **Artifact Completeness (10 TSG Models)** | *"The source code, data, and other artifacts have been made available at https://github.com/YihaoAng/TSGBench/."* Evaluates 10 TSG methods (`A1–A10`). | **0 of 10 models implemented.** `model/` has only a 26-line `BaseModel` stub; `main.py` crashes immediately on import of non-existent `model.timevae_model`. | `model/base_model.py:1-26`; `src/generation.py:4`; `main.py:7, 92` — **CRITICAL BLOCKER** |
| **Datasets & Preprocessing Scripts** | Curates 10 public datasets (`D1–D10`) with standardized cleaning & preprocessing pipeline; Table 3 defines `R = L - l + 1`. | **0 datasets and 0 download/cleaning scripts.** `README.md` links external pages (Yahoo Finance `HTTP 429`; Urban Air times out); `Table 3`'s `R` is actually 90% train split count `int(0.9*(L-l+1))`, not `L-l+1`. `HAPT` README links UCI `341` (61 recordings) vs. paper bib UCI `240` (30 subjects). | `config/config.yaml:3`; `README.md:102-113`; `src/preprocess.py:40, 125-127` — **CRITICAL BLOCKER** |
| **Split Usage (`T^{tr}` vs. `T^{te}`)** | Splits windows 9:1 *"to assess the generalization capability of TSG methods"*, while inconsistently citing `T^{tr}` in Eq. (1)–(2) & Fig. 6. | `valid_data` (`T^{te}`, 10%) is **completely discarded** upon entering `evaluate_data()`; ALL metrics run strictly on `train_data` (`T^{tr}`). Shuffle is unseeded. | `src/evaluation.py:81-83`; `src/preprocess.py:121-127` — **CRITICAL LEAKAGE / CONTRADICTION** |
| **Scaling & Missing Values** | Normalizes dataset to `[0, 1]` after splitting; missing-value handling unstated. | `MinMaxScaler.fit` computes `(l, N)` per-(timestep, feature) min/max on `train_data` (which already overlaps ~93–99.5% of `valid_data` timestamps). Missing-value fill interpolates along **`axis=1` (across features)** instead of time (`axis=0`). | `src/utils.py:71-80`; `src/preprocess.py:98-102, 129-132` — **MAJOR BUG** |
| **DS & PS Architecture** | *"Specifically, for DS and PS, we adopt **two layers of LSTM**."* (`config.yaml` also sets `rnn_name: 'lstm'`, `iter_pred: 5000`). | **1-layer GRU hardcoded!** No `MultiRNNCell` anywhere; lines 86–87 & 196 ignore `rnn_name='lstm'` and hardcode `rnn_name='gru'`. `evaluation.py:107` reads `iter_disc` (`2000`) instead of `iter_pred` (`5000`). Uses dead TF 1.x `tf.contrib`. No `PS (entire)`. | `src/ds_ps.py:69-87, 179-196`; `src/evaluation.py:101-110` — **CRITICAL CONTRADICTION** |
| **C-FID Backbone & Axis Orientation** | Adopts *"ts2vec [23]"* where Ref [23] is Franceschi et al. (NeurIPS 2019). | Implements **Yue et al. (AAAI 2022) TS2Vec**, retrained fresh per call — AND **transposes `(R, l, N)` to `(R, N, l)`**, feeding channels as timestamps and sequence length as `input_dims`! | `src/evaluation.py:111-116`; `src/ts2vec.py:12-21, 77` — **CRITICAL BUG** |
| **ED & DTW Unpaired Matching** | Defined between $\bm{s}^{tr}$ and $\bm{s}^{gen}$ without specifying how unconditional samples are paired. | Compares arbitrary **index-wise pairs** `ori_data[i]` vs. `gen_data[i]`! Improper metric (mean-collapse beats `q = p`). | `src/evaluation.py:29-53` — **CRITICAL METHODOLOGICAL FLAW** |
| **Table 4 Sine Generator** | §6.3 prints $x_{i,j} = \sin(2\pi\eta j + \theta)$, $\eta \sim \mathcal{U}[0,1]$, $\theta \sim \mathcal{U}[-\pi,\pi]$. | No script in repo; numerical check proves §6.3 formula gives `ED=2.431/5.583`, whereas TimeGAN's `(sin(ηj+θ)+1)/2` with `η,θ ~ U[0, 0.1]` gives `ED=0.652/4.348` matching Table 4 (`0.653/4.350`). | `08_experiments.tex:146` vs. `src/evaluation.py:29-42` — **MAJOR PAPER TYPO / UNRELEASED CODE** |
| **MDD, ACD, SD, KD Implementation** | MDD histograms over *"each dimension and time step"*; SD/KD formulas in Eq. (1)–(2). | `MDD` **drops `t=0`** (`[:, 1:, :]`) and has strict-inequality vs. closed-`histc` boundary bug (`0.001` on identical arrays); `ACD` uses `max_lag=min(64, l)` + L2 norm; `SD` uses `unbiased=True` while `KD` uses `unbiased=False`. | `src/feature_based_measures.py:37, 80, 93, 138, 168, 198` — **MODERATE DISCREPANCY** |
| **t-SNE & Distribution Plots** | Visualizes distribution of generated vs. original time series. | Averages across time (`np.mean(..., axis=1)`) before both t-SNE and KDE, erasing within-window dynamics; subsampling unseeded. | `src/visualization.py:11-18, 46-53` — **MODERATE DISCREPANCY** |
| **5 Repeats & Averaging** | *"For all evaluation measures, we repeat them five times and report their average results."* | `evaluation.py` runs every metric **only once** (no repeat loop); 5-repeat loop exists only in standalone `src/ds_ps.py:__main__`. | `src/evaluation.py:100-139`; `src/ds_ps.py:358, 367` — **MODERATE DISCREPANCY** |
| **DA, CD Diagram & Training Time** | Core contributions C3–C4: Single/Cross/Reference DA (Fig. 7), Training Time (Fig. 5), Friedman+Conover CD diagram (Fig. 8). | **Completely absent** from repository (`scikit-posthocs` not even in `requirements.txt`). | Full repo scan — **CRITICAL OMISSION** |
| **Config, CLI & I/O Bugs** | TimeVAE `latent_dim=8`, `hidden=[50,100,200]` (§5); results saved to `result_path`. | `config.yaml` has `latent_dim=64`, `hidden=[32,64,128]`; `write_json_data()` hardcodes `'data.json'`; `load_generated_data()` loads `_train.pkl` instead of `_gen.pkl`; CLI `--no_cuda_eval` overwrites `generation` dict; `use_ucr_uea_dataset` broken. | `config/config.yaml:20-21`; `src/utils.py:43`; `src/generation.py:52`; `main.py:28,36,79-82,103`; `src/preprocess.py:67-80` — **CODE BUGS** |
| **License & Dependencies** | Paper PDF licensed CC BY-NC-ND 4.0; reproducible open-source benchmark. | **No `LICENSE` file**; `requirements.txt` unpinned and missing `pyyaml` & `pandas`; TF 1.x + `np.bool` break modern Python. | Repo root; `requirements.txt:1-11`; `src/ds_ps.py`; `src/ts2vec.py:553` — **BUILD / LEGAL BLOCKER** |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Does DISB Need TSGBench's Exact Split / Evaluator for a Fair Head-to-Head Comparison?

* **No — DISB must NOT adopt TSGBench's official repository pipeline or evaluator as a comparison target.**
  * **Reasons:**
    1. **Zero reproducible baselines in TSGBench's repo:** None of the 10 benchmarked models (`A1–A10`), none of the 10 raw-to-clean dataset scripts, none of the DA scripts, and none of the numeric benchmark tables (only plots) exist in `YihaoAng/TSGBench`.
    2. **Irreconcilable evaluator bugs:** The released `src/evaluation.py` + `src/ds_ps.py` contradicts the paper on nearly every metric—hardcoding 1-layer GRU while claiming 2-layer LSTM, calling `iter_disc` (`2000`) for PS, transposing `(R, l, N)` into `(R, N, l)` inside TS2Vec C-FID, evaluating solely on `train_data` while throwing away `valid_data`, and computing mathematically improper index-wise unpaired `ED`/`DTW`.
    3. **Relationship to Canonical Shared Pipeline `P01` (`Stocks / ETTh1 / Energy`, `W=24` unconditional):**
       * For `Stock` (`W=24`) and `Energy` (`W=24`), Paper 4's shared pipeline **`P01`** (`Diffusion-TS`, `TimeBridge`, `FlowTS`, `PaD-TS`, `ImagenTime`, `Robust SBTS`, `TimeGAN`, `TimeVAE`, `KoVAE`) **already supersedes TSGBench** with a far stronger set of modern diffusion/flow/bridge/GAN/VAE baselines and a clean, non-buggy evaluator: properly oriented `(R, l, N)` Context-FID (TS2Vec), Correlational Error, and 1-layer GRU `DS`/`PS` (ironically the *actual* cell TSGBench's `ds_ps.py` executed under the hood despite claiming 2-layer LSTM!).
       * Running DISB on `P01` yields a clean, matched head-to-head comparison against 9+ models (including TSGBench's `TimeGAN` and `TimeVAE`) without inheriting TSGBench's transposed C-FID, broken `ED`/`DTW`, or missing model code.
       * If Paper 4 wishes to report TSGBench's **feature-based deterministic diagnostics (`MDD`, `ACD`, `SD`, `KD`)** as supplementary metrics on `P01` (or on optional clean long-window `W=125` runs), they should be re-implemented cleanly (fixing `MDD`'s `t=0` exclusion and boundary inequality bug, harmonizing `SD`/`KD` variance bias) rather than wrapping TSGBench's buggy `src/evaluation.py`.

### 4.2 Methodological Flaws Requiring a Clean, Leak-Free Variant

Every core component of TSGBench's pipeline contains methodological flaws that must be corrected whenever DISB is evaluated on overlapping continuous datasets (`Stock`, `Energy`, `Exchange`, `EEG`, `HAPT`, `Air`, `Boiler`):

1. **93%–99.5% Overlapping-Window Split Leakage (`src/preprocess.py:118-127`):** Extracting stride-1 windows and shuffling *before* a 9:1 train/valid split leaks nearly every timestamp of `valid_data` into `train_data`.
2. **Complete Discard of `valid_data` (`src/evaluation.py:82-83`):** Setting `ori_data = train_data` means TSGBench never evaluates out-of-sample generalization at all—only in-sample memorization of `T^{tr}` (and fits `TS2Vec` on the exact same `train_data` it scores).
3. **Duplicate-Feature Leakage in UCI `Energy` (`rv1 == rv2`):** Retaining all `N=28` numeric UCI Energy columns keeps identical random variables `rv1` and `rv2`; because `PS` predicts the last column `dim-1` (`rv2`) from `0..dim-2` (which includes `rv1`!), `PS` is distorted by trivial column duplication.
4. **Improper Index-Wise `ED` & `DTW` (`src/evaluation.py:29-53`):** Pairing shuffled `ori_data[i]` with unconditional `gen_data[i]` rewards collapsed mean trajectories over the true distribution $q = p$; **must be excluded** (replace with proper two-sample distribution distances such as Wasserstein-$1$ / Sliced Wasserstein / MMD / nearest-neighbor precision-recall).
5. **Transposed `(R, N, l)` TS2Vec in `C-FID` (`src/evaluation.py:112-114`):** Convolving across channels instead of time invalidates temporal context embeddings; clean variant must pass `(R, l, N)` and use a fixed, seeded encoder fit strictly on training data.
6. **Time-Mean Collapse in Visualization (`src/visualization.py:17-18, 52-53`):** Averaging across `axis=1` hides temporal structure; clean diagnostics should inspect both per-window trajectories/autocorrelations and full-window embeddings.
7. **Clean Leak-Free Protocol for Paper 4:**
   * For **matched literature comparison (`Stock`/`Energy`, `W=24`)**, run canonical **`P01`** (`NO_HOLDOUT_POPULATION`, harmonized row counts `3,685`/`19,735`, proper `(R, l, N)` Context-FID + 1-layer GRU `DS`/`PS` + Corr Error).
   * For **clean leak-free validation** (and any long-window `W=125` or multi-domain DA experiments), enforce a **strict chronological split** (or **entity/domain-disjoint split** for `HAPT`/`Air`/`Boiler`), fit `[0,1]` / standard scalers strictly on the training prefix/domains, drop `rv2` duplicate on Energy, and score strictly on held-out `T^{te}` / `T_t^{gt}`.

### 4.3 Exact DISB Packing Contract (for Continuous TSGBench-Style / `P01` & Optional Long-Window Runs)

| Contract Field | Specification for `P01` (`Stock`/`Energy` `W=24`) & Optional Long-Window Continuous Extension (`W=125`) |
| :--- | :--- |
| **Window Length `W`** | `W = 24` for `P01` (`Stock`, `Energy`); optionally `W = 125` (`Stock Long`, `Energy Long`, `Exchange`) under clean chronological splits. |
| **Channel Types (`p / q`)** | Strictly continuous: **`p = N`, `q = 0`** (`Stock`: `p=6, q=0`; `Energy` `P01`: `p=28, q=0` or leak-free `p=27, q=0` dropping `rv2`; `Exchange`: `p=8, q=0`). Zero categorical variables. |
| **Active Mask `m`** | Dense all-ones mask `m ∈ {1}^{W × p}` for complete windows (if raw series contain NaNs before windowing, use native missingness mask `m_{t,j} ∈ {0, 1}` rather than TSGBench's broken cross-feature `axis=1` interpolation). |
| **Supplied Design `D`** | **`D = ∅`** (pure unconditional generation) for `P01` and main TSGBench-style continuous benchmarks. For optional clean multi-domain DA (`HAPT`/`Air`/`Boiler`), pass static domain ID `d_domain ∈ D` (or prefix context `T_t^{his}` for few-shot adaptation). |
| **Encoder Choice** | Continuous-only WindowAxial backbone (no discrete/categorical codec needed since `q = 0`): per-channel continuous projection + temporal positional encoding along `W` and channel embeddings along `p`. |
| **Blockwise Recoupling Grouping** | All `p` continuous channels coupled jointly within each temporal step (cross-channel axial block) paired with temporal axial attention across `W` (full temporal attention for `W = 24`; strided/chunked temporal blocks with full cross-channel coupling for `W = 125`). |
| **Conditional vs. Unconditional Mode** | **Unconditional** direct Schrödinger bridge from Gaussian prior to empirical window distribution for `P01` / main benchmark. If evaluating clean cross-domain DA without retraining, apply **frozen-network SMC (Algorithm 11)** conditioned on target-domain historical prefix `T_t^{his}` (or paired training on `(T, d_domain)` when multi-domain labels are provided). |

---

## Stage 5: Reproducibility Verdict (Per Experiment / Component)

| Experiment / Component (`02_tsgbench`) | Strict Verdict | Evidence & Justification |
| :--- | :---: | :--- |
| **Main 10-Model × 10-Dataset Benchmark (Fig. 5, Fig. 1, Fig. 8)** from official repo `YihaoAng/TSGBench` (`3d090e56`) | **`BLACK_BOX_AVOID`** | **0 of 10 generator models exist** in `model/` (only 26-line `BaseModel` stub); `src/generation.py:4` crashes immediately with `ModuleNotFoundError: model.timevae_model`; **0 of 10 datasets or cleaning scripts** included (Yahoo Finance link returns `HTTP 429`; Urban Air link times out; UCI ID 341 vs. paper's 240 mismatch); no numeric result tables (plots only); no Friedman/Conover CD script; no `LICENSE` file; unresolvable paper-vs-code metric contradictions (`DS`/`PS` hardcoded 1-layer GRU vs. claimed 2-layer LSTM; `iter_pred` bug; transposed `(R, N, l)` TS2Vec in `C-FID`; `valid_data` discarded). |
| **Domain Adaptation Generalization Test (`HAPT`, `Air`, `Boiler`; Single/Cross/Ref DA; Fig. 7)** from official repo | **`BLACK_BOX_AVOID`** | **Zero DA code exists** anywhere in the repository; `T_t^{his}` / `T_t^{gt}` sample ratios and domain-extraction scripts (`walking` filter, user/city/boiler partitioning) are completely absent from both paper and repo; zero generator implementations exist. |
| **Synthetic Sine-Wave Robustness Test (Table 4)** from official repo | **`BLACK_BOX_AVOID`** | No script in repo; `PS (entire)` is unimplemented; paper §6.3 sine-wave formula (`η~U[0,1], θ~U[-π,π]`) mathematically contradicts Table 4's `ED` values (`2.431/5.583` vs. `0.653/4.350`, which actually match TimeGAN's `η,θ~U[0,0.1]` generator under improper index-wise `calculate_ed`). |
| **Standalone Evaluator: Model-Based (`DS`, `PS`, `C-FID`)** (`src/ds_ps.py`, `src/ts2vec.py`, `src/evaluation.py`) | **`BLACK_BOX_AVOID`** *(as released)* | `src/ds_ps.py` depends on obsolete TF 1.x (`tf.contrib`, `tf.Session`), hardcodes 1-layer GRU while ignoring `rnn_name='lstm'` (`lines 86-87, 196`), uses `iter_disc` (`2000`) for PS (`evaluation.py:107`), runs 1× instead of 5× in `evaluation.py`, and scores `train_data` instead of `valid_data`; `C-FID` transposes `(R, l, N)` to `(R, N, l)` (`evaluation.py:112-114`) and uses `np.bool` (`ts2vec.py:553`). **Do not wrap for Paper 4** — use `P01`'s clean canonical PyTorch evaluator instead. |
| **Standalone Evaluator: Distance-Based (`ED`, `DTW`)** (`src/evaluation.py:29-53`) | **`BLACK_BOX_AVOID`** | Methodologically invalid for unconditional synthesis: arbitrary index-wise matching (`ori_data[i]` vs. `gen_data[i]`) is not a proper divergence (mode-collapsed constant mean beats `q = p` by ~29% in `ED`). |
| **Standalone Evaluator: Feature-Based (`MDD`, `ACD`, `SD`, `KD`) & Visualization (`t-SNE`, `Distribution`)** (`src/feature_based_measures.py`, `src/visualization.py`) | **`ALMOST_SURELY_REPRODUCIBLE`** *(auxiliary diagnostics only, with documented fixes)* | Pure PyTorch/NumPy/scikit-learn/seaborn code is self-contained and syntax-valid, needing only pinned dependencies (`torch`, `numpy`, `scikit-learn`, `seaborn`), fixing `write_json_data` hardcoded `'data.json'` (`src/utils.py:43`), and passing held-out `valid_data`/`test_data` instead of `train_data` (`src/evaluation.py:82-83`). Must explicitly document (or patch) `MDD`'s `t=0` drop & strict-inequality boundary bug (`line 80, 93`), `SD`/`KD` variance-bias asymmetry (`line 168 vs 198`), and `visualization.py`'s temporal averaging (`axis=1`). |
