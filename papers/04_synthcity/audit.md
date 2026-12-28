# Paper Audit: SynthCity (`04_synthcity`)

> **Audit Status:** Stages 1–5 COMPLETE (Stage 1 sealed paper-only record; Stages 2–5 forensic repo audit completed at commit `23f322fe381326ed01c41b13d469a06e38cce545`).
> **Paper Type:** Software / open-source library release paper (**Category A — Benchmarks & Evaluation Frameworks**). Contains **zero empirical experiments, zero evaluated datasets, zero quantitative results tables, and zero empirical figures**.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance (Paper-Claimed)

* **Exact Title:** *Synthcity: facilitating innovative use cases of synthetic data in different data modalities*
  *(Note: `tex_src/main.tex` line 26 contains a commented-out draft title: `Synthcity: generating and evaluating synthetic data for different use cases and data modalities`.)*
* **arXiv Identifier & Exact Version:** `arXiv:2301.07573v1`
* **Submission / Update Timestamp (`arxiv_meta.xml`):** `2023-01-18T14:49:54Z` (PDF left-margin stamp: `arXiv:2301.07573v1 [cs.LG] 18 Jan 2023`)
* **arXiv Categories:** Primary `cs.LG`; Secondary `cs.AI`
* **Venue / Year:** arXiv preprint, January 2023. The LaTeX source loads `\usepackage[preprint]{tmlr}` (Transactions on Machine Learning Research preprint template), and `arxiv_meta.xml` contains no `<arxiv:journal_ref>` or published venue claim.
* **Authors & Affiliations (`main.tex` lines 33–42 & `arxiv_meta.xml`):**
  1. **Zhaozhi Qian** (`zhaozhi.qian@maths.cam.ac.uk`) — DAMTP, University of Cambridge *(Note: misspelled as **`Zhoazhi Qian`** in `main.tex` line 34 and rendered page 1 of `2301.07573v1.pdf`; spelled `Zhaozhi Qian` in `arxiv_meta.xml`, the commented `% \author{Zhaozhi Qian}` at `main.tex` line 29, and the email address.)*
  2. **Bogdan-Constantin Cebere** (`bcc38@cam.ac.uk`) — DAMTP, University of Cambridge
  3. **Mihaela van der Schaar** (`mv472@cam.ac.uk`) — DAMTP, University of Cambridge; The Alan Turing Institute
* **Document Extent:** 14 pages (`2301.07573v1.pdf`: pp. 1–11 main text, 6 tables, 2 figures; pp. 12–14 References with 35 cited entries in `main.bbl`; no appendices).
* **Paper-Claimed URLs (Recorded as Claims Only — Not Fetched in Stage 1):**
  * **GitHub Repository:** `https://github.com/vanderschaarlab/synthcity` (Abstract, Section 3, `arxiv_meta.xml`)
  * **PyPI Package:** `https://pypi.org/project/synthcity/` (Abstract, Section 3, `arxiv_meta.xml`)
  * **Community Mailing List:** `https://forms.gle/rbXnwDUN8zonC8eR8` (Section 6)
  * **External Imputation Tool Referenced:** `https://pypi.org/project/hyperimpute/` (Section 3.2.4, HyperImpute by Jarrett et al., 2022)
* **License:** Not stated anywhere in `2301.07573v1.pdf`, `main.tex`, or `arxiv_meta.xml` (verify in Stage 2).
* **BibTeX Entry:** Saved in [citation.bib](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/04_synthcity/citation.bib).

---

### 1.2 Framework & Paradigm Summary

SynthCity (`synthcity`) is positioned as an open-source Python software platform ("initial beta release", Section 3) providing a unified, modular, composable interface for generating and evaluating synthetic tabular data across diverse data modalities and applied use cases (standard generation, ML fairness, privacy, and cross-domain data augmentation).

#### Supported Data Modalities (Section 3.2 & Table 1)
The paper characterizes a single dataset along two orthogonal axes — **observation pattern** and **feature type** — claiming support for all $3 \times 4 = 12$ combinations (Table 1) as well as multivariate mixed-type datasets:
* **Observation patterns (3):**
  1. **Static:** Snapshot features with no temporal ordering.
  2. **Regular time series:** Observations at regular steps $t \in \{1, 2, \dots, T_i\}$ with series-specific horizon $T_i \in \mathbb{N}^*$, $i \in [N]$ (variable sequence lengths across series explicitly noted).
  3. **Irregular time series:** Observations at irregular timestamps $(t_{i1}, t_{i2}, \dots, t_{iT_i})$ where $t_{ij} \in \mathbb{R}^+$ may differ across series $i \in [N]$.
* **Feature types (4 listed; note Section 3.2.1 prose typo says "following three types" before enumerating four):**
  1. **Continuous:** $x \in [a, b] \subset \mathbb{R}$
  2. **Categorical:** $x \in \mathbb{S}$ (finite category set)
  3. **Integer:** $x \in [a, b] \subset \mathbb{Z}$
  4. **Censored:** $(x, c)$ where $x \in \mathbb{R}^+$ is survival time and $c \in \{0, 1\}$ is the censoring indicator.
* **Composite datasets (Section 3.2.2):** Multiple sub-datasets, currently supporting (1) multiple static datasets (multi-source / multi-domain), (2) a static + regular time-series dataset, and (3) a static + irregular time-series dataset.
* **Metadata (Section 3.2.3):** Supports user-supplied metadata for (1) `sensitive features` (privacy protection), (2) `outcome features` (downstream prediction target), and (3) `domain` (data type and allowed value range).
* **Missing data (Section 3.2.4):** **Explicitly NOT supported** in this release; users must impute missing values externally (e.g., via HyperImpute) prior to passing data to SynthCity.

#### Supported Use Cases (Section 3.3 & Table 2)
1. **Standard data generation:** Learning $\hat{P}(X) \approx P(X)$ (e.g., via Wasserstein distance, KL divergence, likelihood, ELBO). All 19 plugins in Table 2 support standard generation.
2. **ML Fairness:**
   * *Balancing distribution:* Conditional generation $P(X \mid G)$ for underrepresented group(s) $G$ (`TVAE`, `RTVAE`, `CTGAN`, `Survival GAN`, `TimeGAN`, `RadialGAN`).
   * *Causal fairness:* Removing bias via causal DAGs / Fairness Through Unawareness / Demographic Parity / Conditional Fairness (`DECAF` only).
3. **Privacy:**
   * *Differential Privacy (DP):* Formal training-mechanism privacy (`PrivBayes`, `DPGAN`, `PATEGAN`).
   * *Threat Model (TM):* Empirical defense against specific attacks such as membership inference, attribute inference, and re-identification (`ADSGAN`, `Survival GAN`).
4. **Cross-domain augmentation (Multi-source):** Transferring knowledge across multiple sources/domains (`RadialGAN`).

#### Plugin Architecture & Time-Series Generators (Sections 3.1, 3.3, Tables 2–3, Figure 2)
* **API Abstraction (Section 3.1 & Figure 2):**
  * `DataLoader` (`synthcity.plugins.core.dataloader`): Unified container for real input data (static, time series, survival, etc.) plus metadata.
  * `Plugin` / `PlugIn` (`synthcity.plugins`): Generator interface with `.fit()` for training and `.generate()` for sampling (some plugins support conditional generation).
  * `Metrics` (`synthcity.metrics`): Comprehensive evaluation suite across fidelity, utility, and privacy.
  * `Benchmark` (Section 3.1 prose; module path not given): Wrapper automating all four workflow steps to compare multiple generators.
* **All 19 Plugins Listed in Table 2:**
  * *Static (10):* `Bayesian Net`, `NF` (Normalizing Flows), `TVAE`, `RTVAE`, `CTGAN`, `PrivBayes`, `DPGAN`, `PATEGAN`, `ADSGAN`, `DECAF`.
  * *Static (Censored) (4):* `Survival GAN`, `Survival VAE`, `Survival CTGAN`, `Survival NF`.
  * *Time Series — regular, irregular, censored (4):*
    * **`TimeGAN`** — regular & irregular time series; Standard Gen + Fairness (Balance).
    * **`TimeVAE`** — regular & irregular time series; Standard Gen only.
    * **`FourierFlow*`** — **regular time series only** (per Table 2 footnote); Standard Gen only.
    * **`Probabilistic AR*`** — **regular time series only** (per Table 2 footnote); Standard Gen only.
    * *(Caveat: None of the 4 time-series plugins has Privacy DP/TM or Causal Fairness checked in Table 2; furthermore, although the Table 2 row-block label says `Time Series (regular, irregular, censored)`, no dedicated time-series survival plugin is named separately in Table 2.)*
  * *Multi-source (1):* `RadialGAN` (Standard Gen + Fairness Balance).
* **Pluggable Network Architectures & Survival Models (Table 3):**
  * *Static (2):* `Fully connected`, `Residual network`.
  * *Censored (7):* `Weibull AFT`, `Cox PH`, `Random Survival Forest`, `Survival Xgboost`, `Deephit`, `Tenn`, `Date`.
  * *Time Series (12):* `LSTM`, `GRU`, `RNN`, `Transformer`, `MLSTM_FCN`, `TCN`, `InceptionTime`, `InceptionTimePlus`, `XceptionTime`, `ResCNN`, `OmniScaleCNN`, `XCM`.
* **Transported Object / Training Objective / Parameter Count / NFE:** Not applicable at the paper level — SynthCity is a multi-algorithm software library wrapping heterogeneous model families (GANs, VAEs, normalizing flows, Bayesian networks, autoregressive models) and reports zero architectural hyperparameters, parameter counts, or sampling NFEs.

---

### 1.3 Complete Inventory of Tables & Figures

#### Tables (6 total — all taxonomy/capability comparison matrices; 0 empirical results tables)

| Table | PDF Page | LaTeX Label | Extracted CSV | Exact Content Summary |
| :--- | :---: | :--- | :--- | :--- |
| **Table 1** | p. 5 | `tbl:modality` | [table_1.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/04_synthcity/tables_paper/table_1.csv) | $3 \times 4$ matrix of observation patterns (Static, Regular TS, Irregular TS) $\times$ feature types (Continuous, Categorical, Integer, Censored); all 12 cells checked (`√`). |
| **Table 2** | p. 6 | `tab:ref_algorithm` | [table_2.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/04_synthcity/tables_paper/table_2.csv) | 19 SynthCity plugins across 4 modality groups mapped to Standard Gen, Privacy (DP, TM), and Fairness (Balance, Causal); includes footnote restricting `FourierFlow*` and `Probabilistic AR*` to regular TS only. |
| **Table 3** | p. 6 | `tab:architecture` | [table_3.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/04_synthcity/tables_paper/table_3.csv) | Pluggable network architectures and survival models across Static (2), Censored (7), and Time Series (12). |
| **Table 4** | p. 9 | `tab:compare` | [table_4.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/04_synthcity/tables_paper/table_4.csv) | Feature matrix comparing 7 libraries (`Synthcity`, `YData`, `Gretel`, `SDV`, `DataSynthesizer`, `SmartNoise`, `nbsynthetic`) across 5 data modalities and 6 use cases. |
| **Table 5** | p. 10 | `tab:metric` | [table_5.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/04_synthcity/tables_paper/table_5.csv) | Evaluation metrics matrix across the same 7 libraries covering 27 metrics grouped into `Fedelity` [sic] (15; 12 in Synthcity), `Utility` (6; 6 in Synthcity), and `Privacy` (6; 6 in Synthcity). |
| **Table 6** | p. 11 | `tab:algo-compare` | [table_6.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/04_synthcity/tables_paper/table_6.csv) | Algorithm comparison across the same 7 libraries covering 17 generative algorithms (15 checked in Synthcity; `ACTGAN` and `DoppelGANger` in Gretel only). Note: Table 6 is unreferenced in the paper text. |

#### Figures (2 total — both conceptual/workflow diagrams; 0 empirical plots)

See full extraction in [figures_paper.md](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/04_synthcity/figures_paper.md).

| Figure | PDF Page | LaTeX Label | Source File | Type & Summary |
| :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | p. 2 | `fig:1` | `fig/synthcity_Fig1.pdf` | Conceptual diagram mapping Problem Settings (5 Data Modalities + 3 Use Cases) through `Synthcity` to Deep Learning building blocks and Traditional algorithms. |
| **Figure 2** | p. 4 | `fig:2` | `fig/synthcity_Fig2.pdf` | 4-step workflow diagram (`Input real data` + `Metadata` $\to$ `DataLoader` [`synthcity.plugins.core.dataloader`] $\to$ `PlugIn` [`synthcity.plugins`] $\to$ `Synthetic Data` $\to$ `Metrics` [`synthcity.metrics`], with a direct arrow from `DataLoader` to `Metrics`). |

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### 1. Datasets & Raw Sources Mentioned in Paper
* **Zero concrete datasets are loaded, cited, or benchmarked in `arXiv:2301.07573v1`.**
* No public dataset names (e.g., Stocks, Sine, Energy, MIMIC, UK Biobank, Adult, etc.), raw source URLs, row/entity counts, or sequence lengths are given anywhere in the paper.
* Section 5 ("Example usage scenarios", pp. 9–10) presents three **purely conceptual prose illustrations**:
  1. *Section 5.1:* De-biasing electronic health records (EHR) and biobanks to build fairer disease prognostic scores (minority-group augmentation).
  2. *Section 5.2:* Multi-source digital marketing data augmentation for scarce customer segments (e.g., VIP users).
  3. *Section 5.3:* Outsourcing analytics / data science competitions using privacy-preserving synthetic data before evaluating returned models on real data.
* Section 3 (p. 3) mentions regulated tabular domains generically ("healthcare, finance, manufacturing etc.").

#### 2. Data Preprocessing & Loader Abstractions (As Claimed in Paper)
* **Loader abstraction claimed:** Only the base `DataLoader` class (in module `synthcity.plugins.core.dataloader`, per Figure 2) is named in the paper; Section 3.1 states it *"provides a consistent interface for loading and storing different types of input data (e.g. tabular, time series, and survival data)"* and accepts metadata (sensitive features, outcome features, domain bounds/types).
  * **Epistemic note:** Specific subclass names such as `TimeSeriesDataLoader`, `TimeSeriesSurvivalDataLoader`, `GenericDataLoader`, or `SurvivalAnalysisDataLoader` are **NOT mentioned anywhere in `2301.07573v1`**.
* **Missing-value handling:** Explicitly unsupported natively (Section 3.2.4); users are instructed to pre-impute externally (e.g., with `HyperImpute`, Jarrett et al., 2022).
* **Encoding, scaling, windowing, padding, clamping:** **Completely unspecified in the paper text.** Although Section 3.2.1 formally notes bounded domains $x \in [a, b]$ and variable time horizons $T_i$, the paper specifies no scalers (`MinMax`/`Standard`/quantile/VGM), no categorical encoding scheme, no variable-length sequence padding/masking strategy, no irregular timestamp encoding, and no post-generation clamping rules.

#### 3. Split Topology & Authors' Exact Motivation
* **Split Topology Classification:** `N/A — SOFTWARE_LIBRARY_PAPER_NO_EXPERIMENTS` (no canonical dataset split is defined or motivated in the paper).
* **Authors' Motivation & Implicit Workflow Contract:**
  * Because `2301.07573v1` is an initial beta software announcement paper rather than an empirical benchmark study, the authors present no empirical evaluation and therefore provide **no split topology or split motivation**.
  * **Important subtle observation from Figure 2 & Section 3.4:**
    * Figure 2 routes a single `DataLoader` directly into both `PlugIn` (Step 2 training) and `Metrics` (Step 4 evaluation), with no explicit train/test holdout partition depicted.
    * Section 3.4 describes **Utility** as *"the common scenario of train-on-synthetic evaluate-on-real"* (citing Beaulieu-Jones et al., 2019), and Section 5.3 describes training models on synthetic data and evaluating them on real data — which conceptually requires an unseen real evaluation set or CV protocol, yet the paper does not state whether `Metrics` or `Benchmark` enforces a holdout split, k-fold CV, chronological split, or entity-level split (nor how time-series/composite datasets are split).
  * **Stage 2 Audit Target:** Inspect SynthCity's `Benchmark`, `Metrics`, and `DataLoader` implementations in code to determine the exact default split topology, scaler fit scope, and potential data leakage in `synthcity`'s benchmarking API.

#### 4. Evaluation Protocol (All Claimed Metrics)
Section 3.4 and Table 5 claim **24 evaluation metrics** in `synthcity.metrics` grouped under three aspects (exact metric formulas, classifier hyperparameters, train/test fold counts, synthetic sample counts, and seed counts are **not reported** in the paper):
1. **Fidelity (12 claimed in SynthCity; spelled `Fedelity` in Table 5):**
   * *Distributional divergences / statistical tests:* `Jensen-Shannon distance`, `Wasserstein distance`, `KL divergence`, `Max-mean discrepancy`, `KS test`, `Survival Kaplan-Meier dist.`
   * *Sample-level / manifold quality:* `PRDC` (Precision, Recall, Density, Coverage), `Alpha–precision` (note: Alaa et al., 2022 is present in `ref.bib` but uncited in `main.tex`).
   * *Two-sample detection classifiers (real vs. synthetic, citing Snoke et al., 2018):* `Detection: linear`, `Detection: NN`, `Detection: XGB`, `Detection: GMM`.
   * *(Not supported in SynthCity per Table 5: `Total variation distance`, `Skewness`, `Detection: Bayesian` — checked only for SDV.)*
2. **Utility — Train-on-Synthetic, Evaluate-on-Real / TSTR (6 claimed in SynthCity, citing Beaulieu-Jones et al., 2019):**
   * *Downstream tasks mentioned in Section 3.4:* regression, classification, survival analysis.
   * *Table 5 utility evaluators:* `Linear model`, `MLP`, `XGBoost`, `Static survival`, `Time-series`, `Survival time-series`.
   * *(No concrete temporal evaluator architecture, e.g. GRU vs. LSTM vs. Transformer, or metric such as MAE/RMSE/AUROC/C-index is specified in the paper for `Time-series` or `Survival time-series` utility.)*
3. **Privacy (6 claimed in SynthCity):**
   * *Table 5 privacy metrics:* `Correct attribution prob.`, `K-anonymity`, `K-map`, `Delta-presence`, `L-diversity`, `Identifiability score`.
   * *Conceptual attacks discussed in Sections 3.3.3 & 3.4:* membership inference, attribute inference, re-identification attacks.
   * **Note on DCR:** Distance to Closest Record (`DCR`) is **not mentioned** anywhere in the paper text or Table 5.

#### 5. Paper-Claimed Code/Data Availability & Paper-Internal Caveats
* **Claimed availability:** Open-source beta release on GitHub (`https://github.com/vanderschaarlab/synthcity`) and PyPI (`https://pypi.org/project/synthcity/`), described as *"a live project under continuous development"*. No frozen version tag or commit hash is cited in the paper; Tables 4–6 explicitly state *"Comparisons are based on the software versions available at the time of writing."*
* **Paper-internal inconsistencies & caveats discovered during Stage 1:**
  1. **Zero empirical validation:** Despite claiming to be *"a one-stop-shop for SOTA benchmarks"*, the paper contains no benchmark runs, runtime measurements, or quantitative comparisons.
  2. **Table 2 vs. Table 6 plugin mismatch:** Table 2 lists **19** SynthCity plugins (`RTVAE`, `Survival CTGAN`, `Survival NF`, and `TimeVAE` included), whereas Table 6 only checks **15** algorithms for SynthCity — omitting `RTVAE`, `Survival CTGAN`, `Survival NF`, and `TimeVAE` entirely — and uses inconsistent names (`Bayesian Net` vs. `Bayesian Network`, `NF` vs. `Normalizing Flows`, `FourierFlow*` vs. `FourierFlows`, and typo `Survial GAN`).
  3. **Table 6 is never referenced in prose:** Section 4 cites only Table 2 (`\ref{tab:ref_algorithm}`) and Table 5 (`\ref{tab:metric}`), leaving Table 6 (`\ref{tab:algo-compare}`) orphaned in Section 6.
  4. **Internal text/table typos:** First author misspelled `Zhoazhi Qian` on p. 1; Section 3.2.1 states "following three types" before listing four; Table 5 misspells `Fedelity`; Table 6 misspells `Survial GAN`; Table 3 lists survival model `Tenn` (verify exact spelling/meaning in Stage 2).
  5. **Uncited core algorithm papers in `ref.bib`:** `ref.bib` includes BibTeX entries for `yoon2019time` (TimeGAN), `alaa2020generative` (FourierFlows), `xu2019modeling` (CTGAN), `zhang2017privbayes` (PrivBayes), `alaa2022faithful` ($\alpha$-precision), and `jarrett2021time`, none of which are cited in `main.tex` (`main.bbl`); `TimeVAE` and `Probabilistic AR` have no entries in `ref.bib` at all.
  6. **Time-series censoring ambiguity:** Table 1 checks Regular/Irregular time series $\times$ Censored, Table 2 labels the time-series block `Time Series (regular, irregular, censored)`, and Table 5 lists `Survival time-series` utility — yet no time-series survival plugin is explicitly named in Table 2, and irregular/censored support across `TimeGAN`/`TimeVAE` is left to Stage 2 code verification.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, License & Version
* **Official Repository URL:** `https://github.com/vanderschaarlab/synthcity`
* **Branch Audited:** `main`
* **Exact Commit SHA:** `23f322fe381326ed01c41b13d469a06e38cce545` (`2025-06-17 09:40:31 +0100` — `"update decaf pin (#339)"`)
* **Package Version:** `0.2.12` (`src/synthcity/version.py:1`)
* **License:** Apache License 2.0 (`LICENSE:1–201`, `setup.cfg:9`)
* **Build System:** `setuptools>=46.1.0`, `wheel` (`pyproject.toml:3–4`, `setup.py:1–39`, `setup.cfg:1–153`).

---

### 2.2 Data Loaders, Split Construction & Preprocessing / Scaler Fit Scope

#### Concrete `DataLoader` Subclasses (`src/synthcity/plugins/core/dataloader.py`)
The base `DataLoader` (`dataloader.py:26–270`, defaults `train_size: float = 0.8`, `random_state: int = 0` at lines 80–81) has **6 concrete subclasses** dispatched via `create_from_info()` (`dataloader.py:2037–2054`):
1. `GenericDataLoader` (`dataloader.py:272–471`): Static tabular `pd.DataFrame`. `_train_test_split()` (`lines 443–455`) runs `sklearn.model_selection.train_test_split(..., train_size=self.train_size, random_state=self.random_state, stratify=target if target.value_counts().min() > 1)`.
2. `SurvivalAnalysisDataLoader` (`dataloader.py:473–691`): Static censored survival `pd.DataFrame` (rejects `T <= 0`, `lines 528–534`). **Bug (`lines 664–683`):** `.train()` and `.test()` hardcode `random_state=0` in `train_test_split`, ignoring `self.random_state`.
3. `TimeSeriesDataLoader` (`dataloader.py:693–1385`): Accepts `(temporal_data: List[pd.DataFrame], observation_times: List, outcome: Optional[pd.DataFrame], static_data: Optional[pd.DataFrame])` with defaults `train_size=0.8`, `random_state=0`, `seq_offset=0` (`lines 723–736`).
   * **Internal 2D flattening (`sequential_view`, `lines 1245–1305`):** Stores a flattened long-format 2D DataFrame `self.data["seq_data"]` with columns `["seq_id", "seq_time_id", "seq_static_*", "seq_temporal_*", "seq_out_*"]` where static and outcome columns are repeated across every timestep of each sequence. `dataframe()` (`lines 819–820`) and `numpy()` (`lines 822–823`) return this flattened 2D table, and `__len__()` (`lines 848–849`) returns `len(self.data["seq_data"])` (total timestep rows $N \times T$, **not** sequence count $N$).
   * **Split construction (`.train()` / `.test()`, `lines 987–1005`):** Splits unique sequence identifiers `ids = self.ids()` via `train_test_split(ids, train_size=self.train_size, random_state=self.random_state)` — a random 80/20 **entity/sequence-level** split with no stratification (`# TODO: stratify`) and no chronological ordering.
   * **Unseeded `.sample()` bug (`lines 1007–1012`):** Accepts `random_state: int = 0` but ignores it completely, calling `random.sample(ids, count)`.
   * **Hardcoded 5-feature crash & inverted mask bug in `.unpack(as_numpy=True)` (`lines 933–961`):** Allocates `padded_temporal_data = np.zeros((len(temporal_data), longest_observation_seq, 5))` and `mask = np.ones((..., 5), dtype=bool)` (`lines 935–938`) — **hardcoding 5 temporal features**, crashing on any `TimeSeriesDataLoader` whose temporal feature count $D \neq 5$. Additionally, `observation_times` uses `mask=[True]*len(ot) + [False]*(...)` (`lines 954–955`), inverting NumPy `MaskedArray`'s convention (`True` = masked/invalid) relative to `temporal_data` (`False` = valid, `lines 941–943`).
   * **Padding & masking (`lines 1036–1242`):** `pad_and_mask()` pads shorter sequences to `max_window_len`, appends binary `masked_<feat>` columns when NaNs exist, and fills NaNs with `0` (`line 1155`).
4. `TimeSeriesSurvivalDataLoader(TimeSeriesDataLoader)` (`dataloader.py:1387–1588`): Stores `(T, E)` as `outcome` (`"time_to_event"`, `"event"`), defaults `time_horizons` to `np.linspace(T.min(), T.max(), num=5)[1:-1]` (`lines 1440–1441`). Splits unique `ids` via `train_test_split(ids, train_size=self.train_size, random_state=self.random_state, stratify=self.data["outcome"][self.event_col])` (`lines 1566–1587`). Overrides `unpack(as_numpy=True)` (`lines 1545–1552`) to return `dtype=object` arrays (avoiding the hardcoded-5 crash).
5. `ImageDataLoader` (`dataloader.py:1590–1803`): Image tensor/PIL loader (not in paper).
6. `Syn_SeqDataLoader` (`dataloader.py:1805–2033`): Sequential CART/tree synthesis loader (`syn_seq`, post-paper) using contiguous slice splits (`iloc[:ntrain]` / `iloc[ntrain:]`, `lines 1991–1999`) and native missingness marker `MISSING_MARKER = -999999999` (`src/synthcity/plugins/core/models/syn_seq/syn_seq_preprocess.py:37`).

#### Encoding, Scaling & Leakage Audit
* **Plugin-level encoding (`src/synthcity/plugins/core/plugin.py:234–235`, `src/synthcity/plugins/core/models/tabular_encoder.py:57–545`):**
  * `Plugin.fit()` calls `X, self._data_encoders = X.encode()` (`dataloader.py:213–245`, applying `LabelEncoder` to object/bool/cardinality$<15$ columns and `DatetimeEncoder` to datetime columns) on whatever `X` is passed to `.fit()` (`X.train()` inside `Benchmarks.evaluate()` line 203).
  * `TabularEncoder` (`tabular_encoder.py:57–292`) models continuous columns via `BayesianGMM` (VGM mode-specific normalization, default `n_components=10`, overridden to `20` in `TimeGANPlugin`/`TimeVAEPlugin`) and discrete columns (cardinality $\le 10$ via `discrete_columns`) via `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
  * `TimeSeriesTabularEncoder` (`tabular_encoder.py:330–545`) fits a `TabularEncoder` on static columns, a `TabularEncoder` on flattened `(N*T, D_t)` temporal observations (`lines 362–368`), and a `MinMaxScaler` on `observation_times` (`lines 371–373`).
  * Inside `Benchmarks.evaluate()`, plugin encoders fit strictly on `X.train()` — **no plugin-level scaler leakage**.
* **Severe Upstream & Evaluator Leakage Found:**
  1. **`GoogleStocksDataloader.load()` (`src/synthcity/utils/datasets/time_series/google_stocks.py:41, 45`):** Fits `MinMaxScaler().fit_transform()` on the **entire** time series (`T` and `df`) prior to window creation and train/test splitting.
  2. **`PBCDataloader._load_pbc_dataset()` (`src/synthcity/utils/datasets/time_series/pbc.py:84, 95, 106`):** Fits `LabelEncoder`, `SimpleImputer(strategy="mean")`, and `StandardScaler` on the **entire** 1,945-row dataset prior to train/test splitting.
  3. **`Metrics.evaluate()` (`src/synthcity/metrics/eval.py:208–228`):** Explicitly concatenates `X_gt`, `X_syn`, `X_train`, `X_ref_syn`, and `X_augmented` into `all_df` (`lines 208–216`) to fit shared `LabelEncoder`/`DatetimeEncoder` across train, test, and synthetic splits.
  4. **`DomiasMIA._evaluate()` (`src/synthcity/metrics/eval_privacy.py:481–490`):** Concatenates `X_train` and `X_gt` into `all_real_data` to fit its Gaussian prior `normal_func_feat`.
  5. **`WassersteinDistance._evaluate()` (`eval_statistical.py:389`) and `AlphaPrecision._normalize_covariates()` (`eval_statistical.py:676`):** Fit `MinMaxScaler` on `X_gt` (the held-out test set in `Benchmarks.evaluate`).

---

### 2.3 Implemented Plugins & Time-Series Generators

#### Full Plugin Inventory (29 plugins across 6 folders in `src/synthcity/plugins/`)
* `generic/` (13): `arf`, `bayesian_network`, `ctgan`, `ddpm`, `dummy_sampler`, `goggle`, `great`, `marginal_distributions`, `nflow`, `rtvae`, `syn_seq`, `tvae`, `uniform_sampler`.
* `privacy/` (6): `adsgan`, `aim`, `decaf`, `dpgan`, `pategan`, `privbayes`.
* `survival_analysis/` (4): `survae`, `survival_ctgan`, `survival_gan`, `survival_nflow`.
* `time_series/` (3): **`fflows`**, **`timegan`**, **`timevae`**.
* `domain_adaptation/` (1): `radialgan`.
* `images/` (2): `image_adsgan`, `image_cgan`.
* **`Probabilistic AR` (claimed in paper Tables 2 & 6) DOES NOT EXIST** anywhere in the repository.

#### Deep Forensic Audit of the 3 Time-Series Plugins (`src/synthcity/plugins/time_series/`)
All three accept both `X.type() == "time_series"` and `X.type() == "time_series_survival"` (`plugin_timegan.py:266`, `plugin_timevae.py:233`, `plugin_fflows.py:170`), unpack via `X.unpack(pad=True)`, and generate via `Plugin._safe_generate_time_series()` (`plugin.py:431–490`). **None is a standalone faithful copy of its original paper:**

1. **`timegan` (`plugin_timegan.py:30–440`, `ts_tabular_gan.py:18–323`, `ts_gan.py:22–845`):**
   * *Architecture:* Two-stage composite model. Stage 1 (`TimeSeriesTabularGAN` $\to$ `TimeSeriesGAN`) uses `TimeSeriesTabularEncoder(max_clusters=20)`, an MLP `static_generator` (`ts_gan.py:171`), an MLP `observation_times_generator` (`line 190`, `tanh` output), `TimeSeriesModel` networks for `temporal_embedder`, `temporal_recovery`, `temporal_generator`, `temporal_supervisor`, and `discriminator` (`lines 226–287`), plus an MLP `discriminator_horizons` (`line 289`). Stage 2 fits a separate supervised `TimeSeriesModel(task_type="regression")` (`plugin_timegan.py:343–373`) predicting `outcome` from `(static, temporal, observation_times)`.
   * *Defaults:* `n_iter=1000`, `batch_size=64`, `mode="RNN"`, `generator_n_layers_hidden=2`, `generator_n_units_hidden=150`, `discriminator_n_layers_hidden=3`, `discriminator_n_units_hidden=300`, `generator_lr=1e-3`, `discriminator_lr=1e-3`, `gamma_penalty=1`, `moments_penalty=100`, `embedding_penalty=10`, `use_horizon_condition=True`, `dataloader_sampling_strategy="imbalanced_time_censoring"` (uses `ImbalancedDatasetSampler` on `(E, BinEncoder(T))` for `time_series_survival`, `lines 285–294`). Supports conditional generation (`cond`, `static_data`, `observation_times`).
   * *Backbones (`src/synthcity/plugins/core/models/ts_model.py:30–43`):* All 12 paper Table 3 backbones exist (`LSTM`, `GRU`, `RNN`, `Transformer`, `MLSTM_FCN`, `TCN`, `InceptionTime`, `InceptionTimePlus`, `XceptionTime`, `ResCNN`, `OmniScaleCNN`, `XCM`), with 9 imported from `tsai` (`ts_model.py:11–19`).

2. **`timevae` (`plugin_timevae.py:25–347`, `ts_tabular_vae.py:18–271`, `ts_vae.py:22–603`):**
   * *Architecture:* Two-stage composite model (`TimeSeriesTabularVAE` $\to$ `TimeSeriesVAE` + separate `TimeSeriesModel` for `outcome`). `TimeSeriesEncoder` (`ts_vae.py:55–138`) encodes static and horizons via MLPs and temporal via `TimeSeriesModel`; `TimeSeriesDecoder` (`lines 141–222`) decodes static, horizons, and temporal.
   * *Defaults:* `n_iter=1000`, `batch_size=64`, `lr=1e-3`, `mode="LSTM"`, `decoder_n_layers_hidden=2`, `decoder_n_units_hidden=150`, `encoder_n_layers_hidden=3`, `encoder_n_units_hidden=300`, `loss_factor=2`, `encoder_max_clusters=20`. Does **not** support `cond`.
   * *Code quality / maintenance flags:* **Zero unit tests** (`tests/plugins/time_series/` only contains `test_timegan.py` and `test_fflows.py`), **zero tutorials**, omitted from `README.md:352–357`, contains unused dead GAN parameters (`gamma_penalty`, `moments_penalty`, `embedding_penalty` at `plugin_timevae.py:147–149`), declares unused `encoder_n_iter` in `hyperparameter_space()` (`line 223`), and defines an unused dummy `LatentODE` MLP (`ts_vae.py:22–53`) that ignores `observation_times`.

3. **`fflows` (`plugin_fflows.py:31–292`):**
   * *Architecture:* Wraps external package `fflows.FourierFlow` (`line 11`, defaults `n_iter=500`, `batch_size=128`, `lr=1e-3`, `n_units_hidden=100`, `n_flows=10`, `FFT=True`, `flip=True`, `normalize=False`, `encoder_max_clusters=10`) for temporal features, an **independent** static plugin (`static_model="ctgan"`, `line 137`) trained on `[static, observation_times]`, and a separate `TimeSeriesModel` for `outcome`.
   * *Irregular/censored handling:* Uses `X.unpack(pad=True)` and is unit-tested on variable-length `SineDataloader(with_missing=True)` and `PBCDataloader` (`tests/plugins/time_series/test_fflows.py:70, 108`), contradicting the paper's "regular time series only" restriction.
   * *Critical Timestamp Double-Unscaling Bug (`plugin_fflows.py:181–190` vs. `235–253`):* `_fit()` fits `self.temporal_encoder` (`MinMaxScaler` on `observation_times`) but trains `static_model` on **raw (unencoded)** `observation_times` (`line 188`). `_generate()` then passes `static_model`'s raw-scale output as `observation_times_enc` into `self.temporal_encoder.inverse_transform_temporal()` (`line 251`), applying `MinMaxScaler.inverse_transform()` a second time!

#### Survival Models (`src/synthcity/plugins/core/models/survival_analysis/` & `time_series_survival/`)
* Static survival models (`survival_analysis/__init__.py:4–9`): Only **4** exist (`WeibullAFTSurvivalAnalysis`, `CoxPHSurvivalAnalysis`, `DeephitSurvivalAnalysis`, `XGBSurvivalAnalysis`). Paper Table 3's **`Random Survival Forest`, `Tenn`, and `Date` do NOT exist.**
* Time-series survival evaluators (`time_series_survival/`): 3 exist (`DynamicDeephitTimeSeriesSurvival`, plus `CoxTimeSeriesSurvival` and `XGBTimeSeriesSurvival` which both first train a `DynamicDeephitTimeSeriesSurvival` GRU embedding extractor, `ts_surv_coxph.py:53–88`, `ts_surv_xgb.py:63–108`).

---

### 2.4 Benchmark & Evaluation Code Forensic Audit

#### `Benchmarks.evaluate()` (`src/synthcity/benchmark/__init__.py:49–325`)
* **Defaults:** `repeats=3`, `n_eval_folds=5`, `synthetic_size=None`, `task_type="classification"`, `synthetic_cache=True`, `use_metric_cache=True`.
* **Seeding & Caching (`lines 158–166`):** Shuffles `repeats_list = list(range(repeats))`, calls `enable_reproducible_results(repeat)` (seeds `numpy`, `torch`, `random` in `utils/reproducibility.py:9–18`), and injects `kwargs["random_state"] = repeat`.
* **Split Execution (`lines 203, 297–308`):**
  * Always trains the generator on `X.train()` (`line 203`) — even when an explicit `X_test` argument is provided, 20% of `X` is silently discarded!
  * Generates `X_syn` (`line 212`) and a second sample `X_ref_syn` for DOMIAS (`line 231`), then calls `Metrics.evaluate(X_test if X_test is not None else X.test(), X_syn, X.train(), X_ref_syn, X_augmented, ...)`.
* **Catastrophic $T\times$ Sequence Over-Generation Bug when `synthetic_size=None` (`plugin.py:339–340, 483–486`):** `Plugin.generate()` defaults `count = self.data_info["len"]`. For `TimeSeriesDataLoader`, `len` is total rows $N_{\text{train}} \times T$, whereas `_safe_generate_time_series()` loops until `len(data_synth[id_col].unique()) >= count` — generating **$T\times$ too many sequences** unless the user overrides `synthetic_size`!

#### `Metrics.evaluate()` (`src/synthcity/metrics/eval.py:109–286`) & Individual Evaluators
* **Registered `standard_metrics` (`eval.py:63–103`, 34 classes across 5 groups):**
  * `sanity` (5): `data_mismatch`, `common_rows_proportion`, `nearest_syn_neighbor_distance` (min-max normalized 1-NN distance in `[0, 1]`, `eval_sanity.py:168–171`), `close_values_probability`, `distant_values_probability`.
  * `stats` (10): `jensenshannon_dist`, `chi_squared_test`, `inv_kl_divergence`, `ks_test`, `max_mean_discrepancy`, `wasserstein_dist`, `prdc`, `alpha_precision`, `survival_km_distance`, `fid` (images only). *(`feature_corr` is advertised in docstrings `eval.py:141` & `benchmark/__init__.py:83` but not implemented.)*
  * `performance` (7): `linear_model`, `mlp`, `xgb`, `linear_model_augmentation`, `mlp_augmentation`, `xgb_augmentation`, `feat_rank_distance`.
  * `detection` (4): `detection_xgb`, `detection_mlp`, `detection_gmm`, `detection_linear`.
  * `privacy` (8): `delta-presence`, `k-anonymization`, `k-map`, `distinct l-diversity`, `identifiability_score`, `DomiasMIA_BNAF`, `DomiasMIA_KDE`, `DomiasMIA_prior`. *(`Correct attribution prob.` from paper Table 5 does NOT exist; `DataLeakage{MLP,XGB,Linear}` in `eval_attacks.py` exist on disk but are NOT registered in `standard_metrics`.)*
* **Silent 2D Flattening & `seq_id` Leakage for Time Series:**
  * Every metric in `eval_statistical.py`, `eval_detection.py`, `eval_sanity.py`, and `eval_privacy.py` calls `X.dataframe()` or `X.numpy()`, operating directly on `TimeSeriesDataLoader`'s flattened `(N*T) × (2 + D_s + D_t + D_o)` 2D table `seq_data` — destroying all sequential/autocorrelation structure and **treating integer `seq_id` and `seq_time_id` as ordinary numeric features**.
  * Because `X.test()` retains a random subset of original `seq_id`s while `_safe_generate_time_series` assigns synthetic `seq_id`s starting at `0, 1, ...` (and up to `N_train * T - 1` when `synthetic_size=None`), detection classifiers and distance metrics can trivially distinguish real vs. synthetic via `seq_id` alone.
  * `DetectionEvaluator._evaluate_detection_generic()` (`eval_detection.py:94–97`) runs row-wise `StratifiedKFold`, splitting different timesteps of the **same sequence** across detector train and test folds.
  * `Metrics.evaluate()` (`eval.py:231, 279–280`) computes `eval_cnt = min(len(X_gt), len(X_syn))` (row counts) and passes it to `X_gt.sample(eval_cnt)` / `X_syn.sample(eval_cnt)` (which interpret `eval_cnt` as sequence counts and ignore `random_state`).
* **Double Train/Test Split Bug in `PerformanceEvaluator` (`eval_performance.py:176–177, 373–379, 508–515`):**
  * When invoked from `Benchmarks.evaluate()`, `X_gt` is already `X.test()` (20% of data). `PerformanceEvaluator` then calls `X_gt.train()` (16% of data, mislabeled `"id"` / `"data seen by the generator"`) and `X_gt.test()` (only **4% of data**, `"ood"`), running $K$-fold CV on just 16% of data for the real baseline `gt`!
* **Broken `task_type="time_series"` Performance Metrics:**
  * `PerformanceEvaluatorXGB.evaluate()` (`eval_performance.py:709`), `PerformanceEvaluatorLinear.evaluate()` (`line 765`), `FeatureImportanceRankDistance.evaluate()` (`line 1140`), and `PerformanceEvaluator.evaluate_default()` (`line 631`) all raise `RuntimeError("Unuspported task type time_series")`. `ScoreEvaluator._safe_evaluate()` (`scores.py:34–40`) catches `BaseException` silently and drops failed metrics from the output table.
  * Only `PerformanceEvaluatorMLP.evaluate()` (`eval_performance.py:904–915`) handles `task_type="time_series"`, hardcoding `TimeSeriesModel(task_type="regression", mode="RNN")` scored via `r2_score` (`line 410`) even for binary classification outcomes (e.g., `SineDataloader`), and calling `X.unpack(as_numpy=True)` (which crashes if $D \neq 5$!).
  * `SurvivalKMDistance._evaluate()` (`eval_statistical.py:779–786`) rejects `time_series_survival` (only accepts static `survival_analysis`).
* **Additional Metric Implementation Bugs:**
  * `IdentifiabilityScore._compute_scores()` (`eval_privacy.py:351–363`): computes entropy feature weights `W[i] = compute_entropy(...)` and then immediately overwrites them with `W = np.ones_like(W)` (`line 359`), disabling ADS-GAN's entropy weighting.
  * `JensenShannonDistance._evaluate_stats()` (`eval_statistical.py:329–330`): adds `+1` to normalized `[0, 1]` probability histograms before calling `scipy.spatial.distance.jensenshannon`, diluting distribution differences by ~11× (for 10 bins).

---

### 2.5 Built-In Time-Series Datasets & Tutorials

Bundled directory `src/synthcity/utils/datasets/time_series/data/` contains only an empty `__init__.py`; CSV datasets are downloaded at runtime via `requests.get(URL, timeout=5)`. Live URL verification performed on `2026-12-28`:

| Dataloader & Path | Source URL & Live Status | Exact Dimensions | Critical Pipeline / Leakage Findings |
| :--- | :--- | :--- | :--- |
| **`GoogleStocksDataloader`** (`utils/datasets/time_series/google_stocks.py:12–82`) | `https://raw.githubusercontent.com/PacktPublishing/Learning-Pandas-Second-Edition/master/data/goog.csv` — **HTTP 200 LIVE** | **61 rows** (`12/19/2016`–`3/17/2017`), 5 numeric features (`Open, High, Low, Close, Volume`); default `seq_len=10` $\to$ **50 overlapping windows** | **4 stacked bugs:** (1) `df.values[::-1]` (`line 34`) reverses already-ascending chronological dates into descending order; (2) full-dataset `MinMaxScaler` on `T` and `df` before split (`lines 41, 45`); (3) unseeded `np.random.permutation` of overlapping windows (`line 62`); (4) **`outcome` (`Open_next`) is NEVER permuted by `idx`** (`lines 62–68, 81`), decoupling every label from its sequence! |
| **`PBCDataloader`** (`utils/datasets/time_series/pbc.py:13–198`) | `https://raw.githubusercontent.com/autonlab/auton-survival/cf583e598ec9ab92fa5d510a0ca72d46dfe0706f/dsm/datasets/pbc2.csv` — **HTTP 200 LIVE** | **1,945 rows**, **312 unique patients** (`id`), 1 static (`sex`), 14 temporal features, irregular `time = years - year`, event `status2` | Global `LabelEncoder` (`line 84`), `SimpleImputer(mean)` (`line 95`), and `StandardScaler` (`line 106`) fit across all 1,945 rows prior to train/test split. |
| **`SineDataloader`** (`utils/datasets/time_series/sine.py:9–96`) | Synthetic (no network) | Default `no=100`, `seq_len=10`, `temporal_dim=5`, `static_dim=4`, random binary outcome | Unseeded `np.random.*`; optional `with_missing=True` generates variable lengths in `[2, seq_len)`. |

* **Time-Series Tutorials:** `tutorials/tutorial4_time_series.ipynb` (PBC2 + `TimeSeriesSurvivalDataLoader`, benchmarks `adsgan` vs `timegan` with `synthetic_size=1000`, `repeats=2`), `tutorials/tutorial6_time_series_data_preparation.ipynb` (simulated 200 subjects × 10 obs), `tutorials/tutorial9_dealing_with_missing_data.ipynb` (confirms missingness crashes `ctgan` without `HyperImpute`), and `tutorials/plugins/time_series/plugin_{timegan,fourier_flows,ctgan(generic)}.ipynb` (all run `GoogleStocksDataloader` with `n_iter=50`, `repeats=2`, and `metrics={"detection": ["detection_mlp"]}` only). No tutorial exists for `timevae`.

---

### 2.6 Dependencies & Build Risk (`setup.cfg`, `prereq.txt`, `.github/workflows/`)
* **Supported Python Matrix:** `setup.cfg:32` declares `python_requires = >=3.9`, but CI (`.github/workflows/test_full.yml`, `test_pr.yml`) only tests Python `["3.9", "3.10", "3.11"]`.
* **Severe Legacy Version Ceiling Traps (`setup.cfg:34–68`, `prereq.txt:1–4`):**
  * `torch>=2.1, <2.3` (`# Max due to tsai, min due to opacus`) — **blocks Python 3.13 (no PyTorch 2.2 wheels)** and modern PyTorch 2.4–2.6 CUDA stacks.
  * `numpy>=1.20, <2.0` — incompatible with NumPy 2.x.
  * `transformers<4.33.0` + `accelerate<0.20.4` (`# Required by great plugin while transformers >4.33.0 is not compatible with torch <2.5`).
  * `fastcore<1.8` + `fastai<2.8` (forced by `tsai`).
  * `lifelines>=0.29.0, <0.30.0` (due to `xgbse`), `opacus>=1.3, <1.5.4`, `networkx>2.0,<3.0`, `xgboost<3.0.0`, `pgmpy<1.0`.
  * `pykeops` (`setup.cfg:59`) — requires native C++/LLVM/CUDA JIT compilation.
  * `pydantic>=2.0` (`setup.cfg:50`) paired with legacy v1 `@validate_arguments` decorators throughout the codebase.
  * Monolithic `install_requires` installs `monai`, `be-great`, `transformers`, `opacus`, `pykeops`, `fflows`, `tsai`, `fastai`, `pgmpy`, `pycox`, `xgbse`, `decaf-synthetic-data`, `redis`, `shap`, and `optuna` unconditionally even for minimal time-series usage.
* **macOS OpenMP Deadlock Risk (Explicitly Documented in CI):**
  * `.github/workflows/test_full.yml:16`: `# TODO: Add MacOS back, currently hanging until timeout for unknown reason`.
  * `.github/workflows/test_pr.yml:50–65`: requires `brew install libomp`, explicit `LDFLAGS`/`CPPFLAGS`/`DYLD_LIBRARY_PATH`/`OMP_PATH`, `OMP_NUM_THREADS=2` (`"Critical for macOS else it can hang without error"`), and `MACOSX_DEPLOYMENT_TARGET=10.13`.
* **Local Environment Check:** Workspace base Python is `3.9.6` without `torch` installed; running SynthCity requires a dedicated legacy Python 3.10–3.11 venv pinned to `torch==2.2.x` + `numpy<2.0` (smoke test not executed in this audit).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim — `arXiv:2301.07573v1`) | Stage 2 (Repo Reality — `23f322fe`, v0.2.12) | Severity / Impact |
| :--- | :--- | :--- | :--- |
| **Time-Series Plugins** | Table 2 lists 4 plugins (`TimeGAN`, `TimeVAE`, `FourierFlow*`, `Probabilistic AR*`); Table 6 omits `TimeVAE`; footnote restricts `FourierFlow*` and `Probabilistic AR*` to regular TS only. | Only **3** plugins exist in `src/synthcity/plugins/time_series/`: `timegan`, `timevae`, `fflows`. **`Probabilistic AR` DOES NOT EXIST.** `timevae` has zero tests/tutorials/README entry and dead GAN kwargs (`plugin_timevae.py:147–149,223`). `fflows` runs on irregular/censored TS via `pad=True` (`test_fflows.py:70,108`), contradicting "regular only", but double-unscales `observation_times` (`plugin_fflows.py:188,251`). | **CRITICAL** — Claimed baseline missing; released TS generators are custom two-stage wrappers, not canonical TimeGAN/TimeVAE. |
| **Total Plugin Roster** | Table 2 claims 19 plugins across Static, Static Censored, Time Series, Multi-source. | 29 plugins exist: 18 of 19 paper plugins (missing `Probabilistic AR`) + 11 post-paper plugins (`arf`, `ddpm`, `goggle`, `great`, `syn_seq`, `aim`, `image_adsgan`, `image_cgan`, `dummy_sampler`, `marginal_distributions`, `uniform_sampler`). | Moderate (expected live-repo drift; 1 paper claim missing). |
| **Survival Models & Backbones** | Table 3 claims 7 survival models (`Weibull AFT`, `Cox PH`, `Random Survival Forest`, `Survival Xgboost`, `Deephit`, `Tenn`, `Date`) and 12 TS backbones. | All 12 TS backbones exist (`ts_model.py:30–43`), but only **4** static survival models exist (`survival_analysis/__init__.py:4–9`). **`Random Survival Forest`, `Tenn`, and `Date` DO NOT EXIST.** 3 TS survival evaluators exist (`DynamicDeephit`, `CoxTS`, `XGBTS`). | **HIGH** — 3 of 7 claimed survival models absent. |
| **Loader & API Naming** | Only base `DataLoader`, `Plugin`/`PlugIn`, `Metrics`, `Benchmark` named (no subclass names). | 6 concrete subclasses (`GenericDataLoader`, `SurvivalAnalysisDataLoader`, `TimeSeriesDataLoader`, `TimeSeriesSurvivalDataLoader`, `ImageDataLoader`, `Syn_SeqDataLoader`); class is `Benchmarks` (plural, `benchmark/__init__.py:46`). | Minor (API specificity omitted from paper). |
| **Missing-Data Support** | Section 3.2.4 states missing data is unsupported natively and requires external imputation (e.g., HyperImpute). | Still true for core tabular/TS GAN/VAE plugins (`tutorial9`), **except** `TimeSeriesDataLoader.pad_and_mask()` (`dataloader.py:1138–1242`) adds binary `masked_*` indicators + zero-fill, and post-paper `syn_seq` / `Syn_SeqDataLoader` handles NaNs via `MISSING_MARKER = -999999999`. | Minor (post-paper addition + temporal padding nuance). |
| **Split Topology & Double-Splitting** | Paper defines no splits; Fig. 2 routes a single `DataLoader` into both `PlugIn` and `Metrics` with no holdout shown. | `Benchmarks.evaluate()` splits 80/20 via `X.train()` / `X.test()` (`benchmark/__init__.py:203,298`), but **always splits `X` even when `X_test` is passed**, and `PerformanceEvaluator` **re-splits `X_gt = X.test()` 80/20 AGAIN** (`eval_performance.py:176–177,373–379,508–515`), leaving 16% for CV real baseline and 4% for `syn_ood`. `SurvivalAnalysisDataLoader` hardcodes `random_state=0` (`dataloader.py:667,678`). | **CRITICAL** — Severe evaluation distortion in `Benchmarks.evaluate()`. |
| **Evaluation Metrics Roster** | Table 5 claims 24 metrics in SynthCity (12 Fidelity, 6 Utility, 6 Privacy including `Correct attribution prob.`). No DCR mentioned. | 34 metrics registered in `eval.py:63–103`: **`Correct attribution prob.` DOES NOT EXIST**; docstring-listed `feature_corr` does NOT exist; `eval_attacks.py` (`DataLeakage*`) is unregistered. Extra metrics added: 5 `sanity` (incl. min-max normalized `nearest_syn_neighbor_distance`), `chi_squared_test`, `fid`, 3 augmentation utility, `feat_rank_distance`, 3 `DomiasMIA_*`. | **HIGH** — Claimed privacy metric missing; silent failures hidden by `ScoreEvaluator`. |
| **Time-Series Metric Validity** | Paper claims full fidelity, utility (`Time-series`, `Survival time-series`), and privacy evaluation for time series. | Statistical, detection, sanity, and privacy metrics silently flatten `TimeSeriesDataLoader` to 2D `seq_data` including **`seq_id`**, leaking IDs and destroying temporal dynamics. `PerformanceEvaluatorXGB`/`Linear`/`FeatureImportanceRankDistance`/`evaluate_default` **crash on `task_type="time_series"`** (`eval_performance.py:631,709,765,1140`). `PerformanceEvaluatorMLP` hardcodes regression `r2_score` and calls `unpack(as_numpy=True)` which **crashes if $D \neq 5$** (`dataloader.py:936`). `Plugin.generate(count=None)` generates **$T\times$ too many sequences** (`plugin.py:339–340,486`). `IdentifiabilityScore` zeros out entropy weights (`eval_privacy.py:359`); `JS` adds `+1` to normalized probabilities (`eval_statistical.py:329–330`). | **CRITICAL** — Time-series evaluation harness is methodologically broken. |
| **Datasets & Preprocessing** | Zero datasets evaluated in paper. | Built-in `GoogleStocksDataloader` is a **61-row** PacktPublishing excerpt reversed into anti-chronological order with global `MinMaxScaler` leakage and **unpermuted `outcome` labels** (`google_stocks.py:34,41,45,62–81`). `PBCDataloader` leaks global `LabelEncoder`/`SimpleImputer`/`StandardScaler` (`pbc.py:84,95,106`). `Metrics.evaluate()` fits encoders on `concat(X_gt, X_syn, X_train, ...)` (`eval.py:208–216`). | **CRITICAL** — Built-in Stocks loader is corrupted; PBC has global scaling leakage. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

1. **Does DISB need SynthCity's exact split or benchmark harness for a fair head-to-head comparison?**
   * **No.** `arXiv:2301.07573v1` publishes **zero empirical benchmark results**, so there are no published SynthCity metrics to match. Its built-in `GoogleStocksDataloader` (61 rows, $W=10$, reversed dates, misaligned labels) is entirely distinct from and incompatible with the standard 3,685-row $W=24$ Stocks benchmark (`P01`). Likewise, SynthCity's `TimeGAN`, `TimeVAE`, and `FourierFlows` plugins are heavily altered two-stage composite wrappers rather than canonical upstream baselines (which are audited directly in Papers #28 and #29).

2. **Does SynthCity's split/preprocessing/evaluation contain methodological flaws requiring avoidance or a clean leak-free alternative?**
   * **Yes — multiple disqualifying flaws verified in code:**
     * Flattening 3D time series to 2D `seq_data` with raw `seq_id` included as a feature in statistical/detection/privacy metrics, plus row-wise `StratifiedKFold` splitting timesteps of the same trajectory across detector folds.
     * $T\times$ sequence over-generation bug under default `synthetic_size=None` (`plugin.py:339–340,486`), making real vs. synthetic `seq_id` ranges disjoint.
     * Double 80/20 splitting (`Benchmarks.evaluate` $\to$ `PerformanceEvaluator`), evaluating real CV on 16% of data and `syn_ood` on 4%.
     * Hardcoded 5-feature crash in `TimeSeriesDataLoader.unpack(as_numpy=True)` (`dataloader.py:936`) and crashes in `PerformanceEvaluatorXGB`/`Linear` on `task_type="time_series"`.
     * Corrupted `GoogleStocksDataloader` (reversed dates + unpermuted `outcome` + global `MinMaxScaler`) and global scaling/imputation leakage in `PBCDataloader` and `Metrics.evaluate()`.
     * Metric implementation bugs (`IdentifiabilityScore` overwriting entropy weights `W=1`; `JensenShannonDistance` `+1` probability dilution; `fflows` timestamp double-unscaling).
     * Severe legacy dependency pins (`torch<2.3`, `numpy<2.0`, `transformers<4.33.0`, `pykeops`, macOS OpenMP hangs).

3. **Exact DISB Packing Contract & Role in Paper 4:**
   * **Packing Contract:** `N/A — EXCLUDED_HARNESS`. Do **not** build a SynthCity pipeline under `paper4_repro_bench/pipelines/` and do **not** run DISB through `synthcity.benchmark.Benchmarks`.
   * **Paper 4 Positioning:** Cite SynthCity (`arXiv:2301.07573v1`) as a **Category A related framework / ecosystem reference** in Related Work, documenting why Paper 4 evaluates on dedicated sequence-aware, leak-free pipelines (`P01`–`P05`) rather than SynthCity's flattened 2D harness. If sample-level fidelity/privacy concepts popularized alongside SynthCity ($\alpha$-precision / $\beta$-recall / PRDC) are desired as auxiliary metrics, implement standalone, leak-free sequence-level versions outside SynthCity's `torch<2.3` dependency stack.

---

## Stage 5: Reproducibility Verdict (Per Experiment / Component)

| Paper / Component | Dataset & Task | Verdict | Evidence & Blocking / Caveat Summary |
| :--- | :--- | :--- | :--- |
| **SynthCity Paper (`arXiv:2301.07573v1`)** | Paper Empirical Benchmarks (All Modalities / Tasks) | **`BLACK_BOX_AVOID`** | Paper publishes **zero empirical experiments, datasets, splits, or numeric tables**. Claimed `Probabilistic AR`, `Correct attribution prob.`, and 3 survival models (`Random Survival Forest`, `Tenn`, `Date`) do not exist in commit `23f322fe`. |
| **SynthCity Repo (`v0.2.12`, `23f322fe`)** | `GoogleStocksDataloader` (61 rows, $W=10$) — Time-Series Generation & `Benchmarks.evaluate` | **`BLACK_BOX_AVOID`** | Unresolvable data/evaluator corruption: 61-row PacktPublishing CSV reversed into descending order (`google_stocks.py:34`), global `MinMaxScaler` leakage (`lines 41,45`), **`outcome` never permuted with shuffled windows** (`lines 62–68,81`), flattened 2D `seq_id` leakage, double-splitting, $T\times$ over-generation on default `synthetic_size=None`, and `PerformanceEvaluatorXGB`/`Linear` crashes on `task_type="time_series"`. |
| **SynthCity Repo (`v0.2.12`, `23f322fe`)** | `PBCDataloader` (1,945 rows, 312 patients) — Time-Series Survival Tutorial (`tutorial4`, `timegan` / `fflows`) | **`ALMOST_SURELY_REPRODUCIBLE`** | Live public CSV (HTTP 200), working plugins & CI tests (`test_timegan.py`, `test_fflows.py`), but requires: (1) legacy Python 3.9–3.11 venv with `torch>=2.1,<2.3`, `numpy<2.0`, `fastai<2.8`, `transformers<4.33.0`, and macOS `libomp` + `OMP_NUM_THREADS=2` (not smoke-tested in this audit); (2) explicit `synthetic_size` to avoid $T\times$ over-generation; and (3) fixing global scaling/imputation leakage in `pbc.py:84–106` & `fflows` timestamp double-unscaling (`plugin_fflows.py:188,251`). **Excluded from Paper 4 benchmarks due to harness flaws.** |
| **SynthCity Repo (`v0.2.12`, `23f322fe`)** | `SineDataloader` (synthetic, $N=100, W=10, D=5$) — Toy Time-Series Demo (`timegan` / `timevae` / `fflows`) | **`ALMOST_SURELY_REPRODUCIBLE`** | Self-contained synthetic generator with unit tests for `timegan` & `fflows` (none for `timevae`), subject to the same legacy Python 3.9–3.11 / `torch<2.3` / `numpy<2.0` / macOS `libomp` environment requirements (not smoke-tested in this audit), unseeded data generation (`sine.py`), and hardcoded $D=5$ crash in `TimeSeriesDataLoader.unpack(as_numpy=True)` (`dataloader.py:936`) if `temporal_dim != 5`. **Excluded from Paper 4 benchmarks.** |
