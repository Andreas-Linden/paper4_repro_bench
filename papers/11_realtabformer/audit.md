# Paper Audit: `11_realtabformer` — REaLTabFormer (RTF)

---

## Stage 1: Paper-Only Extraction (Strict Paper-First; Zero Repo / Web Access)

> **Epistemic Boundary:** Everything in Stage 1 is extracted **exclusively** from the local arXiv v1 source bundle (`arxiv_meta.xml`, `2302.02041v1.pdf`, `tex_src/realtabformer.tex`, `tex_src/tables/*.tex`, `tex_src/icml2023.sty`, `tex_src/realtabformer.bib`, and `tex_src/img/**/*.pdf`). Note that `tex_src/REaLTabFormer ArXiv/` was verified via `diff -rq` to be a byte-identical duplicate subfolder inside the arXiv source tarball. No external web requests, GitHub clones, or repository code inspections were performed. All URLs, preprocessing claims, split definitions, and metric descriptions below represent **paper claims only** to be audited against the official codebase in Stage 2.

---

### 1.1 Exact Citation & Provenance (Paper-Claimed)

| Field | Paper-Claimed Value |
| :--- | :--- |
| **Paper ID** | `11_realtabformer` |
| **Title** | *REaLTabFormer: Generating Realistic Relational and Tabular Data using Transformers* |
| **Authors** | Aivin V. Solatorio, Olivier Dupriez |
| **Affiliation** | Development Economics Data Group, The World Bank, USA |
| **Corresponding Author** | Aivin V. Solatorio (`asolatorio@worldbank.org`; GitHub handle printed on Page 1 footnote: `@avsolatorio`) |
| **arXiv Identifier & Version** | `arXiv:2302.02041v1` (submitted & updated `2023-02-04T00:32:50Z`; primary category `cs.LG`) |
| **Venue & Year** | **arXiv preprint (February 2023)**. Formatted with a modified `icml2023.sty` (`\usepackage[accepted]{icml2023}` with `\Notice@String` commented out on lines 529–530 and `pdfsubject` commented out on line 111 so no ICML proceedings notice appears). No conference or journal acceptance is claimed in v1. |
| **Funding / Acknowledgments** | World Bank–UNHCR Joint Data Center on Forced Displacement (JDC), project *"Enhancing Responsible Microdata Access to Improve Policy and Response in Forced Displacement Situations"* (`KP-P174174-GINP-TF0B5124`). |
| **Document Scope** | **17 pages**, **4 compiled tables** (Tables 1–2 in main body; Tables 3–4 in Appendices B & D), **14 compiled figures** (Figures 1–4 in main body; Figures 5–14 in Appendix D, composed of 66 included PDF graphics files; 12 additional unused PDF graphics exist in `tex_src/img/`). |
| **Paper-Claimed Code / Package URLs** | **GitHub (arXiv comment & Page 2 Footnote 1):** `https://github.com/avsolatorio/REaLTabFormer`<br>**PyPI (Sections 1 & 6):** `pip install realtabformer`<br>*(Stage 2 flag: `AGENT_INSTRUCTIONS.md` lists `https://github.com/worldbank/REaLTabFormer` — check redirect/transfer vs. fork in Stage 2. Appendix C also mentions a separate "experiments repository" in future tense: "We will open-source the REaLTabFormer package and experiments repository.")* |
| **Paper-Claimed Upstream Dependency Pin** | Tab-DDPM repository pinned in Appendix C to `https://github.com/rotot0/tab-ddpm/tree/41f2415a378f1e8e8f4f5c3b8736521c0d47cf22` |
| **Claimed Software & Hardware (Appendix C)** | `Python 3.9`, `transformers==4.25.1`, `torch==1.13.1`, `be_great==0.0.3`, `sdv==0.17.2` (with an unspecified author bug fix to `HyperTransformer`), `sdmetrics==0.8.1`. Appendix D plot filenames also reveal `realtabformer_0.0.6`.<br>**Hardware:** 2× AMD EPYC 7H12 64-Core CPU, 2× NVIDIA RTX 3090 GPU, 1 TB RAM, Ubuntu 20.04 LTS. |
| **BibTeX File** | [citation.bib](citation.bib) |

---

### 1.2 Model & Paradigm Summary

- **Modeled / Transported Object:** Discrete token sequences representing tabular rows and 1:N relational child-row sequences:
  - **Non-relational / Parent table ($\mathbf{T}$ or $\mathbf{T}_0$):** Each row $o_i = [x_{i1}, x_{i2}, \dots, x_{in}]$ is converted into a fixed-length sequence of column-scoped token IDs and modeled autoregressively as $x_{ij} \sim P(X \mid x_{i1}, x_{i2}, \dots, x_{ij-1})$.
  - **Relational child table ($\mathbf{T}'$):** All child rows linked to parent row $k$ via unique identifier `join_on` are concatenated into an arbitrary-length sequence $s_i = [o_i^1, o_i^2, \dots, o_i^{m_i}]$ (paper overloads symbol $n$ for both column count and child row count), with special delimiter tokens inserted before and after each child observation. Generation is conditioned on parent context $C_k$: $x_{ij}^{r} \sim P(X \mid o_i^1, \dots, x_{i1}^{r}, \dots, x_{ij-1}^{r}, C_k)$.
- **Backbone Architecture (Section 3.1 & Figure 1):**
  - **Parent / Non-relational model:** Autoregressive **GPT-2** decoder (`d_model = 768`, `6` transformer decoder layers, `12` attention heads — *"a set of parameters similar to DistilGPT2"*) with a causal LM head, implemented via HuggingFace `transformers`. Uses a custom dataset-specific fixed-set vocabulary (implying random initialization / training from scratch rather than pretrained LLM text weights, though training from scratch vs. partial initialization is never stated explicitly in prose).
  - **Child / Relational model:** **Seq2Seq encoder–decoder** architecture using the **trained parent GPT-2 model with weights frozen as the encoder** (producing parent representation $C_k$) coupled to a **trainable GPT-2 decoder** (same `768 / 6 / 12` config per *"We adopt the same architecture for all GPT-2 instances in the framework for simplicity"*) with trainable cross-attention layers and a causal LM head.
- **Mixed-Type Tabular Encoding & Fixed-Set Vocabulary (Section 3.2 & Appendix A):**
  - **Numerical columns (text-based fixed-width partitioning):** (1) Round to a chosen decimal resolution (e.g., 2 decimal places — exact resolution used in experiments is omitted); (2) cast to string; (3) find magnitude (digits before decimal point) of the largest value; (4) left-align all values via leading zeros; (5) right-pad fractional digits to the longest string length; (6) transpose negative signs `-` to the leftmost character; (7) for integers, apply leading-zero left-alignment only; (8) split the aligned string into fixed-length character partitions (**single-character partitioning** reported to work best in experiments, turning each numeric column into multiple positional sub-columns).
  - **Datetime columns:** Converted to **Unix timestamp** representation, then processed identically to numerical columns.
  - **Categorical columns:** Claimed in Appendix A to be mapped directly as unique tokens (*"No additional processing is done"*). *(Contradicted by Figure 3, which displays an undocumented `_rtf_other_` category in Airbnb!)*
  - **Missing values:** No imputation; retained directly so the model learns and can either generate or impute missingness.
  - **Column-independent fixed-set vocabulary:** Each post-transformation column / digit-position has its own disjoint token IDs (e.g., `"1"` in digit position 1 has a different token ID than `"1"` in digit position 3). **No column permutation** is applied (citing Borisov et al., 2022).
- **Training Objective & Privacy / Regularization Mechanisms (Section 3.3):**
  - **Objective:** Standard autoregressive next-token cross-entropy (right-shifted labels for parent GPT-2; teacher-forced Seq2Seq causal LM loss for child decoder). Exact optimizer, learning rate, batch size, schedule, and max epochs are **not reported** (Section 6.1 mentions `gradient_accumulation_steps=4` as a usage example and notes HuggingFace `Trainer` `**kwargs`).
  - **Target Masking (Section 3.3.1):** Unlike BERT input masking, randomly replaces **target/label tokens** with a special `[MASK]` token at a rate of **$10\%$** in all experiments. At sampling time, the `[MASK]` token is disallowed, forcing the model to sample a valid non-mask token probabilistically so even memorized sequences output perturbed tokens.
  - **Statistical Overfitting Assessment & Early Stopping via $Q_\delta$ (Section 3.3.2):**
    - Computes symmetric **Distance to Closest Record (DCR)** vector $\vec{d} = [\vec{d}_i, \vec{d}_j]$ combining row-wise minima ($\min_j D_{ij}$, train-to-sample) and column-wise minima ($\min_i D_{ij}$, sample-to-train) of distance matrix $\mathbf{D} = L(T_r, G)$. *(Critical omission: the distance metric $L$ for mixed-type rows is never defined.)*
    - Computes asymmetric **Quantile Difference ($Q_\delta$)** statistic comparing synthetic DCR $\vec{d}_g$ against hold-out reference DCR $\vec{d}_h$ across quantile set $Q$ ($|Q| = N$; exact quantile grid $Q$ is never defined):
      $$p_q = \frac{\sum_{x \in S_g} \mathbb{I}[x \le v_q]}{n}, \qquad Q_\delta = \frac{1}{N} \sum_{q \in Q} (p_q - q)$$
      where $v_q$ is the $q$-th quantile of reference DCR $S_h$. Positive $Q_\delta$ indicates left-tail shift (synthetic points closer to training records than real hold-out points).
    - **Bootstrap threshold $Q_\delta'$:** Over $\mathbf{B} = 500$ rounds, partitions training set $T_r$ (size $N$) without replacement into $S_{tr}$ of size $(1 - 2\rho)N$, $S_h$ of size $\rho N$, and $S_g$ of size $\rho N$ ($\rho = 0.165$), computes $Q_\delta(\vec{d}_g, \vec{d}_h)$ relative to $S_{tr}$, and takes the $\alpha = 0.95$ quantile as threshold $Q_\delta'$.
    - **Stopping rule:** Every $E = 5$ epochs, generates $\rho N$ synthetic samples, draws disjoint $S_{tr}, S_h$ from $T_r$, computes $Q_\delta^e$; checkpoints when $Q_\delta^e < Q_\delta'$ and terminates training when $Q_\delta^e > Q_\delta'$ for $X = 2$ consecutive checks, restoring the last passing checkpoint.
    - *(Stage 2 flag: Section 6.2 passes `train_size=0.8` to `REaLTabFormer(model_type="relational")`, leaving unstated whether $Q_\delta$ bootstrapping is applied to the relational child model or only to the tabular/parent model.)*
- **Constrained Sampling (Section 3.3.3):** Uses a per-column token-domain hash map to mask out invalid tokens at each column timestep (plus disallowing `[MASK]`), yielding $\ll 1\%$ invalid samples. Sampling hyperparameters (temperature, top-$k$, top-$p$, repetition penalty) are not reported.
- **Length, Extrapolation & Relational Contract:**
  - **Relational schema:** Strictly **1-hop parent $\to$ child (1:N)** linked by a single key column `join_on`. Multi-table trees, multi-child schemas, multi-parent schemas, and multi-hop chains are not formulated or demonstrated.
  - **Sequence length:** Variable-length child generation $s_i = [o_i^1, \dots, o_i^{m_i}]$ bounded by hardware/context length (`output_max_length=None` in Section 6.2; experiments truncate Rossmann to 2 months = 61 daily rows/store and Airbnb to $\le 50$ sessions/user). Child-row sorting order prior to concatenation is not stated in prose.
  - **No out-of-range calendar extrapolation contract:** Dates are represented as digit-partitioned Unix timestamps; temporal generation is bounded to the modeled domain.
- **Parameter Count:** **Not reported in the paper.** Paper states only `768`-dim embeddings, `6` decoder layers, `12` attention heads (*"similar to DistilGPT2"*). *(Architectural deduction, not paper-stated: unlike DistilGPT2's ~82M params dominated by its 50,257-token embedding table, a compact column vocabulary $|V| \ll 50{,}257$ leaves ~43M non-embedding parameters per 6-layer GPT-2 block, plus cross-attention weights in the Seq2Seq child decoder.)*
- **NFE / Autoregressive Generation Steps:** Not a diffusion/flow model (no continuous-time NFE). Generation is strictly **autoregressive, 1 token per forward pass**: $L_{\text{parent}}$ steps per parent row (sum of expanded partitioned sub-columns across all parent attributes), and $\sum_{r=1}^{m_i} (L_{\text{child\_row}} + 2)$ steps per parent entity's child sequence (accounting for start/end row delimiter tokens).

---

### 1.3 Complete Inventory of Tables & Figures

#### A. All 4 Compiled Tables (Verbatim RFC-4180 CSVs in `tables_paper/`)

> **Variance / Replication Note:** Tables 1, 2, and 4 report `mean ± SD` for every numeric cell, **yet the paper never states the number of random seeds, synthetic draws, or evaluation repeats** used to compute those standard deviations.

| Table # | CSV File | LaTeX Label & Page | Caption Summary | Datasets | Models | Metrics & Direction |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Table 1** | [table_1.csv](tables_paper/table_1.csv) | `tab:mle-dm-results` (Page 6, `results_ml_efficiency.tex`) | Machine Learning Efficacy (MLE) and Discriminator Measure (DM) on 6 non-relational datasets (`GReaT` omitted on `FB` as `-`) | `AB`, `AD`, `BU`, `CA`, `DI`, `FB` (6 flat datasets) | `Original`, `TVAE`, `CTABGAN+`, `Tab-DDPM`, `GReaT`, `REaLTabFormer` | `MLE`: $R^2$ / macro-$F_1$ (`↑`); `DM`: RF accuracy % (`↓`, closer to `50%` is better) |
| **Table 2** | [table_2.csv](tables_paper/table_2.csv) | `tab:relational-ld-results` (Page 7, `relational_ld_results.tex`) | Logistic Detection (LD) using **Random Forest** detector on Parent, Child, and Merged tables | `Rossmann`, `Airbnb` (2 relational datasets) | `SDV` (HMA), `RTF` (`REaLTabFormer`) | `LD` (`↑`, range `0–100`, closer to `100` is better) |
| **Table 3** | [table_3.csv](tables_paper/table_3.csv) | `tab:data-summary` (Page 13, App B, `data_summary.tex`) | Dataset summary for the 6 non-relational datasets (`# Train`, `# Validation`, `# Test`, `# Num`, `# Cat`, `Task type`) | `AB`, `AD`, `BU`, `CA`, `DI`, `FB` *(Rossmann & Airbnb omitted!)* | — | Metadata counts & task types |
| **Table 4** | [table_4.csv](tables_paper/table_4.csv) | `tab:relational-ld-logistic-results` (Page 14, App D, `relational_ld_logistic_results.tex`) | Logistic Detection (LD) using standard **Logistic Regression** detector on Parent, Child, and Merged tables | `Rossmann`, `Airbnb` | `SDV` (HMA), `RTF` (`REaLTabFormer`) | `LD` (`↑`, range `0–100`; authors flag LR scores as suspiciously high) |

#### B. All 14 Compiled Figures (Full Extraction & Exact Vector Readouts in [figures_paper.md](figures_paper.md))

| Figure # | Source PDF(s) (`tex_src/img/...`) | LaTeX Label & Page | Type | Summary & Key Visual/Numeric Takeaway |
| :---: | :--- | :--- | :--- | :--- |
| **Figure 1** | `REalTabFormer_Final_EQ4.pdf` | `fig:realtabformer-model` (Page 1, Sec 1) | Architectural schematic | Two-block diagram: GPT-2 non-relational parent model (left) transferred with frozen weights as encoder $C_k$ into Seq2Seq GPT-2 decoder for child table (right). |
| **Figure 2** | `rossmann/Date_Sales-test_data.pdf` | `fig:rossmann-date-sales` (Page 3, Sec 3.1) | Empirical line plot | Rossmann daily mean `Sales` across `n = 61` days (`2015-06-01` to `2015-07-31`): Original (`151.1–10573.4`, mean `6007.9`, 8 Sunday drops) vs. RTF (`9.9–10655.0`, mean `5954.1`, 8 drops) vs. SDV (`5645.7–6720.8`, mean `6323.8`, 0 drops). |
| **Figure 3** | `airbnb/AIRBNB_device_type-age_group_{real,sdv,rtf}-notbold-annotated.pdf` | `fig:airbnb-device_type-age_group` (Page 4, Sec 3.1) | Empirical 3-panel heatmap | Airbnb parent `age_group` (8 bins) × child `device_type` (13 categories). SDV collapses to 2/13 categories (`Mac Desktop` & `_rtf_other_`); RTF covers all 13 & imputes `age_group` for `iPodtouch`. **Anomaly:** reveals undocumented `_rtf_other_` bucket. |
| **Figure 4** | `rossmann/StoreType_Sales-rev-all.pdf` | `fig:rossmann-storetype-sales` (Page 7, Sec 4.1) | Empirical grouped bar chart | Rossmann mean child `Sales` by parent `StoreType` (`a, b, c, d`). Exact vector bar heights: `StoreType=b` Original `10,975.9`, RTF `10,909.2` (`-0.6%`), SDV `6,748.8` (`-38.5%`); `a/c/d` Original `~6,039–6,149`, RTF `~5,723–5,864`, SDV `~6,146–6,438`. |
| **Figure 5** | `joint/JOINT-abalone-*.pdf` (6 panels) | `fig:joint-abalone` (Page 14, App D.1) | 2D KDE joint plot | Abalone `Shucked_weight` (`0–1.6`) vs. `Diameter` (`0–0.7`) for Original + 5 models. TVAE truncates upper tail; RTF & Tab-DDPM closely match curved ridge. |
| **Figure 6** | `joint/JOINT-adult-*.pdf` (6 panels) | `fig:joint-adult` (Page 15, App D.1) | 2D KDE joint plot | Adult `age` (`10–90`) vs. `education-num` (`0–16`). RTF & Tab-DDPM preserve sharp discrete horizontal bands (`9, 10, 13, 14` & `4`). |
| **Figure 7** | `joint/JOINT-buddy-*.pdf` (6 panels) | `fig:joint-buddy` (Page 15, App D.1) | 2D KDE joint plot | Buddy `length(m)` (`0–1`) vs. `height(cm)` (`0–50`). GReaT shows strong vertical striping artifacts; RTF & Tab-DDPM preserve box support. |
| **Figure 8** | `joint/JOINT-california-*.pdf` (6 panels) | `fig:joint-california` (Page 16, App D.1) | 2D histogram heatmap | California `Longitude` (`-124..-114`) vs. `Latitude` (`34..42`). TVAE/CTABGAN+ bleed outside borders; RTF & Tab-DDPM trace coastline and SF/LA density peaks. |
| **Figure 9** | `joint/JOINT-diabetes-*.pdf` (6 panels) | `fig:joint-diabetes` (Page 16, App D.1) | 2D KDE joint plot | Diabetes `BloodPressure` (`0–120`) vs. `Glucose` (`0–200`). TVAE collapses variance; Tab-DDPM adds spurious upper-right mode; RTF & GReaT capture both main mode and `BloodPressure = 0` outlier mode. |
| **Figure 10** | `dcr/DCR-abalone-*.pdf` (6 panels) | `fig:dcr-abalone` (Page 17, App D.2) | DCR histograms | Abalone DCR (`0.0–1.5`). TVAE shifts right (underfits); RTF/Tab-DDPM/GReaT align with Original (`~0.65`) without near-zero copying spike. |
| **Figure 11** | `dcr/DCR-adult-*.pdf` (6 panels) | `fig:dcr-adult` (Page 17, App D.2) | DCR histograms | Adult DCR (`0–5`). Bimodal (`~0.25` and `~2.3`); RTF & Tab-DDPM match both modes (RTF leftmost bin `~0.41` vs. Original `~0.37`), while TVAE/GReaT miss secondary mode. |
| **Figure 12** | `dcr/DCR-buddy-*.pdf` (6 panels) | `fig:dcr-buddy` (Page 17, App D.2) | DCR histograms | Buddy DCR (`0–3`). Original peaks `~0.8`; RTF & CTABGAN+ match closely; Tab-DDPM/GReaT slightly tighter/left-shifted; TVAE adds right bump `~2.4`. |
| **Figure 13** | `dcr/DCR-california-*.pdf` (6 panels) | `fig:dcr-california` (Page 17, App D.2) | DCR histograms | California DCR (`0.5–1.5`). Original unimodal `~0.8`; CTABGAN+ shifts right; RTF/Tab-DDPM/GReaT match Original without zero-DCR spike. |
| **Figure 14** | `dcr/DCR-diabetes-*.pdf` (6 panels) | `fig:dcr-diabetes` (Page 17, App D.2) | DCR histograms | Diabetes DCR (`1–4`). Original centered `~2.2`; GReaT shifts left (`~1.2–1.7`); RTF spans `0.9–4.4` (modes `~1.7, 2.2`) with zero copying at `0`. |

> **Unused Image Files:** Twelve additional PDF files exist in `tex_src/img/` but are not compiled into `2302.02041v1.pdf`: 10 Distil-GReaT plots (`JOINT-*-great.pdf`, `DCR-*-great.pdf`), 1 unused Facebook Comments DCR plot (`DCR-fb-comments-real.pdf`), and 1 draft duplicate (`buddy-ddpm_cb_best-DCR.pdf`).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### A. Datasets, Exact Counts & Schemas (Section 4.1, Table 3, Appendix B)

> **Dataset Roster Clarification:** The compiled paper evaluates **6 non-relational datasets** and **2 relational datasets (Rossmann and Airbnb ONLY)**. Neither *Biodegradability*, *Walmart*, *Berka*, nor *Telstra* is evaluated in the published paper (an empty commented-out `Telstra` table stub exists in `tables/relational_ld*.tex`, and an empty `CAR` stub exists in `tables/results_ml_efficiency.tex`).

##### 1. Non-Relational Datasets (Table 3 & Appendix B.1)

All 6 non-relational datasets are reconstructed from the pickled NumPy splits published in `https://github.com/rotot0/tab-ddpm` (commit `41f2415a378f1e8e8f4f5c3b8736521c0d47cf22`), converted back to DataFrames with column names (required by GReaT).

| Abbr | Dataset Name (Table 3) | Original Source Cited (App B.1 Footnotes) | Total Rows | `# Train` | `# Validation` | `# Test` | `# Num` | `# Cat` | Task Type |
| :---: | :--- | :--- | --: | --: | --: | --: | :-: | :-: | :--- |
| `AB` | Abalone | OpenML ID 183 (`openml.org/...id=183`) | `4,177` | `2,672` | `669` | `836` | `7` | `1` | Regression |
| `AD` | Adult ROC | UCI ML Repo (`datasets/adult`) | `48,842` | `26,048` | `6,513` | `16,281` | `6` | `8` | Binclass |
| `BU` | Buddy | Kaggle (`akash14/adopt-a-buddy`) | `18,834` | `12,053` | `3,014` | `3,767` | `4` | `5` | Multiclass |
| `CA` | California Housing | Torgo Regression (`cal_housing.html`) | `20,640` | `13,209` | `3,303` | `4,128` | `8` | `0` | Regression |
| `DI` | Diabetes | OpenML ID 37 (`openml.org/...id=37`) | `768` | `491` | `123` | `154` | `8` | `0` | Binclass |
| `FB` | Facebook Comments Volume | UCI ML Repo (`Facebook+Comment+Volume+Dataset`) | `197,080` | `157,638` | `19,722` | `19,720` | `50` | `1` | Regression |

*(Note: `# Num + # Cat` matches the input feature count excluding the target column on standard UCI/OpenML definitions, e.g., Adult 14 features, Abalone/CA/DI 8 features; Appendix B.1 states "ranging from 8 to 51 columns".)*

##### 2. Relational Datasets (Section 4.1 & Appendix B.2)

| Dataset | Raw Source Cited (App B.2 Footnotes) | Tables (1:N Schema) | Claimed Filtering & Subsampling | Claimed Train / Test Split | Exact Row / Entity / Column Counts Reported? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rossmann** | Kaggle (`competitions/rossmann-store-sales/data`) | 2 tables: Parent (`store` table, incl. `StoreType`) $\to$ Child (`sales` table, incl. `Date`, `Sales`) | Restricted to **`2015-06` onwards spanning 2 months** of sales data per store (Figure 2 vector extraction confirms exactly **`61` daily steps**, `2015-06-01`–`2015-07-31`). | **80% of stores** (+ their associated sales records) for train; **remaining 20% of stores** (+ their sales records) for test. | **OMITTED.** No exact total/train/test store count, no child row count, no column list/types, no split seed. |
| **Airbnb** | Kaggle (`competitions/airbnb-recruiting-new-user-bookings/data`) | 2 tables: Parent (`users` table, incl. `age`/`age_group`) $\to$ Child (`sessions` table, incl. `device_type`) | Random sample of **10,000 users** restricted to users having **at most 50 sessions** (`<= 50` child rows/user). | **8,000 users** for train; **2,000 users** for test (metrics and plots assessed on the 2,000 test users). | **OMITTED.** No child session row count, no column list/types, no subsampling/split seed, no documentation of `_rtf_other_` or `age_group` binning shown in Fig 3. |

#### B. Claimed Data Preprocessing & Post-Processing (Section 3.2, 3.3.3, Appendix A & C)

- **REaLTabFormer internal preprocessing:**
  - Numerical values: rounded (resolution not stated for experiments), cast to zero-padded aligned fixed-width strings, negative sign transposed left, partitioned into fixed-length chunks (single-character partitioning reported best).
  - Datetimes: converted to Unix timestamps, then encoded via the numerical string-partitioning pipeline.
  - Categoricals: claimed to receive *"no additional processing"* (contradicted by `_rtf_other_` in Figure 3).
  - Missing values: left raw (no imputation); model learns missingness token directly.
  - Unique IDs: dropped before parent table modeling (`parent_df.drop(join_on, axis=1)`); synthetic parent IDs recreated sequentially from DataFrame index before child conditioning (Section 6.2).
  - Rare-category grouping / scaling: **none claimed** (no MinMax/Standard/quantile scaling is applied by REaLTabFormer).
- **Sampling post-processing:** Constrained decoding via per-column token hash map + masking out `[MASK]` token; invalid rate reported as $\ll 1\%$ (handling of the remaining $<1\%$ invalid rows—rejection/resampling vs. dropping—is not specified in prose).
- **Baseline preprocessing:**
  - `TVAE`, `CTABGAN+`, `Tab-DDPM`: trained from scratch using the preprocessing and tuned configs in `rotot0/tab-ddpm@41f2415a...`.
  - `SDV` (`0.17.2`): HMA trained *"as prescribed in the SDV documentation"*, **except** Appendix C discloses an unspecified author patch: *"we fixed a bug in the `HyperTransformer` implementation."*

#### C. Split Topology & Authors' Explicit Motivation

| Experiment Group | Split Topology Classification | Exact Split Specification (Paper Claim) | Authors' Explicit Motivation (Paper Text) |
| :--- | :--- | :--- | :--- |
| **Non-relational (6 datasets: `AB, AD, BU, CA, DI, FB`)** | **Inherited static i.i.d. `Train / Val / Test` holdout** (from Tab-DDPM) + **`NO_HOLDOUT_POPULATION` for RTF internal early stopping** | Fixed `# Train / # Validation / # Test` partitions from Kotelnikov et al. (`rotot0/tab-ddpm`). Downstream CatBoost early stopping uses a **synthetically generated validation set** rather than real `# Validation` (Section 4.4). Ambiguous whether RTF trains on `# Train` only or `# Train + # Validation`. | (1) Adopt Kotelnikov et al.'s exact splits to compare directly against tuned `TVAE`, `CTABGAN+`, and `Tab-DDPM` on downstream MLE. (2) For generator early stopping, authors explicitly argue **against** holding out a real validation split (Section 3.3.2, citing Blum et al., 1999: *"Taking hold-out data to detect overfitting ... could result in the premature termination of model training. It may also penalize a model based only on a small subset of the data ... The method allows for the full data to be used in the training without the need for a hold-out set."*). (3) For ML efficacy, authors avoid using real validation data for CatBoost early stopping so synthetic utility is evaluated purely without real-validation leakage. |
| **Relational (`Rossmann`, `Airbnb`)** | **`ENTITY_HOLDOUT` + `RELATIONAL_RDB`** | **Rossmann:** 80% stores (train) / 20% disjoint stores (test), restricted to `2015-06`–`2015-07` (2 months = 61 days).<br>**Airbnb:** 8,000 users (train) / 2,000 disjoint users (test) sampled from users with $\le 50$ sessions.<br>*(Note: Section 6.2 also shows `train_size=0.8` inside `REaLTabFormer(model_type="relational")`, implying an internal validation split during child Seq2Seq training.)* | Prevent entity memorization and evaluate out-of-sample fidelity of generated relational tables against held-out parent entities and their linked child sequences (Appendix B.2: *"We used 80% of the stores data and their associated sales records for our training data. We used the remaining stores as the test data ... We take 8,000 as part of our training data, and we assessed the metrics and plots using the 2,000 users in the test data."*). Limiting Rossmann to 2 months and Airbnb to $\le 50$ sessions is motivated by Seq2Seq computational/context-length bounds (Section 3.2: *"The number of related observations that can be modeled is limited by computational resources."*). |

#### D. Evaluation Protocol (Section 4.3, 4.4, Appendix D)

1. **Generative Model Training Protocol (Section 4.3):**
   - `REaLTabFormer`: Untuned *"out-of-the-box"* with identical default hyperparameters across datasets; target mask rate `10%`; $Q_\delta$ bootstrap stopping with $\rho = 0.165$, $\alpha = 0.95$, $\mathbf{B} = 500$, evaluation period $E = 5$ epochs, grace period $X = 2$. *(LR, batch size, epochs, and relational child training details omitted.)*
   - `GReaT` (`be_great==0.0.3`): Trained for `100` epochs per dataset (using full GPT-2 `big_great`, inferred from figure filenames and commented-out `distil-GReaT` lines in `results_ml_efficiency.tex`); skipped on `FB` due to impractical runtime.
   - `TVAE`, `CTABGAN+`, `Tab-DDPM`: Retrained from scratch using the predictive-task-tuned hyperparameters from `rotot0/tab-ddpm` (which were tuned on real validation data by Kotelnikov et al.).
   - `SDV` (`0.17.2`, HMA): Only relational baseline (Gueye et al. 2022 RCTGAN excluded because no open-source implementation existed at submission time).
2. **Non-Relational Evaluation Metrics:**
   - **Machine Learning Efficacy (`MLE`, Table 1):** Tuned **CatBoost** models adopted from Kotelnikov et al. (2022), trained on synthetic data (TSTR) with **early stopping on a synthetically generated validation set**, evaluated on real test data using **macro-averaged $F_1$** (classification) and **$R^2$** (regression), higher is better (`↑`).
   - **Discriminator Measure (`DM`, Table 1):** Balanced 50/50 dataset of real (`label = 1`) and synthetic (`label = 0`) rows; **Random Forest** classifier trained and evaluated on a held-out mix of synthetic samples and real test data (following Borisov et al., 2022). Metric is test accuracy (`%`), closer to `50%` is better (table marks `↓`). RF hyperparameters are not reported.
   - **Qualitative Visual & Privacy Diagnostics (Appendix D.1–D.2):** 2D joint plots (Figures 5–9) and DCR density histograms vs. real test-to-train DCR (Figures 10–14) on 5 datasets (`AB, AD, BU, CA, DI`; `FB` omitted). Distance metric $L$ is not defined.
3. **Relational Evaluation Metrics:**
   - **Logistic Detection (`LD`, Tables 2 & 4):** Evaluated separately on `Parent`, `Child`, and `Merged` (parent–child joined) tables against held-out real test tables via $N = 3$-fold cross-validated ROC-AUC:
     $$\mu_{\mathrm{RA}} = \frac{1}{N} \sum_{i=1}^{N} \bigl(\max(0.5, \mathrm{ROC\text{-}AUC}_i) \times 2 - 1\bigr), \qquad \mathrm{LD} = 100 \times (1 - \mu_{\mathrm{RA}}) \in [0, 100]$$
     Higher (`→ 100`) is better. Primary results (**Table 2**) replace Logistic Regression with a **Random Forest** detector (citing Couronné et al., 2018); standard **Logistic Regression** results are reported in Appendix D (**Table 4**). Detector hyperparameters and `Merged` join details are omitted.
   - **Qualitative Relational Statistics (Figures 2–4):** Rossmann daily mean `Sales` over 61 days, Rossmann mean `Sales` by `StoreType`, and Airbnb parent `age_group` × child `device_type` heatmaps.
4. **Seeds & Replicates:** **Completely unspecified.** Tables 1, 2, and 4 report `mean ± SD`, but neither the number of generator seeds, synthetic sample draws, CatBoost/RF runs, nor whether LD `± SD` is across CV folds or repeated evaluations is stated anywhere.

#### E. Paper-Internal Anomalies & Stage 2 Forensic Checklist

1. **GitHub URL Mismatch vs. Master Roster:** Paper (Page 2 Footnote 1 & `arxiv_meta.xml`) claims `https://github.com/avsolatorio/REaLTabFormer`, whereas `AGENT_INSTRUCTIONS.md` lists `https://github.com/worldbank/REaLTabFormer`. Also Sections 1 & 6 use present tense (*"We publish..."*) while Appendix C uses future tense (*"We will open-source the REaLTabFormer package and experiments repository"*).
2. **Column-Count Contradiction (Section 4.1 vs. Table 3):** Section 4.1 states *"ranging from **8** to 50 numerical variables"*, contradicting Table 3 where `# Num` starts at **4** (Buddy: 4, Adult: 6, Abalone: 7). `8` is the minimum *total* feature count (`7+1=8`, `8+0=8`), matching Appendix B.1 (*"8 to 51 columns"*).
3. **Undocumented `_rtf_other_` Category & `age_group` Binning in Figure 3:** Figure 3 shows a 10th Airbnb `device_type` named `_rtf_other_` across `Original`, `SDV`, and `REaLTabFormer`, directly contradicting Appendix A's claim that categorical columns receive *"no additional processing"*.
4. **Prose Overclaim & Inconsistent Bolding in Table 1:**
   - Section 4.4 claims RTF produces *"the best or second-best"* MLE across datasets, which is **false on Diabetes (`DI`)** where RTF is numerically **5th of 5** (`0.7315 ± 0.027` vs. `0.7448`, `0.7419`, `0.7395`, `0.7339`), though within 1 SD of all baselines.
   - Table 1 bolds all overlapping 1-SD winners on `AB` (2 models, overlapping by `0.0007`) and `BU` (4 models, overlapping by `0.0004`), yet bolds **zero** models on `DI` where all 5 overlap within 1 SD.
   - Section 4.4 claims Tab-DDPM has the best DM without noting RTF edges out Tab-DDPM on `FB` (`65.46 ± 0.83` vs. `66.07 ± 0.23`).
   - Formatting typo on `DI` GReaT MLE: `0.7419 ± 0.03` (2 decimals vs. 3 everywhere else).
5. **Paradoxical Airbnb Merged Score in Table 4 (Logistic Regression LD):** Under Logistic Regression, SDV gets `0.00 ± 0.00` on Airbnb `Child` (100% linearly separable) yet jumps to `96.71 ± 2.79` on Airbnb `Merged`! Authors note the scores are "suspicious" and switch to Random Forest (Table 2, where SDV `Merged` = `0.00 ± 0.00`), without diagnosing the cause (likely SDMetrics encoding/column handling on merged frames).
6. **Complete Omission of Relational Dataset Metadata & Core Method Details:** No row counts, store counts, column schemas, or split seeds for Rossmann/Airbnb; no definition of DCR distance metric $L$ or quantile set $Q$; no training LR / batch size / epochs / rounding resolution / sampling temperature; no seed/repeat counts for any `± SD`; no `FB` plots in Appendix D; unspecified patch to `sdv==0.17.2` `HyperTransformer`; ambiguous whether RTF uses real `# Validation` rows during non-relational training and whether $Q_\delta$ early stopping is used for the relational child model (given `train_size=0.8` in Section 6.2).
7. **Section 6 Editorial & Code Bugs (Page 9):** Section 6.2 is mis-titled `Non-relational tabular model` (exact duplicate of Section 6.1) despite presenting the relational API; the Section 6.2 code uses `Path` without importing `pathlib.Path` and has typo `len(parend_df)` instead of `len(parent_df)`.
8. **Notation & Equation Slips:** `n` overloaded for both column count (Sec 1) and child row count (Sec 3.1) and sample size (Eq. 3); `N` overloaded for quantile count (Eq. 4) and training rows (Sec 3.3.2); swapped order *"$\vec{d}_g$ and $\vec{d}_h$ for $S_h$ and $S_g$, respectively"* (Page 6); missing index subscript $i$ inside Eq. (5); stopping rule says *"for $X$ consecutive epochs"* though evaluation occurs every $E = 5$ epochs; inconsistent capitalization `REaLTabFormer` vs. `REalTabFormer`.
9. **LaTeX Source Forensics:** Commented-out `distil-GReaT` numbers in `results_ml_efficiency.tex` + 10 unused `*-great.pdf` files prove the published `GReaT` baseline is `big_great` (full GPT-2), unstated in text. Commented-out stubs exist for `CAR` (Table 1) and `Telstra` (Tables 2 & 4). Case mismatch in `realtabformer.tex` (`JOINT-*-TVAE.pdf` vs. on-disk lowercase `JOINT-*-tvae.pdf`). Appendix A prose refers to `"1"` in column 1 vs. column 3 (single-char partitioning) right below a partition-size-2 display matrix where column 3 is `".3", ".2", ".0"`.

---

## Stage 2: Official Repository Forensic Audit

> **Status:** `TBD in Stage 2–5` *(Pending — strictly deferred until Stage 1 paper-only extraction is finalized.)*

---

## Stage 3: Paper-vs-Repo Discrepancy Log

> **Status:** `TBD in Stage 2–5`

---

## Stage 4: Split Motivation & DISB Adaptation Decision

> **Status:** `TBD in Stage 2–5`

---

## Stage 5: Reproducibility Verdict (Per Experiment)

> **Status:** `TBD in Stage 2–5`
