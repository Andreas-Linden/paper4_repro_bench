# Paper Audit: RCTGAN (`14_rctgan`)

> **Audit Status:** Stages 1–5 COMPLETE (Stage 1 sealed paper-only record; Stages 2–5 forensic repo audit completed at commit `e4e92cdca626709c3f95ecffa2fe401bf02df008`).
> **Category:** Category B — Sequential & Multi-Relational Mixed-Type Tabular Generators (Paper #14 in Master Roster; relational GAN baseline).
> **Strict Epistemic Notice:** Stage 1 was compiled exclusively from the local arXiv `2211.07588v1` source files (`arxiv_meta.xml`, `2211.07588v1.pdf`, `tex_src/RCTGAN_ICASSP.tex`, `tex_src/RCTGAN_ICASSP.bbl`, `tex_src/refs_rctgan.bib`, `tex_src/images/rctgan.PNG`). No external repositories, web pages, or GitHub URLs were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance (Paper-Claimed)

* **Exact Title:**
  * In `tex_src/RCTGAN_ICASSP.tex` (line 19): *Row Conditional-TGAN for Generating Synthetic Relational Databases* (rendered in ALL CAPS on p. 1 of `2211.07588v1.pdf` via `spconf.sty`).
  * In `arxiv_meta.xml` (line 12): *Row Conditional-TGAN for generating synthetic relational databases* (sentence-cased).
* **Model Acronym Variants Used in Paper:** `RC-TGAN` (Abstract, Sections 1–5; expanded as *Row Conditional–Tabular Generative Adversarial Network* with an en-dash in Abstract/Section 1), `RC-TGAN1` / `RC-TGAN2` (Section 4.2, Section 4.3, Table 1 caption), and `RC-TGAN-1` / `RC-TGAN-2` (Section 4.3 prose, Table 1 headers). (Referred to as `RCTGAN` in benchmark rosters.)
* **arXiv Identifier & Exact Version:** `arXiv:2211.07588v1`
* **Submission / Update Timestamp (`arxiv_meta.xml`):** `2022-11-14T18:14:18Z` (PDF left-margin stamp: `arXiv:2211.07588v1 [cs.LG] 14 Nov 2022`).
* **arXiv Categories:** Primary `cs.LG`; Secondary `cs.DB`.
* **Venue / Year Provenance:**
  * Intended / published venue: **IEEE ICASSP 2023** (per master roster and LaTeX source filename `RCTGAN_ICASSP.tex`, typeset with `\usepackage{spconf}`, `% Template for ICASSP-2021 paper; to be used with: spconf.sty - ICASSP/ICIP LaTeX style file`).
  * **Strict arXiv-v1 verification note:** Neither `arxiv_meta.xml` (which has no `<arxiv:journal_ref>` or `<arxiv:comment>`) nor the body of `2211.07588v1.pdf` / `RCTGAN_ICASSP.tex` explicitly mentions "ICASSP 2023", IEEE DOI, or proceedings page numbers.
* **Authors & Affiliations (`RCTGAN_ICASSP.tex` lines 23–27 & `arxiv_meta.xml` lines 21–29):**
  1. **Mohamed Gueye** — Croesus Lab, Croesus, Laval, Québec, Canada
  2. **Yazid Attabi** — Croesus Lab, Croesus, Laval, Québec, Canada
  3. **Maxime Dumas** — Croesus Lab, Croesus, Laval, Québec, Canada
* **Document Extent:** **5 pages total** (`2211.07588v1.pdf`: pp. 1–4 main text with 5 sections, 1 figure, 1 table, 4 numbered equations; p. 5 Section 6 References with 22 cited entries; **no appendices or supplementary material**).
* **Paper-Claimed Code / Artifact URLs:**
  * **NONE.** Zero GitHub, GitLab, PyPI, or supplementary website URLs appear anywhere in `RCTGAN_ICASSP.tex`, `2211.07588v1.pdf`, `arxiv_meta.xml`, or `refs_rctgan.bib`.
  * Section 4.2 (p. 4, line 156) states only: *"RC-TGAN1 (based on conditional data of the parent row) and RC-TGAN2 (extended to grandparent rows) are implemented by modifying the source code of CTGAN, packaged in the SDV library."* No code link, fork URL, or SDV/CTGAN library version number is given.
* **License:** Not stated anywhere in the paper or `arxiv_meta.xml`.
* **BibTeX Entry:** Saved in [citation.bib](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/14_rctgan/citation.bib).

---

### 1.2 Model & Paradigm Summary

#### Core Formulation & Transported Object
* **Paradigm:** Table-by-table **Row Conditional Tabular GAN (RC-TGAN)** extending **CTGAN** (Xu et al., 2019, based on WGAN / WGAN-GP) from independent single tables to multi-table relational databases $\mathcal{D} = \{T^{(1)}, \ldots, T^{(K)}\}$ whose parent-child foreign-key dependency graph is **acyclic** (DAG; Section 3.2, p. 3: *"no table is an ancestor of itself"*).
* **Transported Object:** A single row feature vector $\tilde{x}_k^{(i)} \equiv (x_{1,k}^{(i)}, \ldots, x_{p_i,k}^{(i)})$ of child table $T^{(i)}$ (with $p_i$ non-key attribute columns), mapped from a prior noise vector $z \sim \mathbb{P}_z$ conditioned on the feature vectors of its linked parent row(s) — and optionally grandparent/ancestor row(s).
  * **Root tables** ($\mathcal{P}_a(T^{(i)}) = \emptyset$): Modeled unconditionally as a standalone CTGAN with generator $\mathcal{G}_{T^{(i)}}$ (Section 3.1, p. 3).
  * **Child tables — `RC-TGAN-1` (parent-conditioned, Section 3.1):** For a table $T^{(i)}$ with $q$ parent tables $\mathcal{P}_a(T^{(i)}) = \{T^{(i_1)}, \ldots, T^{(i_q)}\}$, each child row is modeled as drawn from the conditional distribution (Eq. 3):
    $$\mathbb{P}_{T^{(i)} \mid \mathcal{P}_a(T^{(i)})}\!\left(\cdot \;\middle|\; \tilde{x}_{k_1}^{(i_1)}, \ldots, \tilde{x}_{k_q}^{(i_q)}\right)$$
    synthesized by generator $\mathcal{G}_{T^{(i)} \mid \mathcal{P}_a(T^{(i)})}\!\left(z, \tilde{x}_{k_1}^{(i_1)}, \ldots, \tilde{x}_{k_q}^{(i_q)}\right)$, where $\tilde{x}_{k_w}^{(i_w)}$ is the feature vector of the referenced $k_w$-th row in parent table $T^{(i_w)}$ for $w \in \{1, \ldots, q\}$.
  * **Extended `RC-TGAN` / `RC-TGAN-2` (grandparent/ancestor-conditioned, Section 3.3):** Expands the conditioning inputs of $\mathcal{G}$ for tables that have grandparent (or higher-level ancestor) tables by additionally concatenating grandparent/ancestor row features. Motivation (p. 3): when an intermediate parent table has few non-key attributes (*"after excluding primary and foreign keys"*), the parent row alone acts as an information bottleneck and fails to transmit grandparent-to-grandchild statistical relationships.
* **Multi-Table Synthesis Order (Section 3.2):**
  * **Training:** Tables can be modeled independently table-by-table using real parent/grandparent rows as conditioning vectors (Section 3.2 explicitly contrasts synthesis order with the modeling step).
  * **Sampling / Synthesis:** Must follow a **topological order** of the schema DAG: root tables (no parents) are synthesized first; a child table $T^{(i)}$ is synthesized only after all its parent tables $\mathcal{P}_a(T^{(i)})$ (and ancestors for `RC-TGAN-2`) have been synthesized, feeding the *synthesized* parent/ancestor rows into $\mathcal{G}_{T^{(i)}|\mathcal{P}_a(T^{(i)})}$.
  * **Claimed schema coverage (Section 1, p. 1–2):** Claimed to handle all four relational schema topologies from Montanez (2018) — *linear*, *multiple-child*, *multiple-parent*, and *multiple-child & multiple-parent* — without SDV's Gaussian-Copula multi-parent parameter conflict.
* **CRITICAL UNSPECIFIED MULTI-TABLE SYNTHESIS MECHANISMS:**
  * **Cardinality / fan-out modeling:** The paper **never specifies** how the number of child rows per synthetic parent row is modeled or sampled (e.g., whether child row counts per parent are fixed, drawn from an empirical histogram, or generated by a separate model).
  * **Multi-parent foreign-key pairing:** For a table with $q > 1$ parents (e.g., World Development Indicators, Coupon Purchase Prediction), the paper **never specifies** how synthetic rows from independent parent tables $T^{(i_1)}, \ldots, T^{(i_q)}$ are matched/paired to form valid conditioning tuples $(\tilde{x}_{k_1}^{(i_1)}, \ldots, \tilde{x}_{k_q}^{(i_q)})$ and foreign-key references.
  * **Key handling:** Section 3.3 casually refers to *"the remaining columns, after excluding primary and foreign keys"*, but the paper never describes key generation, composite keys, or nullable foreign keys.

#### Mixed-Type Handling, Backbone & Training Objective
* **Mixed-type handling:** Inherited implicitly from **CTGAN** (`sdv` package modification, Section 2.2 & Section 4.2): Section 2.2 notes CTGAN addresses mixed-type columns and highly imbalanced categorical columns via training-by-sampling (conditionally sampling a category of discrete columns per iteration). However, **no explicit encoding details** (e.g., mode-specific normalization / VGM for continuous columns, one-hot encoding for discrete columns, datetime/text transformation, or how parent/grandparent features are encoded before feeding into the child GAN) are described in the paper.
* **Backbone & Training Objective:**
  * Section 2.2 reviews standard minimax GAN loss (Eq. 1) and notes CTGAN is built on **WGAN** (citing Gulrajani et al., 2017 — i.e., WGAN-GP, with critic $C$).
  * **Architectural omission & Figure 1 ambiguity:** The paper specifies **zero** network architecture details (MLP layer counts, hidden widths, residual connections, batch/layer normalization, activation functions, PacGAN packing factor, gradient penalty weight $\lambda$, critic steps, optimizer, learning rate, batch size, or epochs). Moreover, **Figure 1 depicts parent/grandparent conditioning features entering ONLY the Generator**, with no arrow to the Discriminator (and labels the Discriminator output `Fake/Real` rather than a WGAN critic score); whether the critic is conditioned on parent rows in code is completely unspecified in the paper.
* **Sequential / Temporal Modeling Limitations (Critical for Paper 4):**
  * **No temporal or sequential dynamics whatsoever:** RC-TGAN models child rows of a parent entity as **conditionally independent i.i.d. draws** given static parent (and grandparent) attributes: $\tilde{x}_k^{(i)} \sim \mathbb{P}_{T^{(i)}|\mathcal{P}_a(T^{(i)})}(\cdot \mid \tilde{x}_{k_1}^{(i_1)}, \ldots, \tilde{x}_{k_q}^{(i_q)})$.
  * **No cross-row / autoregressive dependence:** Sibling rows belonging to the same parent (e.g., consecutive daily sales for one Rossmann store, consecutive weekly sales for one Walmart store, sequential user actions in Airbnb sessions) cannot attend to or condition on prior/subsequent sibling rows.
  * **No length / extrapolation contract:** No sequence-length window $W$, no timestamp ordering guarantee, no horizon extrapolation, and no handling of within-entity autocorrelation, seasonality, or temporal continuity (timestamps, if present, are merely independent tabular columns).
* **Parameter Count:** **Not reported** in the paper (and varies per table because Section 4.2 states neural network hyperparameters are tuned separately for each table).
* **NFE (Number of Function Evaluations):** **Not explicitly reported** in the paper; as a single-step GAN generator per table, sampling requires conceptually **1 generator forward pass per synthesized row** (`NFE = 1`), executed sequentially down the schema DAG levels.

---

### 1.3 Complete Inventory of Tables & Figures

#### Tables (1 total — empirical results table; 0 appendix tables)

| Table | PDF Page | LaTeX Label | Extracted CSV | Exact Content Summary |
| :--- | :---: | :--- | :--- | :--- |
| **Table 1** | p. 4 | `table:table_result` | [table_1.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/14_rctgan/tables_paper/table_1.csv) | `LD` ($\uparrow$) and `P-C LD` ($\uparrow$) percentages across 8 relational databases (`Rossman` [sic], `Telstra`, `Walmart`, `World-indicators`, `Airbnb`, `Coupon`, `Biodegradability*`, `Mutagenesis*`) plus `Average` row, comparing `SDV`, `RC-TGAN-1`, and `RC-TGAN-2`. Single point estimates only (no `± SD`, no seed count). Asterisk `*` marks the 2 databases with grandparent tables (`Biodegradability*`, `Mutagenesis*`); the other 6 databases duplicate `RC-TGAN-1` values into the `RC-TGAN-2` column. |

**Key quantitative verification of Table 1 (checked arithmetically in Python against Section 4.3 and Section 5 claims):**
* Unrounded means across the 8 databases match Table 1's `Average` row to 2 decimal places:
  * `LD`: SDV = `48.8525%` (`48.85%`), RC-TGAN-1 = `55.8975%` (`55.90%`), RC-TGAN-2 = `56.92625%` (`56.93%`).
  * `P-C LD`: SDV = `27.60625%` (`27.61%`), RC-TGAN-1 = `30.83125%` (`30.83%`), RC-TGAN-2 = `34.32875%` (`34.33%`).
* Relative improvements claimed in Section 4.3 (p. 4) & Section 5 (p. 4) match the **unrounded** 8-database means exactly:
  * RC-TGAN-1 vs. SDV: `LD` = `+14.4210%` (reported `14.42%`), `P-C LD` = `+11.6821%` (reported `11.68%`).
  * RC-TGAN-2 vs. SDV: `LD` = `+16.5268%` (reported `16.53%`), `P-C LD` = `+24.3514%` (reported `24.35%`).
* **Subgroup breakdown on the 2 grandparent-eligible databases ONLY (`Biodegradability*`, `Mutagenesis*`):**
  * Mean `LD`: SDV = `44.07%`, RC-TGAN-1 = `44.00%` (`-0.15%` vs. SDV), RC-TGAN-2 = `48.12%` (`+9.19%` vs. SDV).
  * Mean `P-C LD`: SDV = `26.98%`, RC-TGAN-1 = `16.56%` (`-38.61%` vs. SDV — sharp drop!), RC-TGAN-2 = `30.55%` (`+13.25%` vs. SDV).

#### Figures (1 total — conceptual architecture schematic; 0 empirical figures; 0 inline TikZ figures)

Full extraction in [figures_paper.md](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/14_rctgan/figures_paper.md).

| Figure | PDF Page | LaTeX Label | Source File | Type & Summary |
| :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | p. 3 | `fig:fig1` | `images/rctgan.PNG` | Conceptual schematic of single-table RC-TGAN modeling showing `Noise` ($z$) and optional dashed `Features of parent(s) and grandparent(s)` feeding into `Generator`, which outputs a `Fake row` compared against a `Real row of T^(i)` by `Discriminator` (`Fake/Real`). No conditioning arrow to `Discriminator` is drawn. |

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### 1. Datasets & Raw Sources Claimed (Section 4.1, p. 3; References `[15]–[22]`, p. 5)

The paper evaluates **8 public relational databases** grouped into 3 schema categories. **CRITICAL OMISSION:** The paper reports **ZERO** schema details — no table names, no table counts, no row counts, no entity/parent counts, no column counts, no feature type breakdowns, no sequence lengths, and no subsetting/filtering descriptions for ANY of the 8 databases!

| # | Dataset Name (Sec. 4.1 / Table 1) | Claimed Schema Category (Sec. 4.1) | Grandparent Table? (Table 1 `*`) | Paper-Cited Source URL / Ref (`refs_rctgan.bib`, accessed 2022-10-03) | Table / Row / Entity / Column Counts in Paper |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | **Airbnb** / `Airbnb` | Linear | No | `[15]` Kaggle Airbnb New User Bookings (`https://www.kaggle.com/c/airbnb-recruiting-new-user-bookings`) | **Not reported** |
| 2 | **Rossmann** / `Rossman` [sic] | Linear | No | `[16]` Kaggle Rossmann Store Sales (`https://www.kaggle.com/c/rossmann-store-sales`) | **Not reported** |
| 3 | **Biodegradability** / `Biodegradability*` | Linear | **Yes (`*`)** | `[17]` Blockeel et al. (2004), *Applied Artificial Intelligence* 18(2):157–181 (`http://www.tandfonline.com/doi/abs/10.1080/08839510490279131`) — *journal article only, no relational DB download URL* | **Not reported** |
| 4 | **Mutagenesis** / `Mutagenesis*` | Linear | **Yes (`*`)** | `[18]` Debnath et al. (1991), *J. Med. Chem.* 34(2):786–797 (`https://pubs.acs.org/doi/abs/10.1021/jm00106a046`) — *journal article only, no relational DB download URL* | **Not reported** |
| 5 | **Telstra** / `Telstra` | Multiple-child | No | `[19]` Kaggle Telstra Network Disruptions (`https://www.kaggle.com/c/telstra-recruiting-network`) | **Not reported** |
| 6 | **Walmart** / `Walmart` | Multiple-child | No | `[20]` Tommy Wilczek on data.world (`https://data.world/tommywilczek/walmart`) — *NOT Kaggle Walmart competition* | **Not reported** |
| 7 | **World Development Indicators** / `World-indicators` | Multiple-child and multiple-parent | No | `[21]` Kaggle World Bank WDI (`https://www.kaggle.com/datasets/theworldbank/world-development-indicators`) | **Not reported** |
| 8 | **Coupon Purchase Prediction** / `Coupon` | Multiple-child and multiple-parent | No | `[22]` Kaggle Coupon Purchase Prediction (`https://www.kaggle.com/c/coupon-purchase-prediction`) | **Not reported** |

*Note on schema taxonomy gap:* Section 1 (p. 1) lists **four** parent-child schema categories from Montanez `[12]` (linear, multiple-child, multiple-parent, and multiple-child & multiple-parent), yet Section 4.1 assigns the 8 databases across only **three** of these (no dataset is categorized as standalone "multiple-parent"). Also note that large Kaggle datasets like Airbnb (`sessions.csv` > 10M rows), Rossmann (`train.csv` > 1M rows), WDI, and Coupon almost certainly required subsampling or using pre-packaged SDV demo databases, yet no subsampling procedure is disclosed.

#### 2. Data Preprocessing & Hyperparameter Tuning (Section 4.2, p. 4)
* **Data preprocessing:** **Completely unspecified in the paper.** Zero mention of:
  * Row or entity filtering / downsampling from the raw Kaggle / data.world / chemistry sources;
  * Missing-value handling / imputation;
  * Datetime / timestamp encoding (relevant for Rossmann, Walmart, Airbnb, Coupon, WDI);
  * Rare-category grouping or high-cardinality categorical handling;
  * Continuous scaling / mode-specific normalization (only implicitly relying on modified CTGAN inside SDV);
  * Post-processing or domain clamping rules (e.g., non-negative sales, integer rounding, foreign-key referential integrity).
* **Baseline ("SDV") configuration:** Section 1 describes SDV `[13]` (Patki et al., 2016) as recursively adding child aggregate statistics (column probability distributions and covariance matrices) to parent tables and fitting a Gaussian Copula generative model (corresponding conceptually to SDV's `HMA1`, though the class name `HMA1` is never stated). No SDV library version, configuration, or tuning protocol is reported.
* **RC-TGAN tuning:** Section 4.2 states only: *"The hyperparamater [sic] tuning of the RC-TGAN neural networks is carried out separately for each single table."* Zero details are given on which hyperparameters were tuned, the search space, tuning budget, or **whether a held-out validation set was used** (raising major concern of tuning directly against the reported `LD` / `P-C LD` evaluation metrics).

#### 3. Split Topology & Authors' Exact Motivation
* **Split Topology Classification:** **`RELATIONAL_RDB` + `NO_HOLDOUT_POPULATION`** (database-level population fit with no real train/test holdout partition).
* **Exact Evidence & Authors' Motivation from Paper Text:**
  * Section 4 (p. 3, line 138) states the complete experimental pipeline verbatim:
    > *"The steps of the experimental process consist of building the RC-TGAN model for each table, generating new synthetic data using the created RC-TGAN, and then evaluating the synthesized data using the evaluation metrics."*
  * Section 4.2 (p. 4, lines 148–154) defines evaluation purely via two-sample binary **detection classifiers** (`LD` and `P-C LD`) trained on real vs. synthetic rows:
    > *"Detection metrics assess the difficulty of distinguishing synthetic data from real data by using a binary machine learning classifier trained on the two labeled classes: real data and synthetic data."*
  * **No holdout split of entities, time periods, or rows is mentioned anywhere in the paper** — neither for generator training vs. evaluation nor for per-table hyperparameter tuning.
  * **Implicit motivation:** Following SDV `[13]`'s database-replacement paradigm (Section 3, p. 2: *"to model any relational database and to synthesize new databases that can replace or extend the original databases"*), the authors treat each relational database as a complete target population to be modeled in full and compare the synthesized database directly against the full real database using SDV's internal logistic detection classifiers (where any internal train/test splitting exists solely inside the post-hoc binary logistic detector, if SDV's cross-validated `LogisticDetection` is used — which itself is not explicitly described).
  * **Methodological consequence for Paper 4:** Because there is no entity holdout (`ENTITY_HOLDOUT`) or chronological holdout (`CHRONOLOGICAL_SPLIT`), this paper's protocol **cannot detect overfitting/memorization** of parent or child rows, **cannot evaluate generalization to unseen entities or future horizons**, and **is NOT directly comparable** to `ENTITY_HOLDOUT` benchmarks (e.g., Rossmann 892/223 or Airbnb 8k/2k) without running RC-TGAN on the standardized holdout pipeline.

#### 4. Evaluation Protocol (Section 4.2, p. 4)
* **Metrics used (2 total, both from SDV toolkit `[13]`):**
  1. **`LD` (Logistic Detection, $\uparrow$, range $[0, 1]$ reported as `%`):** Binary logistic regression classifier trained to distinguish real vs. synthetic rows on each standalone table independently.
  2. **`P-C LD` / `P-CLD` (Parent-Child Logistic Detection, $\uparrow$, range $[0, 1]$ reported as `%`):** Binary logistic regression classifier trained to distinguish real vs. synthetic rows on the **denormalized** tables to assess preservation of parent-child relationships.
* **Exact Score Formula (Eq. 4, p. 4):**
  $$\text{score} = 1 - \left[2 \times \max(0.5,\, \text{au\_roc}) - 1\right]$$
  where $\text{au\_roc}$ is the area under the ROC curve of the binary logistic classifier. Score lies in $[0, 1]$ (reported in Table 1 as `00.00%`–`100.00%`); higher is better (`100%` means $\text{au\_roc} \le 0.5$, i.e., synthetic data is indistinguishable from real data under a linear logistic classifier; `0%` means $\text{au\_roc} = 1.0$, perfect separation).
* **Metrics NOT evaluated in this paper:**
  * **No cardinality / fan-out distribution metric** (e.g., child count per parent KS/TV distance);
  * **No marginal statistical similarity metrics** (KS, TVD, Wasserstein, correlation error) or higher-order / nonlinear classifiers (e.g., MLP, RF, XGBoost, CatBoost detection — only linear logistic regression is used!);
  * **No downstream utility (TSTR / MLE-TS)** metrics;
  * **No temporal / sequential metrics** (autocorrelation, lag dynamics, forecasting, sequence-level detection);
  * **No privacy / memorization metrics** (DCR, membership inference).
* **Critical Unspecified Evaluation Details:**
  * **Cross-validation & classifier configuration:** Number of CV folds inside logistic detection, regularization `C`, solver, max iterations, and categorical/missing encoding inside SDV's `LogisticDetection` are **not stated**.
  * **Multi-table / multi-edge aggregation:** How per-table `LD` scores and per-edge `P-C LD` scores are aggregated into one number per database (unweighted mean across tables/pairs? row-weighted? full multi-table denormalization vs. pairwise parent-child joins?) is **not stated**.
  * **Synthetic sample size & replicates:** Size of synthesized databases relative to real databases, number of training seeds, and number of synthetic draws are **not stated** (zero `± SD` values reported).

#### 5. Comprehensive Log of Paper-Internal Anomalies & Red Flags

1. **Zero Public Code / Unverifiable Software Artifact:** Paper claims modification of CTGAN inside SDV (`Section 4.2`), yet provides no repository URL, no code release, and no SDV/CTGAN version.
2. **Missing Cardinality & Multi-Parent Foreign-Key Synthesis Specification:** Paper defines conditional row generation given parent rows (`Eq. 3`) and DAG synthesis order (`Section 3.2`), but omits entirely how child row counts per parent (cardinality) and multi-parent row pairings ($q > 1$) are generated.
3. **Figure 1 Architectural Ambiguity (Unconditioned Discriminator):** Figure 1 routes parent/grandparent conditioning features **only** to the Generator and omits any conditioning input to the Discriminator (and depicts a binary `Fake/Real` Discriminator despite Section 2.2 stating CTGAN uses a WGAN critic).
4. **Total Absence of Dataset Metadata, Preprocessing, & Hyperparameters:** Zero row/table/column counts across all 8 datasets; zero preprocessing/subsampling/datetime handling rules; zero network architecture or training hyperparameters; zero seeds/SDs.
5. **Per-Table Tuning Without Validation Split:** Section 4.2 admits per-table neural-network hyperparameter tuning on each database without mentioning any train/validation holdout or comparable tuning of the SDV baseline.
6. **Inflated / Pooled `RC-TGAN-2` Reporting in Table 1:** Six of eight databases have no grandparent tables and simply copy `RC-TGAN-1`'s numbers verbatim into the `RC-TGAN-2` column (bolding both columns). The headline `+16.53%` LD / `+24.35%` P-C LD relative improvements for `RC-TGAN-2` average over all 8 databases (including the 6 unchanged ones), whereas on the **2 grandparent-eligible databases alone** (`Biodegradability*`, `Mutagenesis*`), `RC-TGAN-1` actually **underperforms SDV** sharply on `P-C LD` (`08.92%` vs. `27.45%` on Biodegradability; `24.20%` vs. `26.50%` on Mutagenesis) and `Mutagenesis LD` (`40.80%` vs. `42.30%`), while `RC-TGAN-2` achieves `+9.19%` LD and `+13.25%` P-C LD relative to SDV.
7. **Severe Relational Fidelity Failures on Complex/Temporal DBs Even Under Linear Logistic Detection:** On `Airbnb`, both `RC-TGAN-1` and `RC-TGAN-2` lose to `SDV` on `P-C LD` (`06.50%` vs. `08.63%`, implying logistic classifier $\text{au\_roc} \approx 0.9675$). On `Walmart`, `SDV` gets `00.03%` and `RC-TGAN` gets `15.67%` ($\text{au\_roc} \approx 0.9217$). Across all 8 databases, mean `P-C LD` remains only `34.33%` (compared to `56.93%` standalone `LD`), which the authors explicitly acknowledge in Section 4.3 and Section 5.
8. **Linear-Only Detector Weakness:** Using only logistic regression (`LD` / `P-C LD`) can miss nonlinear joint/marginal artifacts and completely ignores sequential/temporal structure on Rossmann, Walmart, Airbnb, Telstra, WDI, and Coupon.
9. **Mathematical, Notational, Citation, & Typographical Bugs in `RCTGAN_ICASSP.tex`:**
   * **Eq. (1) prose mismatch (p. 2, line 94):** Eq. (1) writes $V(D, G)$, but the explanatory text says $V(D, \theta)$ and writes $G(x)$ instead of $G(z)$.
   * **Eqs. (2)–(3) inverted sampling operator (pp. 2–3, lines 110, 114):** Writes $\mathbb{P}(\cdot) \sim \tilde{x}_k^{(i)}$ (distribution on LHS, random variable on RHS) instead of $\tilde{x}_k^{(i)} \sim \mathbb{P}(\cdot)$; Eq. (3) also writes plain $P_a$ instead of $\mathcal{P}_a$; both equations carry `\label{fig:...}` labels in LaTeX and are unreferenced in prose.
   * **Incorrect model/paper attribution (`Section 2.2`, p. 2, lines 95 & 97):** Calls `[8]` `FakeGAN` (actual title is *FakeTables* proposing `ITS-GAN`), and cites Gulrajani et al. (2017) `[14]` (*Improved Training of Wasserstein GANs*, i.e., WGAN-GP) as the definition of original WGAN.
   * **Figure 1 vs. Text index mismatch:** Text uses row index $k$; Figure 1 uses $m$ for generated/real child rows and omits grandparent variables from the generator expression inside the figure.
   * **Section numbering & spelling inconsistencies:** Section 1 roadmap uses Roman numerals (`Section II`–`V`) while `spconf.sty` renders Arabic (`1.`–`5.`); `Rossmann` (Sec. 4.1) vs. `Rossman` (Table 1); `hyperparamater` (line 156); `rows parents` (line 112); `CT-GAN` vs. `CTGAN`; `RC-TGAN1`/`RC-TGAN2` vs. `RC-TGAN-1`/`RC-TGAN-2`; `P-C LD` vs. `P-CLD`; Conclusion line 204 says *"extending conditional data to grandchild rows"* (meaning conditioning grandchild rows on grandparent rows).
   * **Non-standard dataset links & Zotero bib artifacts:** Walmart `[20]` links to `data.world/tommywilczek/walmart`; Biodegradability `[17]` & Mutagenesis `[18]` link only to chemistry/AI journal articles rather than relational DB dumps; compiled References (p. 5) leak Zotero `zSCC:` notes and an internal Cornell arXiv mirror URL (`arxiv-export-lb.library.cornell.edu`).

---

## Stage 2: Official Repository Forensic Audit

* **Official Repository URL:** `https://github.com/croesuslab/RCTGAN`
* **Branch:** `main`
* **Exact Commit SHA:** `e4e92cdca626709c3f95ecffa2fe401bf02df008` (commit message: `Merge pull request #14 from croesuslab/build_1_04`)
* **License (`LICENSE:1-38`):** **Apache License 2.0** (Copyright 2023, Croesus Lab) for RC-TGAN, incorporating **MIT-licensed** code from CTGAN (Copyright 2018, MIT Data To AI Lab). *(Packaging mismatch: `setup.py:84` classifier lists `License :: OSI Approved :: MIT License`, while `setup.py:101` sets `license='Apache license'`.)*
* **Codebase Provenance:** The package is a direct fork/repackaging of **SDV v0.13.1** (`rctgan/__init__.py:5-9`: `__author__ = 'MIT Data To AI Lab'`, `__version__ = '0.13.1'`), **CTGAN v0.5.1** (`rctgan/ctganpc/__init__.py:5-7`), and a vendored copy of **RDT 1.x** (`rctgan/rdt2/`) alongside an external dependency on **RDT 0.6.x** (`setup.py:19`, `rctgan/metadata/table.py:9`).
* **Top-Level Documentation & Entrypoint Caveat:**
  * `README.md:1-286` confirms the IEEE ICASSP 2023 venue (`README.md:267-275`), documents the API using `from rctgan.relational import RCTGAN` (`README.md:53`), gives a Biodegradability quickstart (`README.md:47-243`), and prints a hyperparameter table (`README.md:246-263`).
  * `EVALUATION.md:1-137` is a **verbatim unmodified leftover copy of SDV's evaluation docs** (`# SDV Evaluation`, importing `from sdv import SDV`, `from sdv.demo import load_demo`, `from sdv.evaluation import evaluate`, `from sdv.benchmark import run_benchmark`) and never mentions `rctgan`.
  * **Broken top-level wrapper (`rctgan/rctgan.py:12-59`):** `rctgan/__init__.py:14` exports `from rctgan.rctgan import RCTGAN`, a leftover SDV wrapper whose `fit()` invokes `self._model(metadata, root_path, **self._model_kwargs)` (`rctgan/rctgan.py:58`) with `DEFAULT_MODEL_KWARGS` containing `'metadata': None` (`lines 28-32`), passing `metadata` twice and `root_path` into `hyperparam`, and whose `sample()` forwards 4 arguments (`lines 108-113`) to `rctgan.relational.RCTGAN.sample(self)` (`rctgan/relational/rctgan.py:501`) which accepts **none**. Callers **must** import `from rctgan.relational import RCTGAN`.

### 2.1 Data Acquisition & Loader

* **Zero Paper-Benchmark Scripts or Data Loaders:** There are **no** download scripts, preprocessing scripts, schemas, or experiment runners for any of the 8 Table 1 databases (`Rossmann`, `Telstra`, `Walmart`, `World-indicators`, `Airbnb`, `Coupon`, `Biodegradability`, `Mutagenesis`).
* **Bundled Data (`rctgan/data/got_families/`):** Contains only a single tiny leftover SDV toy fixture (`characters.csv`: 7 data rows; `families.csv`: 4 data rows; `character_families.csv`: 12 data rows; `metadata.json`: 3 tables).
* **Leftover SDV S3 Demo Loader (`rctgan/demo.py:100-102, 281-318, 468-475`):** Points to SDV's legacy S3 bucket (`https://sdv-datasets.s3.amazonaws.com/{}.zip` and `datasets.csv`). `EVALUATION.md:108-137` prints SDV's historical demo table (including `airbnb-simplified` [2 tables, 5,751,408 rows, 22 cols], `rossmann` [3 tables, 2,035,533 rows, 21 cols], `walmart` [4 tables, 544,869 rows, 24 cols], `world_v1` [3 tables, 5,302 rows, 39 cols], `Telstra_v1` [5 tables, 148,021 rows, 23 cols], and `mutagenesis_v1` [3 tables, 10,324 rows, 26 cols], while `Biodegradability` and `Coupon` do not appear in that list), but no script in the repository loads or preprocesses these datasets.
* **Biodegradability Schema Disclosed Only in `README.md:47-180`:** Shows the exact 3-table schema (CSVs not bundled):
  * `molecule`: 328 rows × 4 cols (`molecule_id` [PK, string], `activity`, `logp`, `mweight`).
  * `atom`: 6,568 rows × 3 cols (`atom_id` [PK, string], `molecule_id` [FK → `molecule`], `type` [categorical]).
  * `bond`: 6,616 rows × 3 cols (`atom_id` [FK → `atom`], `atom_id2` [FK → `atom`], `type` [categorical], no PK). Notably, `bond` has **two foreign keys referencing `atom`**, contradicting Section 4.1's classification of Biodegradability as strictly "linear".

### 2.2 Preprocessing & Scaling Code (Dual-RDT Pipeline & Scaler Fit Scope)

`RCTGAN` applies **two separate, nested preprocessing stacks** mixing vendored `rctgan/rdt2` (RDT 1.x API) and external `rdt>=0.6.1,<0.7`:

1. **Parent/Ancestor Feature Encoding (`rctgan/relational/rctgan.py:30-39, 92-140, 195-213`):**
   * Fitted for every table that has children (`len(children) > 0`) via vendored `rctgan.rdt2.HyperTransformer`:
     * `categorical` → `FrequencyEncoder(add_noise=True)` by default (`ohe_for_parent=False`, `line 104`), or `OneHotEncoder()` if `ohe_for_parent=True` (`line 102`).
     * `numerical` → when default `if_gaussian_ht=True` and `num_transformers='gaussian'`, constructor overrides `self.num_transformers = 'float'` (`lines 36-37`), fitting `FloatFormatter(missing_value_replacement='mean')` (`line 111`) in pass 1, followed by a **second-pass `gaussian_ht()`** (`lines 124-132, 204-207`) fitting `GaussianNormalizer()` (copulas parametric univariate CDF → standard normal inverse CDF $\Phi^{-1}$, requiring external `copulas` at `rctgan/rdt2/transformers/numerical.py:259-266`) across **all** pass-1 transformed parent columns (categoricals, numericals, and datetimes alike!).
     * `datetime` → `OptimizedTimestampEncoder(missing_value_replacement='mean', datetime_format=meta_fields[field]['format'])` (`lines 115-119`; raises `KeyError('format')` if metadata omits `'format'`).
   * **Silent `boolean` Column Drop Bug:** Both `rdt2_transform()` (`rctgan/relational/rctgan.py:96-119`) and `keep_data_col()` (`lines 141-150`) check only `'categorical'`, `'numerical'`, and `'datetime'`. Any column declared `{'type': 'boolean'}` in `Metadata` is **silently excluded** from both parent conditioning and child table synthesis!
2. **Target-Table Encoding Inside `CTGAN` / `PC_CTGAN` (`rctgan/tabular/base.py:135-146`, `rctgan/tabular/ctganpc.py:303-340`, `rctgan/metadata/table.py:9, 112-128, 485`, `rctgan/ctganpc/data_transformer.py:37-109`):**
   * Layer 1 (`rctgan.metadata.Table`): Transforms target `data` AND already-transformed `parent_data` (`_metadata_pc`, `tabular/ctganpc.py:312-333`) using **external `rdt>=0.6.1,<0.7`** (`NumericalTransformer` with `rounding='auto'`, `min_value='auto'`, `max_value='auto'`; `DatetimeTransformer(strip_constant=True)`; `BooleanTransformer`; `_DTYPE_TRANSFORMERS = {'O': None}` skips object/categorical columns).
   * Layer 2 (`rctgan.ctganpc.DataTransformer`): Fits vendored `rctgan.rdt2.transformers.ClusterBasedNormalizer(model_missing_values=True, max_clusters=min(len(data), 10))` (`data_transformer.py:49`, `rdt2/transformers/numerical.py:382-533` — sklearn `BayesianGaussianMixture`, `weight_threshold=0.005`, `STD_MULTIPLIER=4`, clipped to `[-0.99, 0.99]`) for continuous columns and `OneHotEncoder()` (`data_transformer.py:70`) for discrete columns.
3. **Scaler Fit Scope:** All transformers are fitted strictly on the `tables` dict passed to `RCTGAN.fit(tables)` (`rctgan/relational/rctgan.py:191-342`) and reused unmodified during `RCTGAN.sample()` (`lines 445, 494, 514`). Because the repo contains no train/test split, under the paper's full-database protocol all scalers/GMMs/copulas fit on the entire database population; if wrapped externally on an `ENTITY_HOLDOUT` split (`P02`), scalers will remain strictly train-only provided only train tables are passed to `fit()`.

### 2.3 Split Construction Code

* **None.** Zero train/validation/test split functions, entity holdouts, chronological splits, or cross-validation loops exist anywhere in the repository.

### 2.4 Model Implementation, Training & Sampling Code

1. **Cardinality / Child Row Count Modeling (`rctgan/relational/rctgan.py:245-270, 307-335, 452-466, 520-523`):**
   * **Mechanism (completely absent from the paper):** During `fit()`, for every parent table (both root tables at `lines 245-270` and intermediate parent tables at `lines 307-335`), `RCTGAN` computes exact per-parent child counts via `tables[child_name].groupby([foreign_key])[foreign_key].count()`, fills parents with zero children as `0`, and appends an integer column named `{child_name}_{foreign_key}_nb_occ` directly into the parent table's DataFrame `temp_table`.
   * The parent table's `CTGAN` / `PC_CTGAN` therefore **jointly models child cardinality alongside parent attributes** as a standard numerical column (with `min_value='auto'`, `max_value='auto'`, `rounding='auto'` via `Table`).
   * At synthesis time (`lines 452-466`), the generated `{child}_{fk}_nb_occ` column provides `_size_` (number of child rows generated per synthetic parent row), and all columns ending in `'_nb_occ'` are stripped at the end of `sample()` (`lines 520-523`).
   * **Dead code:** `self.size_stats` (`min`/`max`/`mean`/`std`, `lines 266-270, 330-334`) and `from scipy.stats import truncnorm, kstest` (`line 16`) are computed/imported but never referenced anywhere.
2. **Parent & Grandparent Conditioning (`rctgan/relational/rctgan.py:58, 152-189, 387-409, 435-490`):**
   * Default `"grand_parent": True` (`line 58`): default `RCTGAN` executes **`RC-TGAN-2`**; setting `grand_parent=False` gives `RC-TGAN-1`.
   * **Strictly 2-hop depth limit (NO higher-level ancestors):** In `parents_input_add()` (`lines 170-172`), recursion is guarded by `if parent_name in list(self.metadata.get_parents(self.current_table)):`, which is True only for immediate parents and False for grandparents — hard-capping ancestor depth at **2** (parents + grandparents only). Likewise `granp_parent_transform_add()` (`lines 387-409`) traverses only immediate parents of `parent_name` without recursion.
   * **Unordered `set` column-order hazard:** `self.metadata.get_parents(table_name)` returns a Python `set` (`rctgan/metadata/dataset.py:120, 211`). Converting `list(self.metadata.get_parents(...))` (`rctgan/relational/rctgan.py:158, 429`) relies on `set` iteration order, which can change across Python processes (`PYTHONHASHSEED`) after pickling, silently permuting concatenated parent feature columns for multi-parent tables ($q > 1$).
3. **Multi-Parent Foreign-Key Synthesis ($q > 1$ or multiple FKs to same parent) (`rctgan/relational/rctgan.py:450-498`):**
   * When `len(parents_name) > 1` or a parent has $> 1$ FK to `child` (`else:` branch, `lines 467-490`):
     * Picks an arbitrary first parent `enc_parent = parents_name[0]` and first FK `enc_foreign_key = list(...)[0]` (`lines 450-451`), uses **only** `enc_parent`'s `*_nb_occ` to set total child count, and duplicates `enc_parent` rows via `dupli_rows()` (`lines 468-470`).
     * For **every remaining parent / FK** (`lines 473-489`), **ignores their `*_nb_occ` cardinality columns** and assigns foreign keys via **uniform random sampling with replacement** (`random.choices(tables_transformed[parent_name].index, k=len(table_transformed))`, `line 479`)! On Biodegradability `bond(atom_id, atom_id2)`, this pairs `atom_id2` uniformly across *all* synthetic atoms from *all* molecules, violating molecule locality.
   * **Traversal crash bug (`lines 449-498`):** Lines 492–498 (`children = list(self.metadata.get_children(child))`, `self.transform(child, sampled_data[child])`) sit **outside** `if all_parents_sampled:` (`line 449`). If a multi-parent table itself has children (`len(children) > 0`), the first visit when `all_parents_sampled == False` immediately raises `KeyError(child)` on `sampled_data[child]` (`line 494`).
4. **CRITICAL FINDING — `PC_CTGANSynthesizer` Discriminator Does NOT Condition on `parent_data` (`rctgan/ctganpc/synthesizers/ctganpc.py:19-60, 772-882`):**
   * **Backbone & WGAN-GP confirmed:** `Generator` (`lines 79-95`) stacks `Residual` blocks (`Linear → BatchNorm1d → ReLU → concat`, `lines 62-76`) + output `Linear` + `_apply_activate` (`tanh` for continuous scalar, Gumbel-Softmax `tau=0.2` for discrete/mode indicators, `lines 644-662`). `Discriminator` (`lines 19-60`) is a PacGAN (`pac=10`) WGAN-GP critic (`Linear → LeakyReLU(0.2) → Dropout(0.5)` + final unbounded `Linear(dim, 1)`, gradient penalty `lambda_=10` at `lines 35-54`, Wasserstein loss `loss_d = -(mean(y_real) - mean(y_fake))` at `line 846`, Adam `betas=(0.5, 0.9)`, `discriminator_steps=1`).
   * **Discriminator completely ignores `parent_data`:**
     * `Generator` input dim (`lines 772-776`): `self._embedding_dim + self._data_sampler.dim_cond_vec() + data_dim_pc` (receives `[fakez, c1, real_parent]`).
     * `Discriminator` input dim (`lines 779-783`): `data_dim + self._data_sampler.dim_cond_vec()` (**NO `data_dim_pc`!**).
     * Both critic calls (`lines 832-841` in D-step; `lines 868-871` in G-step) pass only `[fakeact, c1]` and `[real, c2]` to `discriminator(...)` — **`real_parent` is never passed to the critic!**
   * **Severe Training-Loop Misalignment Bug (`ctganpc.py:808-882`):**
     * In the D-step (`lines 813-826`): `fakez` concatenates unpermuted discrete condition `c1`, then `perm = np.random.shuffle(...)` samples `(real, real_parent)` satisfying **`c2 = c1[perm]`**, and `line 825` concatenates `input_generator = torch.cat([fakez, real_parent], 1)` — pairing `c1` with a mismatched permuted `real_parent`!
     * In the G-step (`lines 853-882`): a **new** `condvec` (`c1, m1`) is sampled (`line 854`) **without resampling `real_parent`**, so `line 864` feeds the **stale `real_parent`** from the preceding D-step alongside the new independent `c1`, and `loss_g = -torch.mean(y_fake) + cross_entropy` (`line 878`) penalizes only unconditioned critic score `y_fake = discriminator([fakeact, c1])` plus `_cond_loss(fake, c1, m1)`.
     * **Mathematical consequence:** No term in either `loss_d` or `loss_g` couples `fake` to `real_parent`; a generator ignoring `real_parent` entirely achieves the exact global optimum of the implemented objective! Any cross-table improvement in the released code arises purely from parent-side cardinality modeling (`*_nb_occ`) and CTGAN's stronger single-table marginals relative to SDV's Gaussian Copula (`HMA1`).
   * **Additional Sampling Bugs in `PC_CTGANSynthesizer` (`ctganpc.py:943-997`):**
     * `Parent_index` corruption (`lines 988-991`): `if sum(sizes) == len(sizes): data["Parent_index"] = range(len(data))` silently corrupts foreign keys whenever `sizes` contains both `0` and `≥ 2` values summing to `len(sizes)` (e.g., `[2, 0]`).
     * All-zero cardinality crash: if all sampled `*_nb_occ == 0`, `tabular/ctganpc.py:407-408` returns an empty `pd.DataFrame()` missing `"Parent_index"`, crashing `relational/rctgan.py:373` (`merge(on=["Parent_index"])`) with `KeyError`.
     * Deprecated `DataFrame.append()` (`ctganpc.py:957, 994`, `tabular/base.py:241`, `demo.py:224, 253`) breaks on `pandas >= 2.0`.
     * `condition_column` shape bug (`ctganpc.py:946-947, 966-967`): `global_condition_vec` has fixed batch length `self._batch_size`, crashing on final chunk `n < self._batch_size`.
5. **Default Hyperparameters & Randomness (`rctgan/relational/rctgan.py:42-66, 192-194, 504-506`):**
   * Defaults in `RCTGAN.default_hyperparam()`: `embedding_dim=128`, `generator_dim=(256, 256)`, `discriminator_dim=(256, 256)`, `generator_lr=2e-4`, `generator_decay=1e-6`, `discriminator_lr=2e-4`, `discriminator_decay=1e-6`, `batch_size=500`, `discriminator_steps=1`, `log_frequency=True`, `pac=10`, **`epochs=1000`** (`line 54`, contradicting `README.md:259` and `CTGAN`/`PC_CTGAN` class defaults of `epochs=300` at `tabular/ctganpc.py:201, 455` and `ctganpc.py:149, 574`), `grand_parent=True`, `cuda=True`, `rounding='auto'`, `min_value='auto'`, `max_value='auto'`.
   * Seeding (`seed=None` default): When an integer `seed` is passed, sets `random.seed`, `np.random.seed`, and `torch.manual_seed` (`relational/rctgan.py:192-194, 504-506`; `ctganpc.py:366-368, 476-478, 797-799, 934-936`), but omits `torch.cuda.manual_seed_all` and `cudnn.deterministic`.

### 2.5 Evaluation Code

* `rctgan/evaluation.py:1-140` is a leftover SDV v0.13.1 wrapper calling `sdmetrics.compute_metrics(metrics, real_data, synthetic_data, metadata=metadata)` (`line 135`) and returning `scores.normalized_score.mean()` (`line 138`).
* `rctgan/metrics/{relational,tabular,timeseries}.py` simply wildcard-import `sdmetrics.{multi_table,single_table,timeseries}`.
* **Zero paper evaluation scripts exist:** No code in the repository runs `LogisticDetection` (`LD`), `LogisticParentChildDetection` (`P-C LD`), or aggregates Table 1 across the 8 databases.

### 2.6 Dependencies, Syntax Verification & Build Risk

* **Read-Only Syntax Audit (`ast.parse`):** All **66 / 66** `.py` files under `croesuslab/RCTGAN` parse cleanly with **`0` syntax errors**.
* **Severe Packaging & Legacy Dependency Risks (`setup.py:12-22, 106`, `requirements.txt:1-2`):**
  * `requirements.txt` contains only `-e .[dev]`.
  * Hard Python cap: `python_requires='>=3.6,<3.10'` (`setup.py:106`).
  * Legacy upper caps: `rdt>=0.6.1,<0.7` (`line 19`, required because `rctgan/metadata/table.py:485` uses the removed RDT 0.6 `HyperTransformer(field_transformers=...)` API), `sdmetrics>=0.4.1,<0.5` (`line 20`), `pandas>=1.1.3,<2` (`line 17`, required by `DataFrame.append()` and `pandas.core.tools.datetimes._guess_datetime_format_for_array` at `rdt2/transformers/datetime.py:4`), `numpy>=1.20.0,<2` (`line 16`), `Faker>=3.0.0,<10` (`line 13`).
  * Duplicate pin: `tqdm` appears twice (`'tqdm>=4.15,<5'` at `line 18` and `'tqdm>=4.63.0,<4.64.1'` at `line 21`).
  * **8 mandatory runtime packages are completely missing from `setup.py` `install_requires`:** `torch` (`ctganpc.py:8`), `scikit-learn` (`rdt2/transformers/numerical.py:9`), `scipy` (`relational/rctgan.py:16`), `copulas` (`rdt2/transformers/numerical.py:260` — required on default `if_gaussian_ht=True`), `matplotlib` (`ctganpc.py:17`, unconditional top-level import), `psutil` (`rdt2/transformers/categorical.py:7`, unconditional top-level import), `joblib` (`ctganpc/data_transformer.py:7`), and `packaging` (`ctganpc.py:9`).
  * **Build risk:** Standard `pip install -e .` fails on Python ≥ 3.10 and even on Python 3.9 yields `ModuleNotFoundError` at import/fit time unless the 8 omitted runtime dependencies are installed manually. No custom C++/CUDA extensions exist (pure Python + PyTorch).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Dimension | Stage 1 (Paper Claim — `arXiv:2211.07588v1`) | Stage 2 (Repo Reality — `croesuslab/RCTGAN@e4e92cd`) | Severity & Exact Evidence |
| :--- | :--- | :--- | :--- |
| **Code Availability & Provenance** | Zero repo URL or version stated; claims modifying CTGAN inside SDV (Sec. 4.2). | Public Apache-2.0 / MIT repo forked from SDV v0.13.1 + CTGAN v0.5.1 + vendored RDT 1.x (`rdt2`) + external `rdt 0.6.x`. Top-level `from rctgan import RCTGAN` is broken; must use `from rctgan.relational import RCTGAN`. | **Medium** (`rctgan/__init__.py:9,14`; `rctgan/rctgan.py:28-59`; `LICENSE:1-38`) |
| **Discriminator Conditioning & Conditional Loss** | Sec. 3.1 claims conditional child modeling $\mathbb{P}_{T^{(i)}|\mathcal{P}_a(T^{(i)})}$; Fig. 1 ambiguously omits parent arrow to a binary `Fake/Real` Discriminator. | **Confirmed & worse than Fig. 1:** WGAN-GP critic (`pac=10`, `lambda_=10`) **never receives `parent_data`** (`input_dim = data_dim + dim_cond_vec`). Worse, D-step pairs unpermuted `c1` with permuted `real_parent`, and G-step reuses **stale `real_parent`** with a freshly drawn independent `c1`. Objective has zero gradient coupling `fake` to `real_parent`. | **Critical (Methodological)** (`rctgan/ctganpc/synthesizers/ctganpc.py:772-783, 813-882`) |
| **Cardinality / Fan-Out Modeling** | Completely omitted from the paper (no mention of how child row counts per parent are modeled or sampled). | Modeled by appending synthetic integer column `{child}_{fk}_nb_occ` to every parent table and learning it jointly in the parent's `CTGAN`/`PC_CTGAN`, then dropping `*_nb_occ` post-sampling. `self.size_stats` is dead code. | **High (Undisclosed Mechanism)** (`rctgan/relational/rctgan.py:245-270, 307-335, 452-466, 520-523`) |
| **Multi-Parent Foreign Keys ($q > 1$)** | Sec. 1 claims RC-TGAN inherently handles all 4 relationship schemas (incl. multi-parent & multi-child) without extra steps. | Picks arbitrary `parents_name[0]` from an unordered Python `set`, uses only its `*_nb_occ`, and assigns **all other parent FKs via uniform random sampling (`random.choices`)**, destroying cross-parent correlation. Also crashes (`KeyError`) if a multi-parent table itself has children. | **Critical (Broken Multi-Parent)** (`rctgan/relational/rctgan.py:158, 429, 450-498`; `metadata/dataset.py:120`) |
| **Grandparent / Ancestor Depth** | Sec. 1 & 3.3 claim conditioning on *"grandparent (or higher-level ancestor)"* rows (`RC-TGAN-2`). | Hard-capped at **2 hops** (parent + immediate grandparent only; non-recursive guard prevents great-grandparents). Default `grand_parent=True` means default `RCTGAN` = `RC-TGAN-2`. | **Medium** (`rctgan/relational/rctgan.py:58, 170-172, 387-409`) |
| **Preprocessing & Feature Types** | Zero preprocessing details reported; implies standard CTGAN mixed-type support. | Dual-RDT stack: parent features encoded with `FrequencyEncoder(add_noise=True)` + `FloatFormatter` + `OptimizedTimestampEncoder` + second-pass `copulas` `GaussianNormalizer`; target tables encoded with external `rdt 0.6.x` + VGM `ClusterBasedNormalizer`. **`boolean` columns are silently dropped!** | **High (Silent Data Loss)** (`rctgan/relational/rctgan.py:30-39, 92-150, 204-207`; `metadata/table.py:112-128, 485`) |
| **Datasets & Biodegradability Schema** | 8 datasets named with 0 row/table/column counts; Biodegradability classified as *"linear"* (Sec. 4.1). | Zero dataset scripts/configs for Table 1. `README.md:72-98, 178-180` reveals Biodegradability (`molecule` 328, `atom` 6,568, `bond` 6,616) has **two FKs from `bond` to `atom`** (multi-FK, not linear; triggers random `atom_id2` pairing!). `EVALUATION.md` is leftover SDV docs. | **Critical (Unreproducible Data)** (`README.md:72-98, 178-180`; `EVALUATION.md:108-137`; `rctgan/data/got_families/`) |
| **Hyperparameters & Default Epochs** | Sec. 4.2 claims per-table tuning without reporting a single hyperparameter or seed. | Zero Table 1 tuned configs in repo (only an illustrative Biodegradability snippet in `README.md:224-240` with `batch_size=10000` > table size). Code default `epochs=1000` contradicts `README.md:259` and `CTGAN`/`PC_CTGAN` defaults (`epochs=300`). | **High (Unreproducible Tuning)** (`rctgan/relational/rctgan.py:42-66`; `README.md:224-263`; `tabular/ctganpc.py:201,455`) |
| **Evaluation Code & Splits** | Table 1 reports `LD` and `P-C LD` (no holdout split, no SDs/seeds) on 8 DBs. | Zero `LD`/`P-C LD` benchmark scripts; `rctgan/evaluation.py` is an unmodified SDV wrapper around `sdmetrics<0.5`. Zero split logic anywhere in repo. | **Critical (Missing Benchmark Eval)** (`rctgan/evaluation.py:1-140`; `EVALUATION.md:1-137`) |
| **Sampling Edge Cases & Packaging** | Not discussed in paper. | `sum(sizes)==len(sizes)` FK corruption bug; all-zero cardinality `KeyError`; `pandas >= 2.0` `DataFrame.append` breakage; `python<3.10` cap; 8 missing runtime deps in `setup.py` (`torch`, `copulas`, `sklearn`, `scipy`, `matplotlib`, `psutil`, `joblib`, `packaging`). | **High (Build/Runtime Risk)** (`ctganpc.py:957,988-994`; `setup.py:12-22,106`) |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

1. **Does DISB need RCTGAN's `NO_HOLDOUT_POPULATION` SDV-`LD` protocol for a fair head-to-head comparison?**
   * **No.** Reproducing RCTGAN's published Table 1 (`NO_HOLDOUT_POPULATION` + linear `LD` / `P-C LD` on 8 unspecified database snapshots with undisclosed per-table tuned hyperparameters) is neither possible (missing data prep, configs, seeds, and eval scripts) nor scientifically sound for Paper 4 (no holdout generalization test, no temporal dynamics evaluation).
   * **Recommended Integration Role:** Treat `croesuslab/RCTGAN` strictly as a **relational non-temporal GAN baseline** run on our canonical shared pipelines:
     * **`P02` (`ENTITY_HOLDOUT`: Rossmann 892/223, Airbnb 8k/2k, Berka 3.6k/900)** — fit `from rctgan.relational import RCTGAN` exclusively on the training entities (`train` parent/child tables), synthesize matched test-entity counts, and evaluate on the identical canonical `P02` evaluator (`MLD-TS`, `LD-SR`, Dynamic `F/T/A/1-D1`, Daily `W1`, Sunday persistence, `MLE-TS`).
     * **`P03` (`NO_HOLDOUT_POPULATION`: Walmart, Citi Bike)** — fit `RCTGAN` on the canonical fixed reference cohort (parent + child tables) and evaluate with the identical canonical `P03` evaluator (sorting synthetic child rows chronologically within each parent entity before computing dynamic metrics).
   * **Baseline Fidelity Policy:** Run the upstream `PC_CTGANSynthesizer` algorithm unmodified when reporting verbatim `RCTGAN` baseline numbers (matching Seq2Synth/upstream semantics), while explicitly documenting its unconditioned-critic defect (`ctganpc.py:779-882`) as a root cause of weak cross-table/temporal fidelity.

2. **Methodological Flaws Requiring Clean, Leak-Free Evaluation:**
   * **Zero intra-entity temporal modeling:** RCTGAN generates child rows for a parent as conditionally i.i.d. draws (`NFE = 1`), lacking autoregressive lag structure, sequence ordering, calendar alignment, or Sunday/holiday persistence. Evaluating it on `P02`/`P03` temporal metrics (`MLD-TS`, `F/T/A/1-D1`, Sunday persistence, `MLE-TS`) cleanly exposes the exact static-relational vs. sequential-temporal boundary.
   * **No holdout split & unvalidated per-table tuning in the original paper:** Clean `P02` `ENTITY_HOLDOUT` prevents entity memorization and ensures fair, fixed-hyperparameter or train-only-validated comparisons.
   * **Unconditioned critic & random multi-parent pairing:** On 2-table single-FK schemas (`Rossmann` store→sales, `Airbnb` user→sessions, `Walmart` store→sales) and 3-table linear/tree schemas (`Berka` client/account→trans), RCTGAN avoids the random multi-parent `random.choices` path (`rctgan/relational/rctgan.py:479`) — except where a child has multiple FKs — but still suffers from the unconditioned critic (`ctganpc.py:779-882`).
   * **Wrapper hygiene required on `P02`/`P03`:** Declare all boolean indicators (e.g., Rossmann `Open`, `Promo`, `SchoolHoliday`; Walmart `IsHoliday`) as `'categorical'` or `'numerical'` in RCTGAN `Metadata` to prevent silent column dropping (`rctgan/relational/rctgan.py:96-119, 141-150`), supply explicit `'format'` on every `'datetime'` column (`line 118`), set an explicit `seed`, and assert `Parent_index` integrity whenever any synthetic parent generates `0` children (`ctganpc.py:988`).

3. **Exact DISB Packing Contract Contrast (on `P02` & `P03`):**
   * **RCTGAN representation:** Splits an entity into an independent static parent table (augmented with scalar count `*_nb_occ`) and an unordered multiset of child rows sampled i.i.d. per row (`NFE = 1`, no window `W`, no active mask `m`, no supplied calendar/roster design `D`, no cross-step correlation).
   * **DISB (`WindowAxial`) packing contract on `P02` & `P03`:**
     * **Window `W`, `p/q`, active mask `m`:** Packs each entity's full ordered longitudinal sequence into a fixed horizon `W` with explicit binary active mask `m` (handling variable entity lengths cleanly instead of scalar `*_nb_occ` + i.i.d. draws), separating `p` static parent/entity attributes from `q` dynamic per-step mixed-type child attributes.
     * **Supplied design `D`:** Explicitly conditions on known calendar/schedule/roster covariates (e.g., dates, day-of-week, store promos/holidays on `P02` Rossmann; canonical store-department roster on `P03` Walmart), which RCTGAN must instead hallucinate independently per row.
     * **Encoder & blockwise recoupling:** Uses mixed-type continuous/categorical encoding with blockwise recoupling across static parent features and temporal step blocks, jointly preserving parent→child conditional distributions AND intra-entity lag/autocorrelation dynamics (fixing both RCTGAN's missing temporal coupling and its unconditioned-critic flaw).
     * **Conditional tasks:** Uses direct paired training for fixed conditioning designs (`D`) and frozen-network SMC (Algorithm 11) for arbitrary post-hoc conditioning/infilling, whereas `PC_CTGAN` has no valid conditional sampling over arbitrary subsets (`tabular/ctganpc.py:393-397` raises `TypeError`).

---

## Stage 5: Reproducibility Verdict (Per Experiment / Component)

| Experiment / Component | Datasets & Task | Verdict | Strict Evidence & Exact Blockers / Required Fixes |
| :--- | :--- | :--- | :--- |
| **Paper Table 1 Published Benchmark** | All 8 DBs (`Rossmann`, `Telstra`, `Walmart`, `World-indicators`, `Airbnb`, `Coupon`, `Biodegradability*`, `Mutagenesis*`) — `SDV` vs. `RC-TGAN-1` vs. `RC-TGAN-2` on `LD` & `P-C LD` (`NO_HOLDOUT_POPULATION`) | **`BLACK_BOX_AVOID`** | (1) **Zero dataset download/subsampling/preprocessing scripts** for all 8 DBs (only 23-row `got_families` toy fixture in repo; `Biodegradability`/`Mutagenesis` cite only journal articles); (2) **Zero per-table tuned hyperparameter configs** despite Sec. 4.2 tuning each table separately; (3) **Zero evaluation scripts** for Table 1's `LD`/`P-C LD` aggregation, zero random seeds, zero SDs, and unpinned SDV baseline; (4) **Unconditioned critic + stale/permuted `real_parent` bug** (`ctganpc.py:779-882`) prevents verifying Table 1's claimed parent/grandparent gains. |
| **Standalone `croesuslab/RCTGAN` Generator on Canonical `P02` & `P03`** | Relational non-temporal baseline on **`P02`** (`Rossmann`, `Airbnb`, `Berka` — `ENTITY_HOLDOUT`) & **`P03`** (`Walmart`, `Citi Bike` — `NO_HOLDOUT_POPULATION`) via our canonical `evaluate.py` | **`ALMOST_SURELY_REPRODUCIBLE`** | All 66 `.py` files pass `ast.parse` (`0` syntax errors) and core `RCTGAN.fit()`/`sample()` (`rctgan/relational/rctgan.py`) + `PC_CTGANSynthesizer` (`ctganpc.py`) are complete, pure-Python/PyTorch (no custom CUDA extensions). Requires **small, fully documented fixes** in an isolated `models/rctgan/` env: (1) use **Python 3.9** legacy venv satisfying `setup.py:106` (`<3.10`), `pandas<2`, `numpy<2`, `rdt>=0.6.1,<0.7`, `sdmetrics>=0.4.1,<0.5` (or patch 4 `DataFrame.append` calls if modernizing); (2) manually install 8 deps omitted from `setup.py` (`torch`, `scikit-learn`, `scipy`, `copulas`, `matplotlib`, `psutil`, `joblib`, `packaging`); (3) import `from rctgan.relational import RCTGAN` (bypassing broken `rctgan/rctgan.py`); (4) type booleans as `'categorical'`/`'numerical'` in `Metadata` (avoiding silent drop at `relational/rctgan.py:96-150`), provide datetime `'format'`, pass explicit `seed`, and guard zero-child `Parent_index` edge case (`ctganpc.py:988`). |
