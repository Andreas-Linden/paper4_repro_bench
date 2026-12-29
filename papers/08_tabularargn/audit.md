# Paper Audit: TabularARGN (`08_tabularargn`)

* **Paper ID:** `08_tabularargn` (Category B, Roster #8)
* **Title:** *TabularARGN: A Flexible and Efficient Auto-Regressive Framework for Generating High-Fidelity Synthetic Data*
* **arXiv Version Audited:** `arXiv:2501.12012v2` (`cs.LG`, v1: `2025-01-21`, v2: `2025-02-06`)
* **Audit Status:** **Stage 1 (Paper-Only Extraction) COMPLETE** | Stages 2–5: `TBD in Stage 2–5`
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2501.12012v2.pdf`, `tex_src/paper.tex`, `tex_src/main/*.tex`, `tex_src/appendix/*.tex`, `tex_src/paper.bib`, and `tex_src/images/*.png`). No GitHub repositories or external web resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `tiwald2025tabularargn`).
* **Authors:** Paul Tiwald, Ivona Krchova*, Andrey Sidorenko*, Mariana Vargas Vieyra*, Mario Scriminaci, Michael Platzer (`*` denotes equal contribution).
* **Corresponding Authors:** Paul Tiwald (`paul.tiwald@mostly.ai`), Michael Platzer (`michael.platzer@mostly.ai`).
* **Affiliation:** MOSTLY AI, Vienna, Austria.
* **Venue & Formatting Provenance:** Compiled PDF (`2501.12012v2.pdf`, 23 pages) carries the page-1 footer **`Preprint.`** and arXiv margin stamp `arXiv:2501.12012v2 [cs.LG] 6 Feb 2025`. The LaTeX source loads `\usepackage[accepted]{icml2025}` (`icml2025.sty`), used here to display author identities on a preprint rather than an accepted ICML 2025 proceedings notice.
* **Paper-Claimed Code & Evaluator URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Code (Compiled PDF, Section 2.3 p. 3 & Table 4 p. 18):** `https://github.com/mostly-ai/mostlyai-engine/` (claimed license: **Apache v2 Open Source license**).
  * **Evaluation Framework (Compiled PDF, Appendix E p. 15 & References p. 10):** `https://github.com/mostly-ai/mostlyai-qa` (`MOSTLY AI - Quality Assurance`, 2024).
  * **Commented-Out LaTeX-Only Benchmark Repo (NOT in compiled PDF; commented out at `tex_src/appendix/experimental_setup.tex` L22):** `https://github.com/mostly-ai/paper-tabular-argn` — commented text claims it hosts all benchmark datasets, train/holdout splits, generated synthetic data, baseline preprocessing scripts, and run scripts. Because it is commented out, no benchmark-reproduction repo URL appears anywhere in `2501.12012v2.pdf`.
  * **DCR Embedding Model (Appendix E.2 p. 16 fn. 2):** `all-MiniLM-L6-v2` (`https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/`).
  * **Baseline Repositories (Table 4, p. 18):**
    * `TabSyn` & `STaSY`: `https://github.com/amazon-science/tabsyn`
    * `TabMT`: `https://github.com/fangliancheng/TabDAR*` (*footnote states repo was **not publicly available** as of January 2025; authors received private code from Zhang et al., 2024a*)
    * `CT-GAN`: `https://github.com/vanderschaarlab/synthcity`
    * `UnmaskingTrees`: `https://github.com/calvinmccarter/unmasking-trees`
    * `SDV`: `https://github.com/sdv-dev/SDV`
    * `RC-TGAN`: `https://github.com/croesuslab/RCTGAN`
    * `REaLTabFormer`: `https://github.com/worldbank/REaLTabFormer`
    * `ClavaDDPM`: `https://github.com/weipang142857/ClavaDDPM`
* **Abstract Provenance Discrepancy (`arxiv_meta.xml` vs. `2501.12012v2.pdf`):** `arxiv_meta.xml` summary states *"By training on **all possible** conditional probabilities"*, whereas `paper.tex` / `2501.12012v2.pdf` abstract states *"By training on **randomized subsets of** conditional probabilities"* (while Section 5 Conclusion still says *"learns all conditional probabilities"*).

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * TabularARGN is a **shallow any-order auto-regressive neural network** inspired by NADE (Uria et al., 2016) that models the joint distribution $p(\mathbf{x})$ as a product of discrete conditional probabilities across **three dimensions**: discretized columns (sub-columns), time steps (sequential tables), and tables (parent flat context → child sequential table).
  * **Transported object:** Exclusively **discretized categorical sub-columns** $x_1, \dots, x_D$. Unlike diffusion models, continuous VAEs, or text-serialized LLMs, every raw column regardless of type is deterministically encoded into one or more categorical sub-columns before training and decoded back after sampling.
* **Mixed-Type Discretization & Encoding Strategies (Section 3.1 & Appendix A):**
  * **Privacy-safe domain pre-analysis:** Before training, rare categorical values are collapsed into a single category (to guard against value-range membership inference), and numerical/datetime ranges are clipped to suppress individual outliers (e.g., age 123). Exact rarity thresholds and clipping quantiles are **not specified** in the paper.
  * **Categorical:** Kept categorical; missing/empty values encoded as a dedicated category.
  * **Numerical (auto-selected among 3 strategies; automatic selection rule not specified in paper):**
    1. *Numeric-Discrete:* Each unique numeric value becomes a distinct category.
    2. *Numeric-Binned:* Binned into at most **100 intervals** (percentile-based per Section 3.1) plus an explicit missing-value category; decoding draws **uniformly at random** within the sampled bin.
    3. *Numeric-Digit:* Floating-point numbers split into per-digit categorical sub-columns (e.g., `12.3` → sub-columns for `1`, `2`, `3`) plus sign and missing-value indicator sub-columns.
  * **Datetime:** Split into categorical sub-columns (`year`, `month`, `day`, `hour`, `minute`, `second`, optional `millisecond`). For sequential tables, an optional **relative datetime** mode normalizes the first sequence entry to $t = 0$ and encodes subsequent entries as time differences relative to the first entry.
  * **Character (short/medium strings):** Split character-by-character into categorical sub-columns up to max string length.
  * **Geospatial:** `(latitude, longitude)` converted into a hierarchical character sequence of OpenStreetMap QuadTiles with density-adaptive resolution, stored as multiple categorical sub-columns.
* **Backbone Architecture & Layer Size Heuristics (Sections 3.3, 3.5, 3.6 & Appendix B Table 1):**
  * **Flat Table Model:** For each sub-column $i \in \{1, \dots, D\}$ (cardinality $d_{\text{in}}$):
    1. *Embedding Layer:* Trainable lookup table mapping category to $\mathbf{e}_{x_i}$ of dimension $3 \cdot (d_{\text{in}})^{0.25}$ (Table 1).
    2. *Concatenation & Permutation Masking Layer:* Concatenates $[\mathbf{e}_{x_1}, \dots, \mathbf{e}_{x_D}]$ and, given a batch-level random permutation $\sigma \sim \text{Uniform}(S_D)$, zeros out $\mathbf{e}_{x_{\sigma(j)}}$ for all $j \ge i$ before passing to regressor $\sigma(i)$.
    3. *Regressor Block:* One or more feed-forward layers with **ReLU** activation and **dropout** during training; width heuristic $16 \cdot \max(1, \ln(d_{\text{in}}))$ (Table 1). *(Note: exact layer count and dropout rate are omitted from the compiled PDF; Table 1's caption defines $d_{\text{in}}$ as "cardinality of the input sub-column", whereas a commented-out draft caption defined it as input tensor dimension.)*
    4. *Predictor Layer:* Single linear layer of size equal to the sub-column's category count, followed by **softmax** (with optional temperature parameter) during generation.
  * **Sequential Table Model (Section 3.5 & Appendix D):**
    * Auto-regressive along **both column and time dimensions**: estimates $\hat{p}_{x_j, t=T}(x_j \mid x_{i<j, t=T}, \mathcal{H}_{0:T-1})$ (under active column permutation).
    * *History Encoder (`History Compressor`):* **LSTM** layer with dropout during training; hidden state size $32 \cdot \max(1, \ln(d_{\text{tgt}} \cdot s_{\text{q50}}))$ where $d_{\text{tgt}}$ is total concatenated sequential target embedding dimension and $s_{\text{q50}}$ is median sequence length (Table 1). Ingests temporally causally shifted concatenated embeddings $[\mathbf{e}_{x_1; 0:T-1}, \dots, \mathbf{e}_{x_D; 0:T-1}]$ (zero-padded at $t=0$; final step $t=T$ dropped).
    * Output $\mathcal{H}_{0:T-1}$ is concatenated with masked current-step column embeddings before entering each column's regressor.
  * **Two-Table / Flat-Context Conditioning (`Context Compressor` / Context Processor, Section 3.6):**
    * Embeds each flat parent-table column, concatenates them (total dimension $d_{\text{ctx}}$), and projects through a feed-forward layer with ReLU and dropout of width $64 \cdot \max(1, \ln(d_{\text{ctx}}))$ to produce $\mathbf{c}_{\text{context}}$.
    * Concatenated into every sequential column's regressor input at every time step: $[\mathbf{e}_{x_{i<j}; t=T}, \mathcal{H}_{0:T-1}, \mathbf{c}_{\text{context}}]$.
    * **Decoupled training, sequential table generation:** Flat model and sequential model train independently in parallel; during generation, the flat parent table is sampled first and supplied as conditioning context for generating the child sequential table.
* **Training Objective & Optimization (Section 3.4 & Appendix C):**
  * **Objective:** Multi-task teacher-forced maximization of expected any-order log-likelihood (equivalently minimizing summed categorical cross-entropy across all $D$ sub-columns, and across all time steps in the active window for sequential tables):
    $$\max_{\theta}\; \mathbb{E}_{\sigma \in \text{Uniform}(S_D)} \left[\sum_{i=1}^{D} \log p_{\theta}\bigl(x_{\sigma(i)} \mid x_{\sigma(<i)}\bigr)\right].$$
  * **Internal validation & stopping:** **10%** of the training dataset is held out internally as a validation set; validation loss is scored after every epoch.
  * **LR scheduler:** Halves learning rate after $K = 3$ consecutive epochs without validation-loss improvement.
  * **Early stopping:** Halts training after $N = 5$ consecutive epochs without validation-loss improvement; retains lowest-validation-loss weights ("converged model").
  * **Omitted from compiled PDF:** Optimizer name, initial learning rate, batch size schedule, dropout rate, weight decay, and exact number of regressor hidden layers. *(Commented-out draft text in `tex_src/appendix/heuristics.tex` L23–106 mentions S/M/L presets, memory/dataset-dependent batch sizes clipped to `[8, BS_max]`, and $\text{lr} = 0.001 \sqrt{\text{BS}_{\text{trn}}/32}$, none of which appear in the compiled PDF.)*
* **Differential Privacy Support (Section 2.3, Section 4, Appendix F):**
  * Optional **DP-SGD** via **Opacus** (Yousefpour et al., 2021).
  * Fixed DP hyperparameters across all DP benchmarks (Appendix F, p. 17): `noise_multiplier = 1.5`, `max_grad_norm = 1`, $\delta = 1 \times 10^{-5}$.
  * Stopping is still governed by validation-loss convergence; the achieved privacy budget $\epsilon$ at convergence is reported post hoc (Table 8: mean $\epsilon \in [1.238, 3.826]$).
* **Conditioning Mechanism & Claimed Sampling Flexibility (Sections 2.3, 3.2, 3.6):**
  * Any-order permutation training learns $\hat{p}(x_i \mid \{x_j : j \in S\})$ for arbitrary subsets $S \subseteq \{1, \dots, D\} \setminus \{i\}$, enabling inference-time conditional/seeded generation on any column subset, missing-value imputation, statistical fairness adjustments (citing Krchova et al., 2023), and temperature-scaled sampling without retraining.
  * **Empirical scope note:** None of these conditional subset, imputation, fairness, or temperature-scaling capabilities are evaluated in Section 4 or Appendix G; all reported experiments evaluate unconditional flat synthesis or flat-parent-conditioned sequential synthesis.
* **Sequence Length & Extrapolation Contract (Section 3.5 & Appendix D):**
  * **Variable lengths (including length 0) & irregular time steps:** Handled via **two synthetic numerical positional columns** prepended/added during preprocessing:
    1. *Sequence Length Column:* Constant across all rows of an entity's sequence, storing total length $T$.
    2. *Counting Index Column:* Integer step counter $1, 2, \dots, T$.
  * **Generation contract:** At $t = 1$, the model samples the sequence length (optionally conditioned on flat context $\mathbf{c}_{\text{context}}$), freezes it for all subsequent time steps, and deterministically increments the counting index from $1$ up to the sampled length.
  * **Max Sequence Window (Training):** Default **`100` time steps** (tunable). For sequences exceeding 100 steps, each batch uniformly samples a random starting index per sequence (with boundary corrections so start/end steps are not underrepresented) and computes gradients only on that 100-step subsequence. At inference, full sequences are generated step-by-step up to the predicted sequence length. Among benchmark datasets, this window activates only on **Berka** (avg length 234–236; Baseball avg ~7.1, California avg ~2.75).
  * **Extrapolation behavior:** Because all numerical columns (including `Sequence Length`) and datetimes are clipped and discretized onto training-derived ranges, TabularARGN is **strictly domain-bounded by design** and does not extrapolate values or sequence lengths beyond the training support.
* **Parameter Count:** **Not reported in the compiled PDF (`2501.12012v2.pdf`).** *(For reference only, a commented-out draft table in `tex_src/appendix/further_results.tex` L52–63 listed 129,768 params for TabularARGN on Adult and 465,973 on ACS-Income vs. ~10.6M–10.8M for TabSyn; this table was excluded from the published v2 PDF.)*
* **NFE / Forward Passes:**
  * **Training:** **1 parallel teacher-forced forward pass** per mini-batch updates all $D$ sub-columns jointly (for sequential tables, 1 LSTM unroll over $\min(T, 100)$ steps + parallel column regressors).
  * **Generation:** **Sequential auto-regressive passes**: **$D$ passes per flat row** (one per encoded sub-column), and **$T \times D$ sub-column sampling steps per sequential entity** of length $T$ (with $T$ sequential LSTM updates and $D$ column passes per step, preceded by $D_{\text{ctx}}$ passes to generate the parent flat row in two-table setups).

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (8 Tables Total — All in Appendix; 0 Tables in Main Body)

All 8 compiled tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/`:

| Table # | CSV File | PDF Location | LaTeX Label | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | App. B, p. 13 | `tab:heuristics` | Layer width heuristics for Embeddings, Regressors, Context Compressor, History Compressor. |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | App. F, p. 17 | `tab:datasets-flat` | 4 flat datasets (`Adult`, `ACS-income`, `Default`, `Shoppers`): exact train/holdout rows & cat/num feature counts. |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | App. F, p. 18 | `tab:datasets-sequence` | 3 two-table sequential datasets (`Baseball`, `California`, `Berka`): Sequential + Flat Context train/holdout rows, avg lengths, num/cat feature counts. |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | App. F, p. 18 | `tab:methods_repos` | 10 benchmark methods and their GitHub URLs (with footnote on private `TabDAR` repo for `TabMT`). |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | App. G, p. 20 | `tab:tabsyn-results` | `Adult` SDV (`Marginal`, `Joint`) + high-order (`α-Precision ↑`, `β-Recall ↓` *[sic]*) for 5 models (omits `UnmaskingTrees` & `TabularARGN-DP`). |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | App. G, p. 22 | `tab:flat_results` | 5 metrics (`Accuracy`, `Univariate Accuracy`, `Bivariate Accuracy`, `DCR Share`, `Generation Time (s)`) × 7 models × 4 flat datasets (`Mean [Min, Max]` over 5 runs). |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | App. G, p. 23 | `tab:sequential_results` | 6 metrics (adds `Coherence`; `Generation Time` omits `(s)`) × 6 models × 3 sequential datasets (`Mean [Min, Max]` over 5 runs per caption). |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | App. G, p. 23 | `tab:avg_epsilon` | Mean and Min/Max privacy budget $\epsilon$ at convergence for `TabularARGN-DP` across all 7 datasets (5 runs). |

* **Boldface Highlights Recorded in Tables 6 & 7 (with errors flagged):**
  * **Table 6 bolded cells:**
    * *Accuracy:* `TabSyn` (Adult `0.98`, Default `0.95`), `TabularARGN` (Adult `0.98`, Shoppers `0.95`, ACS-Income `0.98`).
    * *Univariate Accuracy:* `TabSyn` (Adult `0.99`, Default `0.97`), `TabularARGN` (Adult `0.99`, Shoppers `0.97`, ACS-Income `0.99`), **`TabMT` (ACS-Income `0.98` — BOLDING ERROR: `0.98 < 0.99`!)**.
    * *Bivariate Accuracy:* `TabSyn` (Adult `0.97`, Default `0.94`), `TabularARGN` (Adult `0.97`, Shoppers `0.94`, ACS-Income `0.98`).
    * *Generation Time (s):* `CTGAN` (Adult `0.15`, Default `0.17`, Shoppers `0.09`), `TabularARGN-DP` (ACS-Income `14.80`).
  * **Table 7 bolded cells:**
    * *Accuracy:* `TabularARGN` (Baseball `0.88`, Berka `0.79`, California `0.99`).
    * *Univariate Accuracy:* `TabularARGN` (Baseball `0.95`, Berka `0.87`, California `0.99`).
    * *Bivariate Accuracy:* **`TabularARGN` (Baseball `0.77` — BOLDING ERROR: `ClavaDDPM` is `0.84` and NOT bolded!)**, `TabularARGN` (Berka `0.68`, California `0.98`).
    * *Coherence:* `TabularARGN` (Baseball `0.91`, Berka `0.82`, California `0.98`).
    * *Generation Time:* `RC-TGAN` (Baseball `16.69`, California `249.29`), `TabularARGN` (Berka `64.91`).
* **Uncompiled Draft Tables in LaTeX Source (Excluded from PDF & CSVs):** `appendix/heuristics.tex` L30–60 (S/M/L layer drafts); `appendix/further_results.tex` L44–71 (`tab:flat_extra_results` with parameter counts & TabDDPM) and L78–105 (`tab:seq_extra_results`).

#### Figures (5 Compiled Figures Covering 6 Images + 1 Unused Image Asset = 7 Image Files)

Full inspection, axis details, caption/text separation, and pixel-calibrated training times are documented in [`figures_paper.md`](figures_paper.md):
* **Figure 1(a–b)** (`flat-model-trn.png`, `flat-model-gen.png`, p. 5): Flat training & generation architecture schematics.
* **Unused image asset** (`flat-model-trn-nocolor.png`): Monochrome duplicate of Fig. 1(a) not included in `paper.tex`.
* **Figure 2** (`sequential_model_with_context.png`, p. 7): Sequential + flat-context training architecture schematic.
* **Figure 3** (`results_mainbody.png`, p. 8): Main-body empirical Training Time [min] & Accuracy on `Adult` and `Baseball` (exact values printed on bars).
* **Figure 4** (`results_flat.png`, p. 19): Appendix empirical Accuracy & Training Time [min] on all 4 flat datasets (only place where training times for `ACS-Income`, `Default`, `Shoppers` appear).
* **Figure 5** (`results_seq.png`, p. 20): Appendix empirical Accuracy & Training Time [min] on all 3 sequential datasets (only place where training times for `California` and `Berka` appear).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (4 Flat + 3 Two-Table Sequential)

**Flat Datasets (Table 2, Appendix F p. 17):**

| Dataset | Paper Citation & Claimed Source | Total Rows | Train Rows | Holdout Rows | Cat. Feat. | Num. Feat. | Total Feat. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adult** | Dua & Graff (2019), UCI Adult Census (`http://archive.ics.uci.edu/ml/datasets/Adult`) | 48,842 | 24,421 | 24,421 | 8 | 6 | 14 |
| **ACS-income** | Ding et al. (2021); Flood et al. (2020), IPUMS CPS v8.0 (`doi:10.18128/D030.V8.0`) | 1,476,216 | 738,108 | 738,108 | 28 | 4 | 32 |
| **Default** | Yeh (2009), UCI Credit Card Default (`doi:10.24432/C55S3H`, accessed 2025-01-31) | 30,000 | 15,000 | 15,000 | 10 | 13 | 23 |
| **Shoppers** | Sakar & Kastro (2018), UCI Online Shoppers (`doi:10.24432/C5F88Q`, accessed 2025-01-31) | 12,330 | 6,165 | 6,165 | 8 | 10 | 18 |

**Sequential / Two-Table Datasets (Table 3, Appendix F pp. 17–18):**

| Dataset | Paper Citation & Claimed Source | Parent (Flat Context) Table | Parent Train / Holdout Entities | Parent Feat. (Num / Cat) | Child (Sequential) Table | Child Train / Holdout Rows | Avg. Len. (Train / Holdout) | Child Feat. (Num / Cat) |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Baseball** | Lahman (2023), Sean Lahman Baseball DB (`http://www.seanlahman.com/`, accessed 2025-01-12) | `players` | 10,000 / 9,878 (19,878 total) | 2 / 5 (7) | `fielding` | 71,095 / 70,747 (141,842 total) | 7.11 / 7.16 | 8 / 3 (11) |
| **California** | Cited as Pace & Barry (1997) *(erroneous citation — see Anomalies)* | `households` | 308,057 / 308,058 (616,115 total) | 10 / 0 (10) | `individuals` | 844,641 / 846,001 (1,690,642 total) | 2.74 / 2.75 | 15 / 0 (15) |
| **Berka** | Berka (1999), Kaggle PKDD'99 (`kaggle.com/datasets/marceloventura/the-berka-dataset`, accessed 2025-01-31) | `accounts` | 2,250 / 2,250 (4,500 total) | 4 / 1 (5) | `transactions` | 526,442 / 529,878 (1,056,320 total) | 234 / 236 | 9 / 2 (11; prose says "9") |

* **Raw column schemas, exact entity-ID keys, sequence ordering columns (e.g., year/date sorting for `fielding`, `transactions`, or `individuals`), and min/median/max sequence lengths** are **NOT reported** in the paper.

#### Preprocessing, Discretization, Rare-Category Handling & Post-Processing
* **TabularARGN internal preprocessing (Section 3.1, Appendices A & D):**
  * Rare categories collapsed into a single category; numerical/datetime domains clipped for outlier protection (thresholds not stated).
  * Automatic selection between Numeric-Discrete, Numeric-Binned (≤100 percentile intervals, uniform decoding within bin), and Numeric-Digit; missing values preserved as explicit categories.
  * Sequential tables augment each sequence with two numeric columns: `Sequence Length` and `Counting Index`.
  * Run with "default settings of TabularARGN" (Appendix F p. 18, containing unfilled placeholder *"as implemented in x"*).
* **Baseline preprocessing:** Section 4.2 (p. 7) states only that selected sequential baselines handle mixed-type variable-length two-table data *"at least after some basic pre-processing"*; Appendix F (p. 18) defers TabSyn/STaSy implementation details to Appendix G.2 of Zhang et al. (2024b). No explicit scaling, imputation, or post-processing/clamping rules for any baseline are documented in the paper.

#### Split Topology & Authors' Exact Motivation
* **Flat Datasets (`Adult`, `ACS-income`, `Default`, `Shoppers`):** **`50/50 RANDOM ROW HOLDOUT`** (exact equal-size 50% Training / 50% Holdout row split on all 4 datasets; plus an internal **10% validation split** carved from the training split inside TabularARGN for early stopping and LR halving).
* **Sequential Datasets (`Baseball`, `California`, `Berka`):** **`ENTITY_HOLDOUT` / `RELATIONAL_RDB` (50/50 parent-entity split)** — parent subjects (`players`, `households`, `accounts`) are partitioned ~50/50 into disjoint training and holdout entities (`10,000 / 9,878` on Baseball, `308,057 / 308,058` on California, `2,250 / 2,250` on Berka), with all child sequential rows assigned to their parent entity's split.
* **Authors' Exact Motivation for This Split:**
  1. **Equal-sized holdout for empirical privacy / overfitting audit (DCR Share):** Directly motivated by Platzer & Reutterer (2021):
     * Section 1 (p. 1): *"Synthetic data shall closely resemble original holdout samples drawn from the same distribution, without being any closer to the training data than holdouts are (Platzer & Reutterer, 2021)."*
     * Section 4 (pp. 6–7): *"Given that the training and holdout sets are of equal size, a DCR share of 50% indicates that synthetic samples are, on average, equally 'distant' from both sets. This provides empirical evidence for the privacy safety of the synthetic data by assessing the risk of sensitive information being leaked into the generated samples."*
     * Appendix E.2 (pp. 16–17): *"This metric assesses whether synthetic data points are closer to the training data than to a holdout set of the same size, serving as an indicator of potential overfitting... A value close to 0.5 suggests that the generative model has not overfitted and instead samples from the approximate distribution of the original data rather than copying from the training data."*
  2. **Subject-level grouping for sequential tables:**
     * Section 1 (p. 2): *"In the context of privacy protection, each data subject, whose privacy is to be safeguarded, is represented by a single row. Sequential tables, by contrast, contain multiple records per data subject, grouped by a unique key provided within the tabular data."*
* **Critical Split-Usage Observation:** Although every dataset uses an equal-sized 50/50 Train/Holdout split, **all fidelity metrics in Appendix E.1 (`Univariate Accuracy`, `Bivariate Accuracy`, `Coherence`) compare synthetic data against the TRAINING split ($\mathbf{X}_{\text{trn}}, \mathbf{C}_{\text{trn}}$), NOT the holdout split!** The holdout set is used solely in the DCR Share nearest-neighbor distance comparison (Appendix E.2, Eqs. 11–13). No downstream ML utility / TSTR evaluation is reported.

#### Evaluation Protocol (Appendix E & Appendix F)
* **Software Framework:** `mostlyai-qa` (Platzer & Reutterer, 2021; MOSTLY AI, 2024).
* **Fidelity Metrics — Low-Order Marginal Statistics (Appendix E.1):**
  * *Evaluation Discretization:* Numerical and DateTime columns are discretized into **10 deciles fitted on the original training data**. Categorical columns keep only the **top 10 most frequent categories** (all remaining categories discarded, remaining frequencies re-normalized).
  * *Univariate Accuracy:* Column-wise L1 accuracy between 10-bin empirical distributions $\mathbf{X}_{\text{trn}}^{(m)}$ and $\mathbf{X}_{\text{syn}}^{(m)}$, averaged over columns $m = 1, \dots, D$. *(Intended formula: $1 - \frac{1}{2}\|\mathbf{X}_{\text{trn}}^{(m)} - \mathbf{X}_{\text{syn}}^{(m)}\|_1$; see Formula Anomaly #1 below.)*
  * *Bivariate Accuracy:* Entrywise L1 accuracy between normalized $\le 10 \times 10$ contingency tables $\mathbf{C}_{\text{trn}}^{(m,n)}$ and $\mathbf{C}_{\text{syn}}^{(m,n)}$, averaged over all $\binom{D}{2}$ strictly upper-triangular column pairs. For sequential datasets, both univariate and bivariate accuracies pool all child rows ignoring entity IDs.
  * *Coherence Accuracy (Sequential only):* For each data subject ($N$ entities), randomly draw **one pair of consecutive time steps** $(t, t+1)$ → pivot to a wide $N \times 2D$ table $(A, A', B, B', \dots)$ → compute normalized contingency tables $\mathbf{C}^{(m, m')}$ for each column against its next-step counterpart → average column-wise L1 accuracy across $m = 1, \dots, D$.
  * *Overall Accuracy:* $\frac{1}{2}(acc_{\text{univariate}} + acc_{\text{bivariate}})$ for flat (Eq. 9); $\frac{1}{3}(acc_{\text{univariate}} + acc_{\text{bivariate}} + acc_{\text{coherence}})$ for sequential (Eq. 10).
  * *Unmeasured sequential dimensions:* The paper defines **no** parent-table fidelity score, **no** parent–child cross-table correlation metric, **no** sequence-length distribution accuracy metric, and **no** multi-lag ($>1$ step) temporal metric (only lag-1 consecutive pairs, 1 sampled pair per entity regardless of sequence length).
* **Supplemental High-Order / SDMetrics Check (`Adult` only, Table 5, Appendix G p. 20):**
  * Evaluates SDV (`sdmetrics`) column-wise density (`Marginal`) and pair-wise correlation (`Joint`) plus sample-level $\alpha$-Precision and $\beta$-Recall (Alaa et al., 2022) on 5 flat models (`TabularARGN`, `TabSyn`, `TabMT`, `STaSy`, `CTGAN`). Run count, spread, and whether evaluated against train or holdout are not specified.
* **Privacy Metric — DCR Share (Appendix E.2):**
  * Each sample is serialized into a semicolon-delimited text string (`value_col1;value_col2;...;value_colD`). For sequential data, all columns across all time steps of an entity are concatenated into one string and **truncated to the embedding model's context window**.
  * Embedded into $\mathbb{R}^{384}$ via pretrained `all-MiniLM-L6-v2`.
  * For each synthetic embedding $\text{emb}_i^{(\text{syn})}$, compute L2 nearest-neighbor distances $d_{\text{trn}}^{(i)}$ (in training set) and $d_{\text{hold}}^{(i)}$ (in holdout set); $\text{DCR share} = \frac{1}{N_{\text{syn}}}\sum_i \mathbb{I}(d_{\text{trn}}^{(i)} < d_{\text{hold}}^{(i)})$ (with `0.5` for exact ties). Target $\approx 0.50$.
* **Runtime, Hardware & Failure Criteria (Appendix F p. 17 & Appendix G):**
  * *GPU hardware (all models except UnmaskingTrees):* `AWS g5.2xlarge` (8 vCPUs, 32 GiB RAM, 1× NVIDIA A10G 24 GiB VRAM).
  * *CPU hardware (`UnmaskingTrees` + Adult CPU comparison):* `AWS p3.2xlarge` (8 vCPUs, 61 GiB RAM).
  * *Timeout / OOM rules:* Captions of Tables 6–7 state missing entries reflect OOM or single runs exceeding **16 hours** (yet `REaLTabFormer` on `Baseball` is reported with mean training time `1498.92 min ≈ 25.0 hours`!).
* **Synthetic Sample Count, Replicates & Random Seeds:**
  * *Synthetic volume $N_{\text{syn}}$:* Not explicitly stated (presumed equal to $N_{\text{trn}}$).
  * *Replicates:* Tables 6, 7, 8 and Figures 3, 4 report `Mean [Min, Max]` (not SD) over **5** independent full training+generation runs — contradicted by Figure 5 caption (*"at least three"* runs for sequential datasets).
  * *Seeds:* **No random seeds** (split seeds, model training seeds, sampling seeds, or coherence pair-sampling seeds) are reported anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **Misplaced Factor of $\frac{1}{2}$ and Syntax Typos in Fidelity Metric Equations (Appendix E.1, Eqs. 3–7, pp. 15–16):**
   * Eqs. (3), (5), and (7) write $\frac{1}{2}(1 - \|\cdot\|_1)$, which lies in $[-0.5, 0.5]$ for normalized probability vectors (cannot exceed `0.50`), contradicting reported scores up to `0.99`. The intended Total Variation accuracy is $1 - \frac{1}{2}\|\cdot\|_1 \in [0, 1]$.
   * Eq. (5) contains a stray `=` inside the double sum (`\sum_i \sum_j = |...|`); Eq. (6) omits `=` after $acc_{\text{bivariate}}$; Eq. (4) misplaces the superscript `(m)` into the subscript; Section E.1 overloads $D$ (number of columns) vs. Section 3.1/3.4 ($D$ = encoded sub-columns) and mixes lowercase $d$ with uppercase $D$ (and Section 3.3 writes $\mathbf{e}_{x_N}$ instead of $\mathbf{e}_{x_D}$).
2. **Table 7 Mathematical Contradiction #1 (`ClavaDDPM` on `Berka`):**
   * Table 7 reports `Univariate = 0.63 [0.63, 0.63]`, `Bivariate = 0.63 [0.63, 0.64]`, `Coherence = 0.38 [0.38, 0.39]`, whose Eq. (10) average is `(0.63 + 0.63 + 0.38) / 3 = 0.5467` ($\approx 0.55$), **not** the reported `Accuracy = 0.49 [0.49, 0.49]` (a `0.057` gap impossible under 2-decimal rounding; Figure 5 also plots `~0.492`). All other rows (except Anomaly #3) agree with Eq. (10) within rounding ($\le 0.007$).
3. **Table 7 Mathematical Contradiction #2 & Probable Copy-Paste (`RC-TGAN` on `California`):**
   * Table 7 reports **digit-for-digit identical** `Univariate` (`0.80 [0.79, 0.81]`), `Bivariate` (`0.71 [0.70, 0.72]`), and `Coherence` (`0.59 [0.58, 0.61]`) for `RC-TGAN` on both `Baseball` and `California`, whose average is `0.700` (max possible `0.713`), yet reports `California Accuracy = 0.72 [0.69, 0.74]` (max `0.74 > 0.713`!). Commented-out draft `tab:seq_extra_results` (`further_results.tex` L99) listed California `RC-TGAN` at `81.0% / 72.1% / 66.7%` (mean `73.3%`), strongly indicating the `Baseball` RC-TGAN component cells were accidentally copy-pasted into `California` in Table 7.
4. **Incorrect Boldface Highlights in Tables 6 & 7:**
   * Table 6 (`Univariate Accuracy`, `ACS-Income`): `TabMT` (`0.98`) is bolded alongside `TabularARGN` (`0.99`).
   * Table 7 (`Bivariate Accuracy`, `Baseball`): `TabularARGN` (`0.77`) is bolded as best even though `ClavaDDPM` scores **`0.84 [0.84, 0.85]`** (7 percentage points higher, not bolded!).
5. **Wrong Optimization Arrow in Table 5 (`β-Recall ↓`):**
   * Table 5 (p. 20) headers print `α-Precision ↑` and **`β-Recall ↓`**, whereas higher $\beta$-Recall indicates better sample-level diversity/coverage ($\uparrow$) in Alaa et al. (2022) and TabSyn (`TabMT = 49.2`, `TabSyn = 46.5`, `TabularARGN = 45.6` vs `CTGAN = 10.2`).
6. **Sequential Run-Count Contradiction:**
   * Figure 5 caption (p. 20) states sequential plots average over *"at least three"* runs, while Figure 3 caption (p. 8) and Table 7 caption (p. 23) state *"five"* independent runs.
7. **Timeout Cutoff Contradiction:**
   * Table 7 caption states missing values correspond to OOM or single runs > **16 hours** (`960 min`), yet Figure 3 / Figure 5 report `REaLTabFormer` on `Baseball` at **`1498.92 min`** (~25.0 hours).
8. **Figure 3 vs. Table 6 Rounding Discrepancy (`CTGAN` on `Adult`):**
   * Figure 3 prints `0.76` on the bar; Table 6 reports `0.77 [0.75, 0.78]` (unrounded mean $\approx 0.765$).
9. **Erroneous Dataset Citation (`California`):**
   * Appendix F (p. 17) cites `Pace & Barry (1997)` (the 20,640-row California *Housing* dataset) for a two-table 616,115-household / 1,690,642-individual `California` dataset (which originates from two-table Census/IPUMS data in ClavaDDPM).
10. **Feature-Count & Row-Count Prose Mismatches:**
    * Appendix F prose (p. 17) claims Berka sequential table has **"9"** features, whereas Table 3 (p. 18) lists **9 numerical + 2 categorical = 11** features.
    * Main text Section 4.1 (p. 7) describes `Adult` as *"24k rows"* (training split size) without specifying "training", while Appendix F (p. 17) states *"around 48k rows"* (total).
11. **Unfilled Template Placeholder & Text Artifacts in Published v2 PDF:**
    * Appendix F (p. 18): *"default settings of TabularARGN as implemented in **x**."*
    * Appendix G (p. 21): States that Table 6 (flat datasets) *"reports accuracy, univariate accuracy, bivariate accuracy, **coherence**, DCR share, and generation time"* — Table 6 has no Coherence metric.
    * Table 7 header omits `(s)` unit on `Generation Time` (present in Table 6).
    * Figure 5 abbreviates `TabARGN-DP` on `berka` vs `TabularARGN - DP` elsewhere.
12. **ACS-Income GPU Generation OOM vs. Reported Fidelity (`TabMT`, `TabSyn`):**
    * Table 6 reports `Accuracy`, `Univariate`, `Bivariate`, and `DCR Share` for `TabMT` and `TabSyn` on `ACS-Income`, yet leaves `Generation Time (s)` as `-` with caption stating *"generation runs that yielded an Out-of-Memory error in GPU."* (A commented-out line in `further_results.tex` L42 reveals inference had to fall back to CPU and was omitted as incomparable — omitted from published caption.)
13. **Selective Omission of `STaSy` on `ACS-Income`:**
    * Appendix G (p. 19) discloses that `STaSy` finished on `ACS-Income` *"but resulted in very low accuracy numbers. We refrain from publishing these numbers as they might stem from issues other than the method itself."*
14. **Severe Sequence Truncation in `Berka` DCR Share & Non-Public `TabMT` Code:**
    * DCR Share concatenates all columns across all time steps into one string and truncates to `all-MiniLM-L6-v2`'s context window. On `Berka` (avg length 234–236 × 11 features $\approx$ 2,580 fields/subject), the vast majority of each transaction history is truncated before embedding, limiting DCR sensitivity to late-sequence memorization.
    * `TabMT` was evaluated using non-public `TabDAR` code obtained privately (Table 4 footnote), creating a Stage 2–5 baseline-reproducibility risk for `TabMT`.
    * `Baseball` flat context split is slightly unequal (`10,000` vs `9,878`), marginally departing from the exact 50/50 assumption behind the 0.50 DCR baseline.

---

## Stage 2: Official Repository Forensic Audit

TBD in Stage 2–5

---

## Stage 3: Paper-vs-Repo Discrepancy Log

TBD in Stage 2–5

---

## Stage 4: Split Motivation & DISB Adaptation Decision

TBD in Stage 2–5

---

## Stage 5: Reproducibility Verdict (Per Experiment)

TBD in Stage 2–5
