# Paper Audit — #16: SDV / CPAR (`16_sdv_par`)

* **Master Roster Entry:** #16 — Category B (Sequential & Multi-Relational Mixed-Type Tabular Generators)
* **Paper ID:** `16_sdv_par`
* **Paper Inspected:** *Sequential Models in the Synthetic Data Vault* (`arXiv:2207.14406v1`, July 2022)
* **Current Status:** **Stage 1 Complete (Paper-Only Extraction)**. Stages 2–5 pending repository audit.
* **Epistemic Compliance:** Strictly paper-only; read exclusively from local `arxiv_meta.xml`, `2207.14406v1.pdf`, `tex_src/main-seq-sdv.tex`, `tex_src/references.bib`, `tex_src/main-seq-sdv.bbl`, and all 17 assets in `tex_src/`. No GitHub repos, external docs, or web pages accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **Title:** Sequential Models in the Synthetic Data Vault
* **arXiv ID & Version:** `arXiv:2207.14406v1` (submitted/published `2022-07-28T23:17:51Z`)
* **arXiv Categories:** Primary `cs.LG`; secondary `cs.MS`
* **arXiv Comment:** `17 pages, 8 figures` (verified against `2207.14406v1.pdf`: 17 pages, 8 compiled figures, 4 compiled tables, 2 algorithms)
* **Venue / Date:** arXiv preprint (2022). *Note internal date discrepancy:* `main-seq-sdv.tex` and the compiled PDF title block carry `\date{June 2022}`, whereas the arXiv stamp and `arxiv_meta.xml` record `28 Jul 2022`.
* **Authors (Metadata vs. Compiled PDF Discrepancy):**
  * **`arxiv_meta.xml` (3 authors):** Kevin Zhang, Neha Patki, Kalyan Veeramachaneni.
  * **Compiled `2207.14406v1.pdf` / `main-seq-sdv.tex` (4 entries, different 2nd/3rd order):**
    1. Kevin Zhang (`kevz@mit.edu`, MIT)
    2. Kalyan Veeramachaneni (`kalyanv@mit.edu`, MIT)
    3. Neha Patki (`neha@sdv.dev`, no affiliation line printed)
    4. The Synthetic Data Vault team\* (footnote `*`: *"All developers who have contributed to the open source SDV project"*)
* **Paper-Claimed Code URLs (Recorded as Paper Claims Only — Not Fetched in Stage 1):**
  * `https://github.com/sdv-dev/DeepEcho` — Abstract Footnote 1 in `2207.14406v1.pdf` / `main-seq-sdv.tex` *(omitted from `arxiv_meta.xml` summary)*.
  * `https://github.com/sdv-dev/SDV` — Abstract Footnote 2 in `2207.14406v1.pdf` / `main-seq-sdv.tex`, Bibliography Ref. `[2]` (`DataCebo`, `sdv-dev`), and `arxiv_meta.xml` summary.
* **Foundational SDV Reference Cited in Paper:** Patki, N., Wedge, R., & Veeramachaneni, K. (2016). *The Synthetic Data Vault*. 2016 IEEE International Conference on Data Science and Advanced Analytics (DSAA), pp. 399–410, Oct. 2016 (`doi:10.1109/DSAA.2016.49`, Ref. `[4]`).
* **Terminology Note (`PARSynthesizer` vs. Paper Naming):** The paper never uses the API class name `PARSynthesizer`. Throughout `2207.14406v1`, the end-to-end system is called **Sequential SDV**, and the neural sequential model is called **CPAR** (*Conditional Probabilistic Auto-Regressive* model) or **Conditional PARModel** (Figure 4). SDV ecosystem components mentioned in §1 include `SDV`, `CTGAN`, `SDGym`, `SDMetrics`, and `RDT` (*Reversible Data Transforms*).
* **BibTeX File:** [citation.bib](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/16_sdv_par/citation.bib)

---

### 1.2 Model & Paradigm Summary

* **Paradigm & Transported / Modeled Object:**
  * Two-stage decoupled generative framework (**Sequential SDV**, §2.2, Fig. 4) operating on denormalized **multi-sequence mixed-type tabular data** with optional unchanging sequence-level attributes (*context* $C^{(i)}$), a *sequence key* partitioning independent sequences $S^{(0)}, S^{(1)}, \dots$, and an optional *sequence index* (e.g., timestamp/date, regular or irregular).
  * **Stage A — Context Model (§2.2.2):** Pulls static context columns $C^{(i)}$ into a non-sequential *context table* (1 row per sequence) and fits a **Gaussian Copula** model (citing SDV `[4], [2]`) to capture cross-column correlations and synthesize novel entity contexts.
  * **Stage B — Sequential Model (`CPAR`, §3):** Fits a single shared autoregressive neural network across all separated sequences conditioned on their context $C^{(i)}$, estimating next-step probability distribution parameters $\pi^{(i)}_{(t,0)}, \dots, \pi^{(i)}_{(t,k-1)}$ for $S^{(i)}_t$ given $(C^{(i)}; S^{(i)}_0, \dots, S^{(i)}_{t-1})$ (Eq. 6), then sampling $S^{(i)}_t \sim f(\cdot; \pi^{(i)}_t)$ (Eq. 7).
* **Mixed-Type Handling (Paper Claims in §2.2.1 & §3.1–§3.2):**
  * **Preprocessing (§2.2.1, Reversible Transforms):**
    * *Missing Data:* Replace missing entries with the column average, and append a binary missingness indicator column (`0` = observed, `1` = missing). *(Note: paper does not state how missing categorical values are imputed.)*
    * *Categorical Data:* One-hot encoding of length $N$ for $N$ unordered categories.
    * *Continuous Numerical Data:* z-score standardization $Z(x) = (x - \mu)/\sigma$.
    * *Discrete Numerical Data:* min-max scaling $N(x) = (x - \min)/(\max - \min)$.
    * *Datetime / Boolean / Sequence Index:* Mentioned in §2.1.1 as supported data types, **but no numerical encoding or post-processing rule is specified anywhere in §2.2.1 or §3**.
    * *Normalization (Sequence Formatting):* Separate static context columns into the `Context Table`; split sequences into separate per-entity tables; prepend a `Start` row (`Start=1, data=0, Stop=0`) and append a `Stop` row (`Start=0, data=0, Stop=1`) using 2 added binary columns (`Start`, `Stop`) (Fig. 5).
  * **Per-Type Output Distribution Heads & Final-Layer Activations (§3.1.1–§3.1.2, §3.2.2):**
    * *Continuous Numerical (3 params: $\mu, \sigma, m$):* Gaussian density $f_{\mu,\sigma^2}(x)$ + missingness probability $m$. Paper claims **Softplus** on both $\mu$ and $\sigma$, and **Sigmoid** on $m$ *(see Anomaly A in §1.4: Softplus on $\mu$ contradicts z-scored inputs!)*. At sampling: sample $x \sim \mathcal{N}(\mu, \sigma^2)$; set missing with probability $m$.
    * *Discrete Numerical / counts (3 params: $r, \rho, m$):* Negative Binomial distribution $f_{r,\rho}(x)$ + missingness probability $m$. Paper claims **Softplus** on $r$, **Sigmoid** on $\rho$ *(activation of $m$ omitted for discrete in §3.1.2 bullets, presumably Sigmoid)* *(see Anomaly B: min-max $[0,1]$ floats contradict integer-count Negative Binomial support!)*. At sampling: sample from $\text{NB}(r, \rho)$; set missing with probability $m$.
    * *Categorical ($N$ params: $\pi_0, \dots, \pi_{N-1}$):* Categorical distribution via **Softmax** over $N$ classes. *(No missingness parameter $m$ is defined for categorical columns.)* At sampling: weighted random draw from categories.
    * *Sequence Termination (1 param: $\tau$):* Binary stopping probability $\tau = \pi^{(i)}_{(t,\tau)}$. Final activation is **missing in compiled PDF** due to an unfinished LaTeX comment (`% \item For the termination of the sequence, parameter $\tau$ uses [[ TODO ]] ?`, line 361). At sampling (§3.2.2): **deterministic threshold** — end sequence if $\tau > 0.5$.
* **Backbone Architecture (§3.1.2):**
  * **GRU** (`Cho et al., 2014`, Ref. `[1]`) placed **between two sets of dense layers**, using **Swish** activations (`Ramachandran et al., 2017`, Ref. `[5]`) in both sets of dense layers, followed by type-specific output activation heads.
  * **Unspecified architectural details:** Number of GRU layers, GRU hidden dimension, number/width of pre-GRU and post-GRU dense layers, dropout/normalization, exact context-injection topology (input concatenation vs. hidden-state initialization vs. both), and bidirectional/causal masking mechanics.
* **Training Objective (§3.1, Algorithm 1, Eqs. 1–5):**
  * Composite negative log-likelihood + binary cross-entropy loss summed across sequences $i$, timesteps $t$, and output dimensions/parameters (Eq. 1):
    * Continuous numerical (Eq. 2): $-\big(\log f_{\mu,\sigma^2}(x) + \log(1-m)\big)$ if observed; $-\log(m)$ if missing.
    * Discrete numerical (Eq. 3): $-\big(\log f_{r,\rho}(x) + \log(1-m)\big)$ if observed; $-\log(m)$ if missing.
    * Categorical (Eq. 4): Cross-entropy $-\sum_{j \in N} x_j \log(\pi_j)$.
    * Termination (Eq. 5): Binary cross-entropy $-\big(x\log(\tau) + (1-x)\log(1-\tau)\big)$ for $x \in \{0, 1\}$.
  * **Unspecified optimization details:** Optimizer (e.g., Adam), learning rate, batch size, sequence truncation/padding/BPTT schedule, regularization, random seed. Only training budget specified is **`128` epochs** (§4.1.1, p. 11).
* **Conditioning Mechanism:**
  * Two-step generation: (1) sample fresh synthetic context vector $C'^{(i)}$ from the Gaussian Copula context model; (2) condition CPAR on $C'^{(i)}$ alongside prior sequence steps $S'^{(i)}_0, \dots, S'^{(i)}_{t-1}$ to sample $S'^{(i)}_t$. Because outputs are distribution parameters rather than point predictions, multiple distinct sequences can be drawn even for the same context (§5.1).
* **Length & Extrapolation Contract:**
  * **Variable-length native generation:** Sequence length is dynamically determined during autoregressive rollout by stopping when $\tau > 0.5$ (§3.2.2).
  * **Arbitrary entity count:** User may specify any number of sequences to synthesize (default: same count as real dataset; §3.2.1, §4.3.2).
  * **Extrapolation / forecasting claim (§4.3.3):** Paper qualitatively claims CPAR can generate sequences of arbitrary length extending beyond the observed real date span (unlike non-sequential CTGAN, which interpolates within the observed timestamp range). **No quantitative extrapolation/forecasting experiment is performed.**
* **Parameter Count:** **Not reported in paper** (and cannot be derived from the paper alone because GRU/dense widths and depths are omitted).
* **NFE (Number of Function Evaluations):** **Not explicitly defined as NFE in paper.** By construction, generating one synthetic sequence of realized length $L_i$ requires `1` draw from the Gaussian Copula context model plus $L_i + 1$ autoregressive forward evaluations of the CPAR network (one per generated row plus the termination step where $\tau > 0.5$).

---

### 1.3 Complete Inventory of Tables, Algorithms & Figures

#### Compiled Tables (All Extracted Verbatim into `tables_paper/`)

| Table # | Location | LaTeX Label | Dataset | Description | CSV File |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Table 1** | §4.1.2, p. 12 | `table:nasdaq-dataset` | NASDAQ | Dataset schema & size summary (103 sequences, 25,784 rows, 8 cols: 3 context + 3 time-varying + key + `Date`) | [table_1.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/16_sdv_par/tables_paper/table_1.csv) |
| **Table 2** | §4.2.2, p. 13 | `table:results` | NASDAQ | Summary MSAS scores (`↑`, range `[0, 1]`) comparing `CPAR` vs. `CTGAN` across 7 aggregate statistics | [table_2.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/16_sdv_par/tables_paper/table_2.csv) |
| **Table 3** | Appendix A.1, p. 17 | *(none)* | NASDAQ | Per-column Statistic Similarity MSAS scores (`↑`) for `Open`, `Close`, `Volume` (`Mean`, `Median`, `Standard Deviation`) | [table_3.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/16_sdv_par/tables_paper/table_3.csv) |
| **Table 4** | Appendix A.2, p. 17 | *(none)* | NASDAQ | Per-column Inter-Row Similarities MSAS scores (`↑`) for lags $x = 1, \dots, 25$ across `Open`, `Close`, `Volume` | [table_4.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/16_sdv_par/tables_paper/table_4.csv) |

#### Compiled Algorithms

| Algorithm # | Location | LaTeX Label | Description |
| :---: | :--- | :--- | :--- |
| **Algorithm 1** | §3.1, p. 8 | `alg:cap` | One training epoch of CPAR over multi-sequence data (conceptual full-dataset accumulation pseudocode) |
| **Algorithm 2** | §4.2.1, p. 12 | `alg:multi-seq-sim-metric` | Multi-Sequence Aggregate Similarity (MSAS) using 2-sample Kolmogorov–Smirnov test (`1 - KS(X, X')`) averaged over columns |

#### Compiled Figures & Unreferenced Source Assets

* **8 compiled figures** (Figures 1–8) + **9 unreferenced assets** (8 earlier drafts + 1 unused `instacart_dataset_denormalized.jpg` whiteboard photo) = **17 total assets**, all visually inspected and documented in [figures_paper.md](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/16_sdv_par/figures_paper.md).
* **0 empirical plots** exist in `2207.14406v1`.

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Evaluated Datasets
* **ONLY ONE dataset** is evaluated in `arXiv:2207.14406v1`: a publicly available multi-sequence **NASDAQ stock prices** dataset cited via `[2]` (`https://github.com/sdv-dev/SDV`, §4.1.2, p. 11).
  * **Exact Paper-Reported Properties (Table 1, p. 12):**
    * Unique Sequences: `103` (each company's stock is one sequence; mean $\approx 250.33$ rows/sequence — no min/max/median sequence lengths reported)
    * Total Rows: `25,784`
    * Total Columns: `8`, consisting of:
      * Sequence Key (1 col): company identifier *(exact column name not printed in text)*
      * Sequence Index (1 col): `Date`
      * Context Columns (3 cols): `Sector`, `Industry`, `MarketCap`
      * Time-Varying Columns (3 cols): `Open`, `Close`, `Volume` *(identified only in Appendix Tables 3–4 captions, not in §4.1.2 prose!)*
  * **Date range, missingness rate, exact raw source URL/version, and stock symbol list:** Not reported in paper.
  * **Footnote 3 (p. 11):** *"We intend to add more results in the future as we collect more datasets."*
  * **Explicit Negative Confirmation (Zero Silent Omissions):** Despite later benchmarks evaluating SDV/PAR on datasets such as Airbnb, Rossmann, Berka, or Google Stock, **none of those datasets appear in `2207.14406v1`**. (An unused whiteboard sketch `instacart_dataset_denormalized.jpg` is present in `tex_src/`, but Instacart is never mentioned or evaluated in the manuscript.)

#### Models Compared & Training/Sampling Setup (§4.1)
1. **Sequential SDV (`CPAR`):**
   * Trained on the NASDAQ multi-sequence table with `sequence key`, `sequence index` (`Date`), and `context columns` (`Sector`, `Industry`, `MarketCap`) passed as parameters.
   * Training budget: **`128` epochs** (no batch size, LR, hidden dims, optimizer, hardware, or seed reported).
   * Sampling: Generate the **same number of sequences** as the real data (`103` sequences); CPAR determines row count per sequence automatically via termination head $\tau > 0.5$.
2. **Non-Sequential Baseline (`CTGAN`, Ref. `[6]` via SDV `[2]`):**
   * Trained on the exact same denormalized NASDAQ table for **`128` epochs**, treating the sequence key as an ordinary categorical variable and `Date` (sequence index) as a continuous variable.
   * Sampling: Generate the **same total number of rows** as the real data (`25,784` rows), then group rows by the categorical sequence key and sort within each group by `Date`.
* **Other Sequential Baselines:** **None** (no TimeGAN, DoppelGANger, TimeVAE, RNN/Transformer baselines).

#### Data Preprocessing, Scaling & Missingness (Paper Claims)
* General framework preprocessing is described in §2.2.1 (mean imputation + binary missing indicator; one-hot for categoricals; z-score for continuous numericals; min-max for discrete numericals; Start/Stop binary rows/columns).
* **Dataset-specific preprocessing gaps for NASDAQ:** The paper does **not** specify:
  * Whether `Open`, `Close`, `Volume` are treated as continuous numerical (Gaussian, z-scored) or whether `Volume` is treated as discrete numerical (Negative Binomial, min-max);
  * How `Date` is transformed and modeled inside CPAR (raw unix timestamp vs. inter-row delta vs. RDT DatetimeTransformer);
  * How `Sector`, `Industry`, `MarketCap` are typed and encoded inside the Gaussian Copula context model;
  * Whether any entity/row filtering, rare-category grouping, outlier trimming, or post-generation clamping (e.g., `Volume >= 0`, `Open/Close > 0`) is applied.

#### Split Topology & Authors' Exact Motivation
* **Split Topology Classification:** **`NO_HOLDOUT_POPULATION`**
* **Exact Split Structure:** No train/validation/test split exists anywhere in `2207.14406v1`. Both `CPAR` and `CTGAN` are fit on the entire 103-sequence (`25,784`-row) NASDAQ dataset, synthesize one synthetic table (`103` sequences for CPAR; `25,784` rows for CTGAN), and are evaluated directly against the same full real NASDAQ table via MSAS.
* **Authors' Exact Motivation:**
  * The paper never discusses or justifies omitting a holdout split. Its explicit experimental objective (§4, p. 11; §4.3, p. 13) is to establish whether a 3D sequential generator (`CPAR`, which models rows $\times$ columns $\times$ sequences) matches the synthetic data similarity of a 2D non-sequential tabular baseline (`CTGAN`, which models rows $\times$ columns) on the real multi-sequence population, demonstrating *"no trade-offs in synthetic data quality"* while unlocking three qualitative capabilities unavailable to 2D models (§4.3.1–§4.3.3): (1) anonymizing real sequence identities via fully synthetic entities/contexts, (2) augmenting data with $>n$ unique sequences, and (3) extrapolating sequences beyond the observed time span.

#### Evaluation Protocol (§4.2)
* **Metric — Multi-Sequence Aggregate Similarity (`MSAS`, Algorithm 2, p. 12):**
  * Range: $[0, 1]$, direction **$\uparrow$** (`1` = identical empirical distributions between real and synthetic sequences).
  * Formula: For each evaluated column $c$ and summary statistic function $f$, compute $X = \{f(S^{(i)}, c)\}_i$ across all real sequences and $X' = \{f(S'^{(j)}, c)\}_j$ across all synthetic sequences; compute 2-sample Kolmogorov–Smirnov statistic $\text{KS}(X, X')$ (citing Massey 1951, Ref. `[3]`); score column $c$ as $1 - \text{KS}(X, X')$; average across columns: $\text{MSAS} = \text{avg}_c(1 - \text{KS}(X, X'))$.
* **Evaluated Statistics (`f`):**
  1. `Sequence Length` (single table-level scalar per sequence; not averaged across columns): CPAR `0.486` vs. CTGAN `0.311`
  2. `Column Mean` (mean over `Open`, `Close`, `Volume`): CPAR `0.667` vs. CTGAN `0.644`
  3. `Column Median` (mean over `Open`, `Close`, `Volume`): CPAR `0.654` vs. CTGAN `0.835`
  4. `Column Standard Deviation` (mean over `Open`, `Close`, `Volume`): CPAR `0.282` vs. CTGAN `0.162`
  5. `Inter-Row Difference (rows n, n+1)` (lag $x=1$): CPAR `0.684` vs. CTGAN `0.673`
  6. `Inter-Row Difference (rows n, n+5)` (lag $x=5$): CPAR `0.712` vs. CTGAN `0.707`
  7. `Inter-Row Difference (average)` (mean over lags $x = 1, \dots, 25$ and 3 columns): CPAR `0.729` vs. CTGAN `0.725`
* **Columns Actually Evaluated:** **Only the 3 numerical time-varying columns** (`Open`, `Close`, `Volume`) plus sequence length. Neither `Date` nor the 3 context columns (`Sector`, `Industry`, `MarketCap`) are evaluated.
* **Missing Standard Metrics (Explicitly Absent from Paper):** **No** DTW, **no** KL/JS divergence, **no** Wasserstein/MMD, **no** TSTR / downstream ML utility / predictive-discriminative GRU scores, **no** context-sequence conditional fidelity check, **no** privacy / DCR / anonymization metric.
* **Seeds, Replicates & Uncertainty:** **Not reported.** Single training run and single synthetic draw per model; zero `± SD` error bars.

#### Paper-Internal Anomalies & Forensic Findings (Paper-Only Verification)

1. **Exact Arithmetic Verification Across Tables 2, 3 & 4 (PASS):**
   * Independently verified with Python: every aggregate score in Table 2 equals the exact arithmetic mean (rounded to 3 decimals) of the corresponding components in Appendix Tables 3 and 4:
     * `Column Mean`: CPAR `(0.641+0.631+0.728)/3 = 0.6667 -> 0.667`; CTGAN `(0.641+0.631+0.661)/3 = 0.6443 -> 0.644`.
     * `Column Median`: CPAR `(0.631+0.621+0.709)/3 = 0.6537 -> 0.654`; CTGAN `(0.835+0.854+0.816)/3 = 0.8350 -> 0.835`.
     * `Column Standard Deviation`: CPAR `(0.155+0.214+0.476)/3 = 0.2817 -> 0.282`; CTGAN `(0.049+0.058+0.379)/3 = 0.1620 -> 0.162`.
     * `Inter-Row Difference (n, n+1)`: CPAR `(0.604+0.641+0.806)/3 = 0.6837 -> 0.684`; CTGAN `(0.592+0.585+0.842)/3 = 0.6730 -> 0.673`.
     * `Inter-Row Difference (n, n+5)`: CPAR `(0.645+0.668+0.824)/3 = 0.7123 -> 0.712`; CTGAN `(0.628+0.629+0.863)/3 = 0.7067 -> 0.707`.
     * `Inter-Row Difference (average)`: mean across all $25 \times 3 = 75$ cells of Table 4 gives CPAR `0.7291 -> 0.729` and CTGAN `0.7252 -> 0.725`.
2. **Anomaly A — Softplus Activation on Gaussian Mean $\mu$ Contradicts Z-Score Normalization (§2.2.1 vs. §3.1.2):**
   * §2.2.1 applies $Z(x) = (x - \mu)/\sigma$ to continuous numerical columns (producing negative and positive values centered at `0`), yet §3.1.2 claims *"parameters $\mu$ and $\sigma$ use Softplus"*, which strictly constrains $\mu > 0$ and cannot represent negative z-scores. *(Likely a paper-writing typo for linear/identity $\mu$ and Softplus $\sigma$; must check DeepEcho code in Stage 2.)*
3. **Anomaly B — Min-Max Normalization on Discrete Counts Contradicts Negative Binomial Likelihood (§2.2.1 vs. §3.1.1):**
   * §2.2.1 scales discrete numerical data to $[0, 1]$ via $N(x) = (x - \min)/(\max - \min)$, whereas §3.1.1 models discrete *"whole number counts"* using a Negative Binomial distribution $f_{r,\rho}(x)$ (whose support is non-negative integers $\{0, 1, 2, \dots\}$, and which §3.1.1 mislabels a *"probability density function"*).
4. **Anomaly C — Unfinished `[[ TODO ]]` Hiding Termination Activation in LaTeX (`main-seq-sdv.tex` L361):**
   * The source file contains `% \item For the termination of the sequence, parameter $\tau$ uses [[ TODO ]] ?`, leaving the activation function for $\tau$ completely omitted from §3.1.2 in the compiled PDF.
5. **Anomaly D — Deterministic Termination ($\tau > 0.5$) vs. Probabilistic Interpretation (§3.1 vs. §3.2.2):**
   * Although $\tau$ is trained via BCE as a termination probability (Eq. 5; note superscript typo $\pi^{(0)}_{(t,\tau)}$ instead of $\pi^{(i)}_{(t,\tau)}$ on p. 9), sampling terminates deterministically whenever $\tau > 0.5$ rather than drawing $\text{Bernoulli}(\tau)$.
6. **Anomaly E — Complete Omission of Model Hyperparameters, Architecture Sizes, Optimizer, and Seeds:**
   * No GRU layer count, hidden unit width, dense layer sizes, context concatenation/conditioning method, optimizer, learning rate, batch size, parameter count, runtime, or random seeds are disclosed. Only `128` epochs is stated.
7. **Anomaly F — Unspecified `Datetime` / `Date` & Categorical-Missingness Modeling:**
   * `Datetime` is featured in §2.1.1 and `Date` is the NASDAQ sequence index, yet §2.2.1 and §3 omit any datetime preprocessing/modeling formula. Likewise, categorical columns have no missingness head $m$ in Eq. (4) despite Figure 2 showing `Missing` in categorical `Heart Rate`.
8. **Anomaly G — Algorithm 2 (`MSAS`) & Inter-Row Difference Formula Ambiguities:**
   * Algorithm 2 collects values into sets $X, X'$ using $\cup$ (set union would collapse duplicates; empirical multisets/arrays are clearly intended) and zips real/synthetic loops syntactically (`for Real Sequence S^(i), Synthetic Sequence S'^(j)`).
   * *"The average difference between a value in row $n$ and the row exactly $x$ steps after it"* (§4.2.1, p. 13) does not specify signed ($S_{n+x} - S_n$ vs. $S_n - S_{n+x}$) or absolute ($|S_{n+x} - S_n|$) difference, nor how sequences shorter than $x+1$ are handled.
   * Sampling budget is asymmetric: CPAR generates `103` sequences (variable total rows), whereas CTGAN generates `25,784` rows (variable unique sequences $\le 103$).
   * Empirically, CPAR scores poorly on within-sequence standard deviation (`0.282`; `Open = 0.155`, `Close = 0.214`) and sequence length (`0.486`), loses substantially to CTGAN on `Column Median` (`0.654` vs. `0.835`), and loses to CTGAN on `Volume` inter-row differences at **every** lag $x = 1..25$ (`0.806–0.844` vs. `0.842–0.872`).
9. **Anomaly H — Equation / Notation & Diagram Errors:**
   * Unnumbered BCE formula on p. 9 omits the leading minus sign: $H(p,q) = q\log(p) + (1-q)\log(1-p)$ (Eqs. 2, 3, and 5 include the minus sign correctly).
   * Eq. (1) sums over individual scalar parameter index $j=0,\dots,k-1$, whereas Eqs. (2)–(4) evaluate loss over grouped per-column parameter tuples.
   * Compiled Figure 5 (`sequential-processing.pdf`) corrupts column `C` in `Sequence ID 0` (row 1 becomes `C=1, D=1, E=0` instead of `0, 1, 0`; row 3 becomes `0, 0, 0` instead of `1, 0, 0`), and its unreferenced `.png` draft depicted zero-padded `Equal Length Sequences` instead of Start/Stop tokens.
   * Compiled Figure 6 caption calls context box $C$ *"red"* (matching draft `.png`), whereas compiled `.pdf` colors it pale orange/tan.
   * Compiled Figure 1 caption calls column 1 *"timestamp"*, whereas compiled `.pdf` titles it `Time` (draft `.png` had `Timestamp`).
   * Author order and count mismatch between `arxiv_meta.xml` (Zhang, Patki, Veeramachaneni) and compiled PDF (Zhang, Veeramachaneni, Patki, The Synthetic Data Vault team\*).

---

## Stage 2: Official Repository Forensic Audit

*TBD in Stage 2.*

---

## Stage 3: Paper-vs-Repo Discrepancy Log

*TBD in Stage 3.*

---

## Stage 4: Split Motivation & DISB Adaptation Decision

*TBD in Stage 4.*

---

## Stage 5: Reproducibility Verdict (Per Experiment)

*TBD in Stage 5.*
