# Paper Audit — #16: SDV / CPAR (`16_sdv_par`)

* **Master Roster Entry:** #16 — Category B (Sequential & Multi-Relational Mixed-Type Tabular Generators)
* **Paper ID:** `16_sdv_par`
* **Paper Inspected:** *Sequential Models in the Synthetic Data Vault* (`arXiv:2207.14406v1`, July 2022)
* **Current Status:** **Stages 1–5 Complete** (Stage 1 paper-only extraction sealed verbatim; Stages 2–5 official repository forensic audit, discrepancy log, DISB adaptation decision, and verdicts complete).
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

### 2.1 Repository Provenance, Licensing (BSL 1.1), Versions & Compatibility

Two official DataCebo repositories jointly implement the system described in `arXiv:2207.14406v1`:

| Property | Repo 1 — `SDV` (High-Level Wrapper & Context Copula) | Repo 2 — `DeepEcho` (Core `PARModel` / `PARNet` Engine) |
| :--- | :--- | :--- |
| **Official GitHub URL** | `https://github.com/sdv-dev/SDV` | `https://github.com/sdv-dev/DeepEcho` |
| **Branch** | `main` | `main` |
| **Verified Commit SHA (`git rev-parse HEAD`)** | `917f6fed7850668ba22b50c490cc514a32f6f969` (`2026-12-24`, *"Bump version: 2.2.1 → 2.2.2.dev0"*) | `836f7c48e098c4adc84b2a60b9d6e26f52c0aa5b` (`2026-12-22`, *"Automated Latest Dependency Updates (#214)"*) |
| **Package Version** | `2.2.2.dev0` (`sdv/__init__.py:8`, `pyproject.toml:149`) | `0.9.1.dev0` (`deepecho/__init__.py:5`, `pyproject.toml:127`) |
| **Exact License (`LICENSE` + `pyproject.toml:19`)** | **Business Source License 1.1 (`BUSL-1.1`)** — `LICENSE:1-106` | **Business Source License 1.1 (`BUSL-1.1`)** — `LICENSE:1-107` |
| **Licensor & Open-Source Status** | `DataCebo, Inc.` (`LICENSE:5`). Explicitly **NOT an Open Source license** (`LICENSE:30-32`). | `DataCebo, Inc.` (`LICENSE:5`). Explicitly **NOT an Open Source license** (`LICENSE:31-33`). |
| **Additional Use Grant & Commercial Restriction** | Permits copy, modification, derivatives, redistribution, non-production use, and production use **EXCEPT for a "Synthetic Data Service"** (commercial offering allowing third parties to directly benefit from data specification, transformation, ML, or synthetic data creation; `LICENSE:10-19, 43-46`). | Permits copy, modification, derivatives, redistribution, non-production use, and production use **EXCEPT for a "Synthetic Data Creation Service"** (commercial offering allowing third parties to directly benefit from data processing, ML, or synthetic data creation; `LICENSE:10-19, 44-47`). |
| **Change Date & Change License** | **4 years from release date** (`https://github.com/sdv-dev/SDV/releases`) → **MIT License** (`LICENSE:21-25, 48-52`). | **4 years from release date** (`https://github.com/sdv-dev/DeepEcho/releases`) → **MIT License** (`LICENSE:21-25, 49-53`). |
| **Python Compatibility (`pyproject.toml:21`)** | `requires-python = '>=3.10,<3.15'` (Python 3.9 dropped in v2.1.0, `HISTORY.md:27`) | `requires-python = '>=3.10,<3.15'` (Python 3.9 dropped in v0.9.0, `HISTORY.md:7`) |
| **Key Runtime Dependencies (`pyproject.toml`)** | `deepecho>=0.7.0` (`>=0.8.0` on Py 3.14), `ctgan>=0.11.1` (`>=0.12.0` Py 3.14), `copulas>=0.12.1` (`>=0.14.0` Py 3.14), `rdt>=2.0.0`, `sdmetrics>=0.32.0`, `pandas>=1.4.0,<3`, `numpy>=1.24.0`, `boto3>=1.28,<2.0.0`, `botocore>=1.31,<2.0.0`, `cloudpickle`, `tqdm`, `graphviz`, `pyyaml` (`pyproject.toml:23-49`) | `torch>=1.13.0` (`Py<3.11`), `>=2.0.0` (`3.11`), `>=2.2.0` (`3.12`), `>=2.6.0` (`3.13`), `>=2.9.0` (`3.14`); `numpy>=1.23.3`–`2.3.2`; `pandas>=1.4.0`–`2.3.3`; `tqdm>=4.29` (`pyproject.toml:23-39`) |
| **Build / Compilation Risk** | Pure Python + standard wheels; **zero custom C++/CUDA extensions**. | Pure PyTorch/Python; **zero custom C++/CUDA extensions**. Note `deepecho/__init__.py:9` eagerly imports `torch` via `BasicGANModel`. |
| **API Naming History** | SDV v1.0.0 (`2023-03-28`, `HISTORY.md:1207-1235`) renamed `sdv.timeseries.PAR` → `sdv.sequential.PARSynthesizer`, `CTGAN` → `CTGANSynthesizer`, `GaussianCopula` → `GaussianCopulaSynthesizer`. | `deepecho.models.par.PARModel` + `PARNet`. *(Note stale metadata in `pyproject.toml:3,6`: `description = 'Create sequential synthetic data of mixed types using a GAN.'`, `Development Status :: 2 - Pre-Alpha`.)* |

* **BSL 1.1 Benchmark Compliance Note:** Non-commercial academic research and head-to-head benchmarking in Paper 4 are explicitly permitted under BSL 1.1's non-production grant and Additional Use Grant, provided any redistributed copies/derivatives conspicuously display the BSL 1.1 `LICENSE` (`LICENSE:64`) and the code is never exposed as a commercial third-party Synthetic Data [Creation] Service.

---

### 2.2 Resolution of Stage 1 Math Anomalies & Core Architecture Audit (`deepecho/models/par.py` & `sdv/sequential/par.py`)

#### 1. Resolution of Anomaly A — Softplus on Gaussian $\mu$ vs. $\sigma$
* **Verdict: Paper §3.1.2 is WRONG — `PARModel` applies `F.softplus` ONLY to $\sigma$, NEVER to $\mu$.**
* **Exact Code (`deepecho/models/par.py`):**
  * **Loss (`lines 394-398`):**
    * `mu = Y_padded[:, :, mu_idx]` (**identity / linear**, completely unconstrained in $\mathbb{R}$, matching z-score standardization `(x - mu) / std` at `line 216`).
    * `sigma = torch.nn.functional.softplus(Y_padded[:, :, sigma_idx])` (**Softplus applied exclusively to $\sigma$**).
    * `missing = torch.nn.LogSigmoid()(Y_padded[:, :, missing_idx])` (Sigmoid probability for missingness head $m$).
  * **Sampling (`lines 495-507`):**
    * `mu = x[0, 0, mu_idx]` (`line 497`, identity), `sigma = torch.nn.functional.softplus(x[0, 0, sigma_idx])` (`line 498`), `Normal(mu, sigma).sample()` (`lines 499-500`), followed by `Bernoulli(torch.sigmoid(x[0, 0, missing_idx])).sample()` (`lines 504-505`) which zeros `mu` if sampled missing (`line 506`).

#### 2. Resolution of Anomaly B — Negative Binomial (`count`) vs. Continuous/Categorical Treatment
* **Verdict: Implemented inside standalone `DeepEcho.PARModel`, but COMPLETELY UNREACHABLE from `SDV.PARSynthesizer` (and never auto-detected by `DeepEcho.fit`).**
* **Inside `DeepEcho.PARModel` (`deepecho/models/par.py`):**
  * `PARModel` **does** implement a `'count'` distribution head (`lines 139-147, 221-229, 411-430, 467-473, 509-522`) using `torch.distributions.negative_binomial.NegativeBinomial(r, p, validate_args=False)` (`lines 419-423`).
  * **How code reconciles min-max $[0, 1]$ scaling with integer NB support:** `_data_to_tensor` scales inputs via `(data[key][i] - props['min']) / props['range']` (`line 226`), and `_compute_loss` **multiplies both `r` and `x` back by `props['range']`** (`r = F.softplus(Y) * props['range']`, `p = sigmoid(Y)`, `x = X * props['range']`, `lines 413-415`) so targets are shifted back to non-negative integers $x_{\text{orig}} - \min \in \{0, \dots, \text{range}\}$ (bypassing strict validation via `validate_args=False` at `line 422`). During sampling (`lines 511-517`), `NegativeBinomial(r, p).sample()` is divided by `props['range']` (`line 517`) and inverted in `_tensor_to_data` via `int(sample * props['range'] + props['min'])` (`lines 472-473`).
* **Inside `SDV.PARSynthesizer` (`sdv/sequential/par.py:508-542`) & `DeepEcho._get_data_types` (`deepecho/models/base.py:97-117`):**
  * `PARSynthesizer._generate_context_and_data_types()` (`sdv/sequential/par.py:512-542`) inspects `processed_table_data[field].dtype.kind`:
    * `kind in ('i', 'f')` → **`'continuous'`** (`lines 515-516`), unless metadata overrides to `categorical`/`ordinal` without a float transformer (`lines 523-527`).
    * `kind in ('O', 'b')` → **`'categorical'`** (`lines 529-530`).
    * **`'count'` is NEVER emitted anywhere in `SDV`.**
  * Likewise, `DeepEcho._get_data_types()` (`deepecho/models/base.py:107-112`) maps all integer/float dtypes (`kind in 'fiud'`) to `'continuous'`, only using `'count'` if manually supplied in `data_types` dict. *(And `DeepEcho.fit()` contains a shadowing bug at `base.py:184-185`: `data_types = self._get_data_types(data, data_types, self._data_columns)` overwrites the input `data_types` dict with a list before resolving `context_types`, silently dropping user-specified context types.)*
  * **Consequence:** Every integer/count column passed through `PARSynthesizer` (including NASDAQ `Volume`, Rossmann `Customers`, Berka counts) is modeled with a **Gaussian (`'continuous'`) head**, then post-rounded/clipped to integers by `NumericalFormatter` (`sdv/data_processing/numerical_formatter.py:71-85`).

#### 3. Resolution of Anomalies C & D — Sequence Length & Termination $\tau$ (`[[ TODO ]]` in Paper L361)
* **Verdict: Neither binary `Start`/`Stop` columns nor a scalar BCE termination parameter $\tau$ (nor deterministic $\tau > 0.5$ thresholding) exist in code.**
* **Exact Code (`deepecho/models/par.py:181-195, 201-247, 431-439, 524-530, 537-555, 574-578`):**
  * **3-Class Categorical `<TOKEN>` Pseudo-Column (`lines 187-195`):** `_build()` appends a 3-class categorical column `'<TOKEN>'` with classes `{'<START>': d, '<END>': d+1, '<BODY>': d+2}` (`self._data_dims += 3`). `_data_to_tensor()` prepends a `<START>` row (`lines 201-203`, all data dims `0.0`), tags every data step `<BODY>` (`line 209`), and appends an `<END>` row (`lines 245-247`, all data dims `0.0`).
  * **Loss (`lines 431-439`):** Trained identically to any categorical column via **3-class `log_softmax` + NLL cross-entropy** (not scalar BCE).
  * **Stochastic Sampling (`lines 524-530`):** `_sample_state()` samples `'<TOKEN>'` stochastically via **`torch.multinomial(F.softmax(logits, dim=0), 1)`** (not deterministic $\tau > 0.5$).
  * **Hard Clamping to `[min_length, max_length]` (`lines 181-183, 544-555, 574-578`):** When `sequence_length=None` (default), `sample_sequence()` clamps lengths to `[self._min_length, self._max_length]` observed in training (`lines 577-578`). Premature `<END>` tokens at `step + 1 < min_length` are overwritten to `<BODY>` (`lines 552-553`), and rollout hard-stops at `max_length` (`line 544`). Consequently, **default autonomous sampling cannot extrapolate beyond training `max_length`**; extrapolation requires manually passing `sequence_length > max_length`.
  * **Off-by-One `<END>`-Row Inclusion Bug (`lines 546-555`):** `_sample_sequence()` concatenates `next_x` onto `x` (`line 546`) **before** checking `if next_x[..., '<END>'] > 0.0: break` (`lines 548-550`), then returns `x[1:, :, :]` (`line 555`). Thus whenever early termination triggers, **the `<END>` row itself is returned as the final synthesized data row**, even though `<END>` rows had all-zero data features during training (`lines 245-247`).

#### 4. Exact GRU Architecture, Optimization, Context Copula & Preprocessing Mechanics
* **`PARNet` Backbone (`deepecho/models/par.py:15-59`):**
  * **Exact layers:** `Linear(data_size + context_size, hidden_size=32)` (`line 21`) → **1-layer unidirectional `nn.GRU(32, 32)`** (`line 22`) → `Linear(32, data_size)` (`line 23`).
  * **Zero Swish (`SiLU`) activations anywhere** (directly refuting Paper §3.1.2's *"two sets of dense layers using Swish activations"*).
  * **`hidden_size=32` is hardcoded (`lines 18, 334`):** `fit_sequences()` instantiates `PARNet(self._data_dims, self._ctx_dims)` without exposing `hidden_size` in either `PARModel.__init__` or `PARSynthesizer.__init__`.
  * **Context Conditioning (`lines 29-36, 46-53`):** Static context tensor `c` is broadcast across every timestep (`c.unsqueeze(0).expand(T, B, C)`) and concatenated onto `x` along `dim=2` prior to `self.down`; it does not initialize GRU hidden state $h_0$.
  * **Exact Parameter Count:** `down` $(D_{\text{data}} + D_{\text{ctx}}) \cdot 32 + 32$ + `GRU(32,32)` $6{,}336$ + `up` $32 \cdot D_{\text{data}} + D_{\text{data}} = \mathbf{65\,D_{\text{data}} + 32\,D_{\text{ctx}} + 6{,}368}$ (only ~9.6k parameters on NASDAQ!).
  * **Categorical Encoding Quirks (`lines 149-158`):** `idx += 1` at `line 151` allocates **1 permanently unused dead index** per categorical/ordinal column; categorical `NaN`s are mapped to an explicit category `None` inside softmax (resolving Stage 1 Anomaly F for categorical missingness); category indices are assigned by iterating `set(x[i])` (`line 152`), making column-dimension ordering dependent on Python `PYTHONHASHSEED`.
* **Optimization, Batching, Sampling & Seeding (`deepecho/models/par.py:101, 330-370, 544-594`):**
  * Defaults: `epochs=128` (`par.py:101`, `sdv/sequential/par.py:156`), `sample_size=1` (`par.py:101`, `sdv/sequential/par.py:157` — runs `sample_size` independent rollouts and returns the highest log-likelihood draw, `lines 585-592`), `cuda=True`, `verbose=False` in `PARSynthesizer` (`True` in `PARModel`).
  * Optimizer: Hardcoded **`torch.optim.Adam(lr=1e-3)`** (`line 335`, not configurable).
  * **No Minibatching (`line 330`):** `pack_sequence(X, enforce_sorted=False)` packs **all sequences into a single full batch**, performing **1 Adam update per epoch** (`128` total updates by default).
  * **Sampling Complexity (`lines 492, 544-546`, `sdv/sequential/par.py:607`):** Samples **1 sequence at a time** (`assert batch_size == 1`) in a Python loop and recomputes `self._model(x, context)[-1:, :, :]` over the entire prefix `0..step` at every step (no hidden-state caching → **$O(L^2)$** per sequence).
  * **No RNG Seed API:** Neither `PARModel` nor `PARSynthesizer` accepts a `seed`/`random_state`. `PARSynthesizer` inherits `BaseSynthesizer` (`sdv/sequential/par.py:49`), not `BaseSingleTableSynthesizer` (`sdv/single_table/base.py:811`), so it also lacks `_set_random_state()`/`reset_sampling()`.
* **Context Model, Preprocessing, `enforce_min_max_values` & Sequence-Index/Datetime Handling (`sdv/sequential/par.py`):**
  * **Context Model (`lines 195-200, 461-483`):** Fits `GaussianCopulaSynthesizer` (`copulas.multivariate.GaussianMultivariate`, default univariate distribution `'beta'`, `sdv/single_table/copulas.py:116, 156`) on one row per `sequence_key` (`context.groupby(self._sequence_key).first().reset_index()`, `line 481`). If neither `context_columns` nor `sequence_index` exist, injects a constant dummy column `0` (`lines 471-474`).
  * **RDT Transformer Bypass + Post-Hoc `NumericalFormatter` (`sdv/sequential/par.py:90-95`, `sdv/single_table/base.py:107-110, 199`, `sdv/data_processing/data_processor.py:783-801, 1032-1035`, `sdv/data_processing/numerical_formatter.py:70-85`):**
    * `_model_sdtype_transformers` sets RDT `HyperTransformer` transformers for `categorical`, `ordinal`, `numerical`, and `boolean` to `None` (raw pass-through to `PARModel`), keeping RDT `UnixTimestampEncoder` for `datetime` and `RegexGenerator`/`AnonymizedFaker` for `id`/PII (`sequence_key` and non-modelable `id` context columns are bypassed to `_context_synthesizer` at `par.py:413-422`).
    * Despite `numerical: None` in `HyperTransformer`, `DataProcessor._fit_formatters()` (`data_processor.py:788-795`) still fits `NumericalFormatter` per numerical column, so **`enforce_min_max_values=True` and `enforce_rounding=True` (defaults at `par.py:151-152`) actively clip every synthesized numerical column to `[train_min, train_max]` and round to learned precision** during `reverse_transform()` (`data_processor.py:1032-1035`, `numerical_formatter.py:71-85`).
  * **Sequence-Index & Datetime Handling (`sdv/sequential/par.py:321-369, 610-620`):**
    * `_disable_sequence_index_min_max()` (`lines 361-368`, invoked at `386, 420`) disables `enforce_min_max_values` on the `sequence_index`'s RDT `UnixTimestampEncoder` so forced-length extrapolation is not clipped to training max date.
    * `_transform_sequence_index()` (`lines 321-359`) extracts each sequence's first timestamp as `f'{sequence_index}.context'` (modeled inside `GaussianCopulaSynthesizer`), casts datetimes to `int64`, replaces `table_data[sequence_index]` with inter-row diffs $\Delta t = \text{series.diff().bfill()}$ (`lines 44-46, 333-348`), and fits `FloatFormatter(enforce_min_max_values=True)` (`lines 353-356`) on $\Delta t$.
    * On sampling (`lines 610-620`), sampled diffs are clipped to `[min_train_diff, max_train_diff]` via `FloatFormatter.reverse_transform` and cumulatively summed via `np.cumsum(diffs) - diffs[0] + start` (`line 619`), guaranteeing monotonic timestamps whenever `min_train_diff > 0`.

#### 5. Critical Silent Upstream Bugs Uncovered in Forensic Code Audit
1. **Continuous Target Negative-Slice Bug on Variable-Length Sequences (`deepecho/models/par.py:404`):** `_compute_loss` computes `dist.log_prob(X_padded[-seq_len[i] :, i, mu_idx])` — slicing from the **trailing zero-padded tail** (`-seq_len[i]:`) instead of the leading valid steps (`:seq_len[i]`), contradicting `mu[:seq_len[i], i]`, `sigma[:seq_len[i], i]`, `p_true` (`line 406`), `count` (`line 424`), and `categorical` (`line 436`). On **every variable-length dataset** (NASDAQ, Airbnb, Berka, CMAPSS, Citi Bike), continuous Gaussian targets for every non-longest sequence are misaligned into trailing zero padding!
2. **Sequence-Index $\Delta t$-Sorting Chronological Destruction Bug (`sdv/sequential/par.py:348, 486-493` + `deepecho/sequences.py:92-93`):** `_transform_sequence_index()` overwrites `processed_table_data[sequence_index]` with inter-row diffs $\Delta t$ (`par.py:348`, without sorting raw input first). `_generate_sequences()` then passes `self._sequence_index` to `assemble_sequences(..., sequence_index=self._sequence_index, drop_sequence_index=False)` (`par.py:491`), which executes **`sequence = sequence.sort_values(sequence_index)` (`deepecho/sequences.py:93`)** — sorting every entity's sequence by **$\Delta t$ instead of chronological time**! Empirically verified in read-only Python directly on `deepecho/sequences.py`: timestamps `[10, 12, 13, 16]` with values `[100, 200, 300, 400]` (diffs `[2, 2, 1, 3]`) are silently scrambled to `[300, 100, 200, 400]` before GRU training. Unit test `tests/unit/sequential/test_par.py:678` mocked `assemble_sequences`, masking this bug from CI.
3. **Off-by-One `seq_len` Past `<END>` (`deepecho/models/par.py:345, 351, 400-440`):** `seq_len` (`L_i + 2`) is computed on `X`, then passed un-decremented alongside `X_padded[1:]`/`Y_padded[:-1]` (length `max_L + 1`). For every sequence shorter than `max_L`, `[:seq_len[i]]` includes 1 post-`<END>` all-zero padding step (causing `torch.argmax` at `line 438` to score the padding step as class `0 = <START>`).
4. **Unmasked Log-Likelihood on Missing & `<END>` Steps (`deepecho/models/par.py:404, 424`):** Contradicting Paper Eqs. (2)–(3), `dist.log_prob` is added unconditionally even when `p_true == 1` (zero-imputed missing entries) and on `<END>` rows (`0.0`).
5. **Squared `batch_size` Loss Denominator (`deepecho/models/par.py:444`):** Returns `-log_likelihood / (batch_size * len(self._data_map) * batch_size)` ($1/N_{\text{seq}}^2$ scaling instead of $1/(N_{\text{seq}}\bar{L})$).
6. **Standalone `DeepEcho` `'datetime'` vs `'timestamp'` Crash (`deepecho/models/par.py:129, 211, 257, 394, 460, 495`):** `_idx_map`/`_context_to_tensor`/`_tensor_to_data` accept `'datetime'`, whereas `_data_to_tensor`/`_compute_loss`/`_sample_state` check `'timestamp'` and raise `ValueError()` on `'datetime'` data columns. (`SDV` avoids this only because `UnixTimestampEncoder` turns datetimes into `'continuous'` floats.)

---

### 2.3 NASDAQ100 Demo Data, `MSAS` Evaluator, Paper Scripts & Read-Only Checks

* **NASDAQ100 Demo Data (`sdv/datasets/demo.py:26, 346-359, 474-522`; `tests/integration/sequential/test_par.py:155-159, 227-233, 313, 342, 503`):**
  * **Not bundled locally** in either repository. (`DeepEcho` only bundles `deepecho/data/demo.csv`: 700 rows, 100 synthetic stores × 7 days `2020-06-01..2020-06-07`, columns `date, store_id, region, day_of_week, total_sales, nb_customers`.)
  * `SDV` fetches `'nasdaq100_2019'` dynamically at runtime via unsigned AWS S3 (`PUBLIC_BUCKET = 'sdv-datasets-public'`, `https://sdv-datasets-public.s3.amazonaws.com/sequential/nasdaq100_2019/`) using `download_demo(modality='sequential', dataset_name='nasdaq100_2019')`. Integration tests (`test_par.py:155-159, 233`) confirm sequence key `'Symbol'`, sequence index `'Date'`, and context columns `'Sector', 'Industry'` (Paper Table 1 also lists `'MarketCap'`). No local SHA-256 checksum pins the S3 object to the July 2022 `103`-sequence / `25,784`-row snapshot.
* **`MSAS` Evaluator & Paper Tables 2–4 Scripts:**
  * **Completely absent (`0` lines)** across both `SDV` (`917f6fed`) and `DeepEcho` (`836f7c48`).
  * `sdv/metrics/timeseries.py:1-6` is solely a re-export shim (`from sdmetrics.timeseries import *`); `sdv/evaluation/evaluation.py:47-116` wraps `sdmetrics.reports.{QualityReport, DiagnosticReport}` (static table quality reports, not MSAS). `EVALUATION.md` in `SDV` is stale pre-v1.0 documentation referencing deleted modules (`sdv.benchmark.run_benchmark`, `sdv.demo.load_demo`).
  * Note also `CTGANSynthesizer` (`sdv/single_table/ctgan.py:180`) defaults to `epochs=300` (paper used `128`).
* **Read-Only Static Verification (`ast.parse` & Environment Audit):**
  * Executed `ast.parse` on all 13 `.py` files across `deepecho/`, `sdv/sequential/`, and `sdv/datasets/` plus `sdv/single_table/{base,copulas}.py` and `sdv/data_processing/data_processor.py`: **100% parsed cleanly** with zero syntax errors.
  * Direct Python check confirmed `deepecho/sequences.py:92-93` scrambles chronological order when fed `_diff_and_bfill` values.
  * Host Python check confirmed `torch`, `sdv`, `deepecho`, `rdt`, `copulas`, `ctgan`, `sdmetrics`, `boto3` are not installed globally (clean isolated `venv` install required on Python `3.10–3.14`; no native compilation blockers).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Category | Stage 1 (Paper Claim — `arXiv:2207.14406v1`) | Stage 2 (Repo Reality — Exact `file:line`) | Impact / Root Cause |
| :--- | :--- | :--- | :--- |
| **License & Open-Source Status** | Abstract Footnotes 1–2 & author footnote describe SDV as *"the open source SDV project"*. | Both `SDV` (`LICENSE:1-106`, `pyproject.toml:19`) and `DeepEcho` (`LICENSE:1-107`, `pyproject.toml:19`) are licensed under **BSL 1.1 (`BUSL-1.1`)**, explicitly *"not an Open Source license"* (4-year Change Date → MIT; commercial Synthetic Data [Creation] Service banned). | Must retain BSL 1.1 notices and restrict usage to permitted non-service/academic benchmarking. |
| **API & Class Naming** | Calls end-to-end system **Sequential SDV** and neural model **CPAR** / **Conditional PARModel** (never mentions `PARSynthesizer`). | `SDV` v1.0+ (`HISTORY.md:1221-1234`) exposes `sdv.sequential.PARSynthesizer` (`sdv/sequential/par.py:49`) wrapping `deepecho.models.par.PARModel` (`deepecho/models/par.py:62`). | Wrapper/API name change between pre-1.0 paper and modern SDV v2.x. |
| **Neural Architecture & Swish Activations** | §3.1.2: GRU placed between *"two sets of dense layers, using Swish activations in both sets of dense layers"*; widths/depths omitted. | `deepecho/models/par.py:15-59`: single `Linear(D+C, 32)` → **1-layer unidirectional `GRU(32, 32)`** → single `Linear(32, D)`. **Zero Swish (`SiLU`) activations anywhere**; `hidden_size=32` hardcoded (`lines 18, 334`); context concatenated at every timestep before `self.down` (`lines 29-36`). | Paper describes a different, deeper non-linear architecture than the tiny ~10k-param linear-GRU-linear network actually shipped. |
| **Gaussian Mean $\mu$ Activation (Anomaly A)** | §3.1.2: *"parameters $\mu$ and $\sigma$ use Softplus"* (contradicting z-scored inputs). | `deepecho/models/par.py:396-397, 497-498`: **`mu` is linear/identity** (no Softplus); `F.softplus` is applied **only** to `sigma`. | Confirms Stage 1 Anomaly A as a paper-writing typo. |
| **Negative Binomial / Discrete Counts (Anomaly B)** | §2.2.1 & §3.1.1: Discrete numerical counts min-max scaled and modeled via Negative Binomial $\text{NB}(r, \rho)$. | `deepecho/models/par.py:139-147, 411-430, 509-522` implements `'count'` NB (multiplying `r` and `x` back by `props['range']`), **but `sdv/sequential/par.py:515-533` and `deepecho/models/base.py:107-112` NEVER emit `'count'`!** All integer columns (`Volume`, `Customers`, etc.) are routed to `'continuous'` Gaussian + post-hoc `NumericalFormatter` rounding (`numerical_formatter.py:74-85`). | Negative Binomial head is dead/unreachable in `PARSynthesizer`. |
| **Sequence Termination $\tau$ & Extrapolation (Anomalies C & D)** | §2.2.1, §3.1, §3.2.2, §4.3.3: Binary `Start`/`Stop` columns; scalar BCE parameter $\tau$ (missing activation `[[ TODO ]]` L361); deterministic stop $\tau > 0.5$; claims autonomous arbitrary-length extrapolation. | `deepecho/models/par.py:187-195, 431-439, 524-530, 544-555, 574-578`: **3-class categorical `'<TOKEN>'`** (`<START>/<END>/<BODY>`) trained via 3-way `log_softmax` NLL; **stochastic `torch.multinomial` sampling**; **clamped to `[min_length, max_length]`** unless `sequence_length` is forced; **returns `<END>` row** as final step (`lines 546-555`). | Contradicts paper on representation, loss, stochasticity, length bounds, and autonomous extrapolation; contaminates final row on early stop. |
| **Loss Masking, Indexing & Normalization** | §3.1 Eqs. (1)–(5): Observed-only Gaussian/NB likelihood; exact valid-timestep sum. | `deepecho/models/par.py:351, 404, 424, 438, 444`: (1) **Negative slice `X_padded[-seq_len[i]:, i, mu_idx]` (`line 404`)** aligns continuous targets to trailing zero padding for non-longest sequences; (2) un-decremented `seq_len` adds 1 post-`<END>` zero row (`argmax -> <START>`); (3) `dist.log_prob` is unmasked on missing & `<END>` steps; (4) divides loss by `batch_size**2` (`line 444`). | Four silent training-objective bugs in upstream `DeepEcho` affecting every variable-length dataset. |
| **Sequence-Index & Datetime Handling (Anomaly F)** | §2.1.1 lists `Datetime` & `Date` sequence index; §2.2.1/§3 omit any datetime formula. | `sdv/sequential/par.py:321-368, 486-493, 610-620`: RDT `UnixTimestampEncoder` (with `enforce_min_max_values=False`) → first timestamp extracted as `Date.context` (Gaussian Copula) + inter-row diffs $\Delta t = \text{diff().bfill()}$ clamped by `FloatFormatter`, reconstructed via `cumsum`. **CRITICAL BUG:** `_generate_sequences()` (`par.py:491`) passes the overwritten $\Delta t$ column as `sequence_index` to `assemble_sequences`, which runs `sequence.sort_values(sequence_index)` (`deepecho/sequences.py:92-93`) and **scrambles irregular sequences by $\Delta t$!** Standalone `PARModel` also crashes on `'datetime'` (`deepecho/models/par.py:211, 394, 495` check `'timestamp'`). | Silently destroys chronological ordering on irregular series (including NASDAQ weekend/holiday gaps, Berka, Citi Bike). |
| **Optimizer, Batching, Seeding & Clamping** | §4.1.1 states only `128` epochs; omits optimizer, LR, batch size, seeds, and post-clamping. | Hardcoded full-batch **1 step/epoch** (`pack_sequence` at `deepecho/models/par.py:330`) with `Adam(lr=1e-3)` (`line 335`); zero RNG seed API (`set(x[i])` hash-order at `line 152`); $O(L^2)$ uncached `batch_size=1` sampling (`lines 492, 544-546`); post-sampling `NumericalFormatter` clips all numericals to `[train_min, train_max]` by default (`sdv/sequential/par.py:151`, `numerical_formatter.py:71-72`). | Full-batch memory bottleneck + 128-step budget + slow $O(L^2)$ sampling + undocumented post-clamping. |
| **NASDAQ Dataset, `MSAS` & Tables 2–4 Scripts** | §4.1–§4.2, Tables 1–4, Algorithm 2: NASDAQ (`103` seqs, `25,784` rows) via `SDV`, `CPAR` vs `CTGAN` (`128` epochs), evaluated with `MSAS` (lags `1..25`). | `nasdaq100_2019` is fetched dynamically from unversioned S3 (`sdv/datasets/demo.py:26, 474-522`; no local file or checksum). **0 lines of `MSAS` code and 0 paper benchmark scripts** exist in `SDV` or `DeepEcho` (`sdv/metrics/timeseries.py:6` only re-exports `sdmetrics.timeseries.*`; `CTGANSynthesizer` defaults to `epochs=300` at `ctgan.py:180`). | Paper Tables 2–4 cannot be reproduced from either official repository. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Paper `2207.14406v1` Original Benchmark (`NASDAQ` / `nasdaq100_2019` + `MSAS`)
1. **Does DISB need Paper `2207.14406v1`'s exact `NO_HOLDOUT_POPULATION` NASDAQ split for a fair head-to-head comparison?**
   * **No.** Paper `2207.14406v1` evaluates only 103 companies with zero holdout split, zero non-CTGAN sequential baselines, an unreleased ambiguous `MSAS` evaluator (scoring only `Open, Close, Volume` + length while ignoring `Date` and all 3 context columns), and an unversioned S3 dataset without reproduction scripts. Rather than reproducing an unanchored NASDAQ+MSAS table, Paper 4 positions `SDV-PAR` (`PARSynthesizer`) as a standard Category B sequential tabular baseline directly inside Paper 4's canonical shared pipelines **`P02`** and **`P03`**.
2. **Methodological flaws in original split, preprocessing, and upstream code:**
   * *Experimental flaws:* `NO_HOLDOUT_POPULATION` (cannot test entity generalization/memorization), asymmetric sampling budgets (`103` sequences for CPAR vs. `25,784` rows for CTGAN), omitted context/datetime evaluation, single unseeded run, no `MSAS` code.
   * *Upstream `SDV-PAR` / `DeepEcho` defects affecting any benchmark:* (a) `deepecho/models/par.py:404` negative-slice target misalignment on variable-length sequences; (b) `sdv/sequential/par.py:348, 491` + `deepecho/sequences.py:92-93` $\Delta t$-sorting bug scrambling irregular sequences; (c) no native RNG seed API (`set(x[i])` hash dependence); (d) full-batch memory pressure (`pack_sequence` over all entities) and $O(L^2)$ uncached sampling. For faithful off-the-shelf baseline representation on `P02`/`P03`, run pinned unmodified `SDV` (`917f6fed`) + `DeepEcho` (`836f7c48`) with external process/RNG seeding (`PYTHONHASHSEED`, `random`, `numpy`, `torch`) and strictly train-only fitting, explicitly documenting the upstream bugs when interpreting `SDV-PAR`'s irregular/variable-length performance.
3. **Exact DISB Packing Contract (Optional Diagnostic Only — Not a Primary Paper 4 Pipeline):** If ever checked on `nasdaq100_2019`, pack `W = 252` (padded trading days), `p = 3` static context (`Sector, Industry, MarketCap`), `q = 3` dynamic (`Open, Close, Volume`) + optional $\Delta t$, binary active mask `m`, supplied design `D = Date`, mixed-type codec, blockwise recoupling `[static company profile | OHLC/Volume dynamics]`, unconditional joint synthesis (no SMC).

---

### 4.2 Positioning `SDV-PAR` (`PARSynthesizer`) on `P02` (`Rossmann`, `Airbnb`, `Berka`)
1. **Does DISB need `P02`'s exact `ENTITY_HOLDOUT` split (`892/223` Rossmann, `8,000/2,000` Airbnb, `3,600/900` Berka) for a fair head-to-head comparison with `SDV-PAR`?**
   * **Yes.** `SDV-PAR` is a member of the `P02` shared pipeline (`TabDiT, TabularARGN, REaLTabFormer, ClavaDDPM, RDBDiff, RelDiff, SDV-PAR`, `AGENT_INSTRUCTIONS.md` §5). Training `PARSynthesizer` strictly on the `protocol/prepare.py` training entities and scoring generated physical banks against the disjoint holdout test entities via canonical `evaluate.py` (`MLD-TS` CatBoost+tsfresh, `LD-SR` RF/LR, dynamic-only `F/T/A/1-D1`, daily `W1`, Sunday persistence, `MLE-TS`) yields a matched, leak-free head-to-head comparison from a single DISB run.
2. **Methodological flaws & harmonization requirements for `SDV-PAR` on `P02`:**
   * **Strict train-only fitting:** Fit `PARSynthesizer` (`DataProcessor`, `NumericalFormatter`, `GaussianCopulaSynthesizer`, `PARModel`) exclusively on training entities — never replicate Paper `2207.14406v1`'s `NO_HOLDOUT_POPULATION` or Seq2Synth's test-split-only evaluation.
   * **Single-table denormalization wrapper:** Because `PARSynthesizer` raises `InvalidMetadataError` on multi-table metadata (`sdv/sequential/par.py:163-164`), left-join parent tables (`store`, `users`, `account`) onto child sequences within the training split, declare parent columns in `context_columns`, and split synthesized output back into parent (`groupby(sequence_key).first()`) + child tables before canonical scoring.
   * **Canonical pre-sorting & external seeding:** Pre-sort training rows by `(sequence_key, sequence_index)` prior to `fit()` (since `_transform_sequence_index()` takes `.diff()` in raw input order at `par.py:336-338`) and set `PYTHONHASHSEED`, `random`, `numpy`, and `torch` seeds externally.
   * **Dataset-specific upstream caveats:** On regular fixed-length **Rossmann** (`W = 61`, constant daily $\Delta t = 1$), `PARSynthesizer` avoids variable-length `par.py:404` misalignment; on irregular variable-length **Airbnb** (`8,000` train users) and **Berka** (`3,600` train accounts), unmodified `PARSynthesizer` is affected by both `par.py:404` and `par.py:348,491`/`sequences.py:92-93`, and full-batch packing (`deepecho/models/par.py:330`) may require CPU fallback or VRAM monitoring on 24 GiB GPUs.
3. **Exact DISB WindowAxial Packing Contract (`P02` — Shared Across All `P02` Baselines):**
   * **Rossmann (`892/223` stores):** `W = 61` daily steps; `p = 9` static `store` attributes + `q = 6` dynamic `historical` channels (`Customers, Sales, Open, Promo, StateHoliday, SchoolHoliday`); active mask $m \in \{1\}^{61}$ (regular calendar); supplied design `D = (Date, DayOfWeek)`; mixed-type DISB codec (quantile/Box-Cox + standard scaling fit strictly on `892` train stores, discrete/simplex categorical channels, `Open=0` zero-clamping post-decode); blockwise recoupling `[Group 1: static store (p) | Group 2: demand/activity (Sales, Customers, Open) | Group 3: Promo, StateHoliday, SchoolHoliday]`; **unconditional** joint synthesis conditioned on deterministic `D` (no frozen-network SMC).
   * **Airbnb (`8,000/2,000` users):** `W = 64` padded steps (mean `19.74`); `p = 15` static `users` attributes + `q = 5` dynamic `sessions` channels (`action, action_type, action_detail, device_type, secs_elapsed`); binary active mask $m \in \{0,1\}^{64}$; supplied design $D = \{0,\dots,63\}$; mixed-type codec (`log1p` + quantile on heavy-tailed `secs_elapsed`, train-only frequency-grouped categorical vocabularies); blockwise recoupling `[Group 1: static user demographics/outcome | Group 2: action hierarchy (action, action_type, action_detail) | Group 3: device_type, secs_elapsed, active_mask]`; **unconditional** joint synthesis (no SMC).
   * **Berka (`3,600/900` accounts):** `W = 128` padded steps (mean `49.74`); `p = 5` static `account`/district attributes + `q = 6` dynamic `trans` channels (`type, operation, amount, balance, k_symbol`, plus monotone $\Delta t$/timestamp encoding); binary active mask $m \in \{0,1\}^{128}$; supplied design `D` = relative transaction index (absolute `Date` reconstructed monotonically via `start_date + cumsum(Δt)` without sorting corruption); mixed-type codec (signed-log/quantile scaling on `amount, balance` fit strictly on `3,600` train accounts, explicit missing token for `k_symbol`); blockwise recoupling `[Group 1: static account | Group 2: timing (start_date, Δt, active_mask) | Group 3: financial flow (type, operation, k_symbol, amount, balance)]`; **unconditional** joint synthesis (no SMC).

---

### 4.3 Positioning `SDV-PAR` (`PARSynthesizer`) on `P03` (`CMAPSS`, `PTB-XL`, `Citi Bike`, `Walmart`)
1. **Does DISB need `P03`'s exact `NO_HOLDOUT_POPULATION` split topology for a fair head-to-head comparison?**
   * **Yes.** `P03` evaluates fixed reference cohorts (`NO_HOLDOUT_POPULATION`, with splits strictly inside post-hoc `MLD-TS`/`LD-SR`/`MLE-TS` evaluators) via canonical `protocol/prepare.py` + `evaluate.py`. `SDV-PAR` can be evaluated cleanly as an additional Category B baseline on single-table (`CMAPSS`, `Citi Bike`) and denormalized two-table (`PTB-XL`) `P03` cohorts alongside `TabularARGN, REaLTabFormer, ClavaDDPM, RDBDiff`, and DISB.
2. **Methodological flaws & harmonization requirements for `SDV-PAR` on `P03`:**
   * **Canonical sorting & cohort hygiene:** Enforce canonical ascending `(entity, time)` sorting on `Citi Bike` (`bikeid, starttime`) and `Walmart` prior to fitting, normalize `'?'` missing strings in `PTB-XL` to `NaN`, and use Paper 4's revised canonical Walmart roster rather than Seq2Synth's 5-week Dec 2011 slice.
   * **Cohort-specific `SDV-PAR` behavior:**
     * **`PTB-XL` (`1,000` ECGs × fixed `100` steps):** Cleanest `P03` target for `PARSynthesizer` — fixed `W = 100` makes it immune to `deepecho/models/par.py:404`'s variable-length negative-slice bug; join `ptbxl_database` + `diagnostic_superclass` as `context_columns` (excluding free-text `report`/`scp_codes`).
     * **`CMAPSS` (`709` engines, variable length up to `362`):** Directly ingestible as single-table (`context_columns=[]`, `sequence_index='time_cycles'`), zero-variance sensors safely zeroed (`deepecho/models/par.py:213`), but subject to `par.py:404` on engines shorter than `362` and slow $O(L^2)$ rollout over `L <= 362`.
     * **`Citi Bike` (`5,793` bikes, irregular variable-length trips):** Directly ingestible as single-table, but heavily impacted by both `par.py:348,491`/`sequences.py:92-93` ($\Delta t$-sorting) and `par.py:404`, plus full-batch memory (`5,793` × `max_L`) and $O(L^2)$ sampling time.
     * **`Walmart` (`stores` → `features` + `depts`):** **Incompatible with native multi-child relational modeling** because `PARSynthesizer` is strictly single-table (`sdv/sequential/par.py:163-164`) and `SDV`'s multi-table `HMASynthesizer` is non-sequential; only a lossy flattened/pivoted store-week table or `stores+features`-only subset can be passed to `PARSynthesizer`.
3. **Exact DISB WindowAxial Packing Contract (`P03` — Shared Across All `P03` Baselines):**
   * **CMAPSS (`709` engines):** `W = 362` (padded max lifetime, mean `226.18`); `p = 1` optional regime/subset indicator (or `p = 0`) + `q = 24` dynamic channels (`3` operational settings + `21` sensors); binary run-to-failure mask $m \in \{0,1\}^{362}$; supplied design $D = \{1,\dots,362\}$ (`time_cycles`); continuous quantile/standard codec (zero-variance sensors deterministic); blockwise recoupling `[Group 1: settings + lifetime mask m | Group 2: correlated degradation sensor clusters]`; **unconditional** (no SMC).
   * **PTB-XL (`1,000` ECGs × `100` steps):** `W = 100` fixed regular steps; `p = 17` static `ptbxl_database` attributes (packing `diagnostic_superclass` in `p` rather than duplicating across `q`) + `q = 12` continuous ECG leads (`lead_0..11`); active mask $m \in \{1\}^{100}$; supplied design $D = \{0,\dots,99\}$; z-score/robust continuous codec on leads + mixed-type tabular codec on metadata with explicit missing token; blockwise recoupling `[Group 1: static patient/diagnostic metadata | Group 2: limb leads 0..5 | Group 3: precordial leads 6..11]`; **unconditional** joint synthesis (optional class-conditional uses direct paired training, no SMC).
   * **Citi Bike (`5,793` bikes):** `W = 192` padded variable-length trips (mean `96.61`); `p = 0` + `q = 13` dynamic trip channels (incl. monotone $\Delta t$/`starttime`); binary active mask $m \in \{0,1\}^{192}$; supplied design `D` = relative trip order `0..191` with canonical ascending `(bikeid, starttime)` enforced; mixed-type codec (`log1p` on `tripduration` & $\Delta t$, frequency-capped station IDs, categorical `usertype/gender`); blockwise recoupling `[Group 1: timing (start_time_0, Δt, tripduration, m) | Group 2: spatial O/D stations & coords | Group 3: rider attributes]`; **unconditional** (no SMC).
   * **Walmart (revised canonical roster, `45` stores × weekly grid `W`):** `W = 52` or `143` canonical weeks; `p = 2` static `stores` (`Type, Size`) + `q = 10` weekly `features` + canonical store-week department roster (`Weekly_Sales` pivoted or two-stage conditional `depts` with explicit `(Store, Dept, Date)` roster mask); active mask $m \in \{1\}^W$ (`features`) + $m_{\text{dept}} \in \{0,1\}^{N_{\text{dept}} \times W}$ (`depts`); supplied design `D` = deterministic weekly calendar `Date` + `IsHoliday`; continuous quantile/robust codec + discrete categorical codec (never interpolating `IsHoliday`); blockwise recoupling `[Group 1: stores | Group 2: weekly features | Group 3: Weekly_Sales & roster mask]`; **unconditional** on `D` (direct paired conditional training if two-stage `depts`, no SMC).

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Paper, Dataset, Task`) | Verdict | Strict Evidence, Provenance & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **Paper `arXiv:2207.14406v1` Tables 2–4 (`NASDAQ` — `CPAR` vs. `CTGAN`, `MSAS` lags $1..25$)** | **`BLACK_BOX_AVOID`** | **0 lines of `MSAS` evaluator code** (Algorithm 2) and **0 paper reproduction scripts** exist in `sdv-dev/SDV` (`917f6fed`) or `sdv-dev/DeepEcho` (`836f7c48`). `nasdaq100_2019` is not bundled locally (unversioned dynamic S3 download at `sdv/datasets/demo.py:26, 474-522`, no SHA-256 pinning July 2022 `103`-seq / `25,784`-row snapshot). `MSAS` `Inter-Row Difference` formula is ambiguous; zero seeds or error bars are reported; `NO_HOLDOUT_POPULATION` omits all non-CTGAN sequential baselines; severe paper-vs-code mismatches (no Swish layers, linear $\mu$ not Softplus, 3-class stochastic `<TOKEN>` clamped to `[min_L, max_L]` instead of scalar $\tau > 0.5$, unreachable NB `'count'` head in `PARSynthesizer`, plus upstream bugs at `deepecho/models/par.py:404` and `sdv/sequential/par.py:348,491` + `deepecho/sequences.py:92-93`). |
| **Standalone `SDV` `PARSynthesizer` Baseline Reuse on `P02` (`Rossmann`, `Airbnb`, `Berka` — `ENTITY_HOLDOUT`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Pinned official repos `sdv-dev/SDV` (`917f6fed`, v`2.2.2.dev0`) + `sdv-dev/DeepEcho` (`836f7c48`, v`0.9.1.dev0`) are actively maintained pure-Python/PyTorch (`Python 3.10–3.14`, `PyTorch 1.13–2.9`, zero C++/CUDA build risk; 13/13 sequential `.py` files pass `ast.parse`). Requires documented thin wrapper + isolated `venv` smoke test: (1) external RNG seeding (`PYTHONHASHSEED`, `random`, `numpy`, `torch`) since `PARSynthesizer`/`PARModel` lack a `seed` API; (2) denormalizing parent tables into `context_columns` strictly inside `protocol/prepare.py` train entities and deduplicating parent rows post-sampling; (3) canonical `(entity, time)` pre-sorting and full-batch RAM/VRAM + $O(L^2)$ sampling monitoring on `Airbnb`/`Berka`; (4) logging upstream bugs (`par.py:404`, `par.py:348,491`/`sequences.py:92-93`) on unmodified baseline runs. **License (`BUSL-1.1` / BSL 1.1):** Non-OSI DataCebo license; permits academic benchmarking & derivatives with license notice, prohibits commercial Synthetic Data [Creation] Service until 4-year Change Date → MIT. |
| **Standalone `SDV` `PARSynthesizer` Baseline Reuse on `P03` (`CMAPSS`, `PTB-XL`, `Citi Bike` — `NO_HOLDOUT_POPULATION`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Same clean pure-Python/PyTorch stack, `venv` install + smoke test, external seeding, canonical pre-sorting, and BSL 1.1 (`BUSL-1.1`) terms as `P02`. `PTB-XL` (`W = 100` fixed) cleanly avoids the variable-length `par.py:404` bug (join `ptbxl_database` + `diagnostic_superclass` into `context_columns`). `CMAPSS` (`L <= 362`) and `Citi Bike` (`5,793` irregular variable-length bikes) run directly as single-table inputs while documenting `O(L^2)` sampling time, full-batch memory, and the two upstream bugs (`par.py:404`, `par.py:348,491`/`sequences.py:92-93`). |
| **Standalone `SDV` `PARSynthesizer` on Multi-Child `P03` `Walmart` (`stores` → `features` + `depts`)** | **`BLACK_BOX_AVOID`** *(native multi-child)* | `sdv/sequential/par.py:163-164` strictly rejects multi-table metadata (`InvalidMetadataError: 'PARSynthesizer can only be used with a single table.'`), and `SDV`'s multi-table `HMASynthesizer` is non-sequential. Native `PARSynthesizer` cannot jointly model coupled `features` + `depts` child tables without custom wide-roster pivoting/flattening outside official SDV (`ALMOST_SURELY_REPRODUCIBLE` only if restricted to single-table `stores+features` or an explicitly pivoted store-week table). |
