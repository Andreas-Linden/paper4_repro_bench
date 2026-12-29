# Paper Audit: DoppelGANger (`15_doppelganger`)

* **Paper ID:** `15_doppelganger` (Category B, Roster #15)
* **Title:** *Using GANs for Sharing Networked Time Series Data: Challenges, Initial Promise, and Open Questions*
* **arXiv Version Audited:** `arXiv:1909.13403v5` (`cs.LG`, cross-listed `cs.DC`, `cs.NI`, `stat.ML`; v1: `2019-09-30`, v5: `2021-01-17`)
* **Published Venue:** ACM Internet Measurement Conference (IMC '20), October 27–29, 2020, Virtual Event, USA (`DOI: 10.1145/3419394.3423643`, `ISBN: 978-1-4503-8138-3/20/10`)
* **Audit Status:** **Stage 1 (Paper-Only Extraction) COMPLETE** | Stages 2–5: `TBD in Stage 2–5`
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `1909.13403v5.pdf`, `tex_src/main.tex`, `tex_src/main.bbl`, `tex_src/sections_nsdi20_v1/*.tex`, and `tex_src/figure_nsdi20/**/*.pdf`). No GitHub repositories or external web resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `lin2020using`).
* **Authors & Affiliations:**
  * **Zinan Lin** — Carnegie Mellon University, Pittsburgh, PA 15206 (`zinanl@andrew.cmu.edu`)
  * **Alankar Jain** — Carnegie Mellon University, Pittsburgh, PA 15206 (`alankarjain91@gmail.com`)
  * **Chen Wang** — IBM, New York, NY 10022 (`Chen.Wang1@ibm.com`)
  * **Giulia Fanti** — Carnegie Mellon University, Pittsburgh, PA 15206 (`gfanti@andrew.cmu.edu`)
  * **Vyas Sekar** — Carnegie Mellon University, Pittsburgh, PA 15206 (`vsekar@andrew.cmu.edu`)
* **Venue & Formatting Provenance:** Compiled PDF (`1909.13403v5.pdf`, 20 pages, 26 figures, 8 tables) uses `\documentclass[sigconf]{acmart}` with ACM IMC '20 proceedings headers and page-1 ACM Reference Format (`20 pages. https://doi.org/10.1145/3419394.3423643`), plus the arXiv margin stamp `arXiv:1909.13403v5 [cs.LG] 17 Jan 2021`. *(Note: Internal LaTeX directory/file names `sections_nsdi20_v1/`, `figure_nsdi20/`, `*_NSDI2020.pdf`, and macro `\newcommand{\ibm}{Redacted}` reflect an earlier NSDI 2020 double-blind submission lineage.)*
* **Paper-Claimed Code, Baseline, & Dataset URLs (Paper Claims Only — Unverified in Stage 1):**
  * **DoppelGANger Official Code & Documentation (Section 4.4, p. 7):** `https://github.com/fjxmlzn/DoppelGANger` (claimed to include code and detailed documentation on data format, hyperparameter setting, model training, and data generation).
  * **Dataset Sources (Section 5.1.1, Appendix A, References):**
    * *Wikipedia Web Traffic (`WWT`):* `https://www.kaggle.com/c/web-traffic-time-series-forecasting` (Google, 2018; `goog-web-traffic`).
    * *FCC Measuring Broadband America (`MBA`):* `https://www.fcc.gov/reports-research/reports/measuring-broadband-america/raw-data-measuring-broadband-america-seventh` (FCC, December 2018 release; `mba-data`).
    * *Google Cluster Usage Traces (`GCUT`):* Reiss, Wilkes & Hellerstein (2011), *Google cluster-usage traces: format+ schema* (`reiss2011google`; no direct download URL printed in references).
    * *IBM Cloud Container Trace (Case Study §5.3, p. 12):* Proprietary internal IBM cloud ML-service container trace (not publicly released).
  * **Baseline & Privacy Library URLs Cited in Paper:**
    * *TimeGAN:* `https://bitbucket.org/mvdschaar/mlforhealthlabpub/src/02edab3b2b6d635470fa80184bbfd03b8bf8082d/alg/timegan/` (`timegan-code`).
    * *RCGAN / RGAN:* `https://github.com/ratschlab/RGAN` (`rcgan-code`).
    * *TensorFlow Privacy:* `https://github.com/tensorflow/privacy` (`andrew2019tensorflow`).
    * *Market Simulator:* Buehler et al. (2020), *A Data-driven Market Simulator for Small Data Environments*, SSRN 3632431 (`market-sim`; paper notes public code availability without printing a GitHub URL).
  * **Third-Party Adopter Citations (§5.3, p. 12):** Hazy blog (`https://hazy.com/blog/2020/07/09/how-to-generate-sequential-data`) and Boogie Software blog (`https://blog.boogiesoftware.com/2020/02/synthesizing-series-of-transactions.html`).

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **DoppelGANger (`DG`)** is a **WGAN-GP adversarial generator** for **entity-level multi-dimensional time series paired with static metadata**.
  * **Data abstraction (§3.1, p. 3):** A dataset $\mathcal{D} = \{O^1, \dots, O^n\}$ consists of i.i.d. samples/entities $O^i = (A^i, R^i)$, where:
    * $A^i = [A^i_1, \dots, A^i_m]$ is a vector of $m$ static **metadata** attributes (numeric and/or categorical).
    * $R^i = [R^i_1, \dots, R^i_{T^i}]$ is a variable-length sequence of $T^i$ **records**, each $R^i_j = (t^i_j, f^i_j)$ with sorted timestamp $t^i_j < t^i_{j+1}$ and $K$-dimensional **measurements** $f^i_j = [f^i_{j,1}, \dots, f^i_{j,K}]$ (continuous and/or categorical).
  * **Transported object:** Jointly synthesized raw-space (per-sample normalized) static metadata vector $A^i$, per-sample range-normalization "fake metadata" $(\max\{f^i\} \pm \min\{f^i\})/2$, and padded multi-dimensional measurement sequence $\tilde{f}^i_{1:T_{\max}}$ concatenated with per-step binary stop-generation flags $[p_1, p_2]$. No autoencoder/latent embedding space is used (unlike TimeGAN or VAEs).
* **Decoupled Three-Stage Generator Architecture (§4.1–4.4, Fig. 7, App. B):**
  * Factorizes the joint distribution as $P(A^i, R^i) = P(A^i)\cdot P(\tilde{A}^i_{\text{minmax}} \mid A^i)\cdot P(\tilde{R}^i \mid A^i, \tilde{A}^i_{\text{minmax}})$ across three coupled neural modules:
    1. **Metadata Generator (`MLP`):** Maps random noise $z_{\text{meta}}$ to real metadata $A^i = (A^i_1, \dots, A^i_m)$. Architecture: **2 hidden layers × 100 units** (App. B, p. 17).
    2. **Min/Max ("Fake Metadata") Generator (`MLP`):** Takes generated real metadata $A^i$ plus noise $z_{\text{minmax}}$ and outputs per-series normalization metadata $\tilde{A}^i_{\text{minmax}} = \bigl((\max\{f^i\} + \min\{f^i\})/2,\; (\max\{f^i\} - \min\{f^i\})/2\bigr)$ (stored as midpoint and half-range so generated $\min \le \max$ automatically; §4.2 fn. 3, p. 6). Architecture: **2 hidden layers × 100 units** (App. B, p. 17).
    3. **Batch-Mode Measurement Generator (`LSTM`):** **1-layer LSTM with 100 units** (App. B, p. 17). At each recurrent pass $k \in \{1, \dots, \lceil T/S \rceil\}$, it takes as input the generated real metadata $A^i$, the generated fake min/max metadata $\tilde{A}^i_{\text{minmax}}$, and a per-step noise vector $z_k$ (Fig. 7, p. 7), and jointly outputs **$S$ consecutive records** $R_{(k-1)S+1}, \dots, R_{kS}$ ("batch generation", §4.1, Fig. 3). Reducing unroll steps from $T$ to $\lceil T/S \rceil$ mitigates LSTM long-range forgetting (default rule of thumb: $S = 5$ or choosing $S$ so $T/S \approx 50$; §4.1 p. 5, §4.4 p. 7).
* **Dual-Discriminator WGAN-GP Architecture & Objective (§4.3, Fig. 7, App. B):**
  * **Primary Discriminator ($D_1$):** **MLP with 4 hidden layers × 200 units** taking the full flattened sample (real metadata + fake min/max metadata + full padded measurement sequence with generation flags) → scalar Wasserstein critic score.
  * **Auxiliary Metadata Discriminator ($D_2$):** **MLP with 4 hidden layers × 200 units** discriminating exclusively on the metadata vector $T_2(x)$ — Figure 7 explicitly brackets **both** real metadata $(A_1, \dots, A_m)$ **and** fake min/max metadata $(\max \pm \min)/2$ as inputs to $D_2$ (confirmed by Fig. 6 showing $D_2$ fixes `(max+min)/2` tail collapse).
  * **Training Objective (WGAN-GP, Gulrajani et al. 2017; App. B p. 17):**
    $$\min_G \max_{D_1, D_2}\; \mathcal{L}_1(G, D_1) + \alpha \mathcal{L}_2(G, D_2),$$
    where each $\mathcal{L}_i$ is the Wasserstein-GP critic loss with gradient penalty weight $\lambda = 10.0$ and auxiliary loss weight $\alpha = 1$. *(Note: App. B Eq. on p. 17 has a composition typo `T_i(D_i(x))` instead of `D_i(T_i(x))` in the first expectation.)*
  * **Optimization:** **Adam** optimizer (`lr = 0.001`, `batch_size = 100` for both generators and discriminators), trained up to **200,000 batches** (`400 epochs` at $N_{\text{train}} = 50,000$). Wasserstein loss is explicitly motivated for both mode-collapse mitigation and better categorical generation.
* **Mode-Collapse Mitigation (Auto-Normalization, §4.2):**
  * Instead of global min–max scaling alone, each individual continuous time series $f^i$ is rescaled **per sample** to a uniform range (`[0, 1]` or `[-1, 1]`), and its per-sample `(max + min)/2` and `(max - min)/2` are converted into learned "fake metadata" generated by Stage 2 and used to unscale Stage 3 outputs back to realistic ranges.
* **Mixed-Type Handling (App. B, p. 17):**
  * **Categorical metadata & categorical measurements:** One-hot encoded in data; generator applies a **softmax** output layer per categorical variable (continuous relaxed probabilities fed directly to WGAN-GP critics during training).
  * **Continuous metadata & continuous measurements:** Generator applies **sigmoid** (when data is normalized to `[0, 1]`) or **tanh** (when normalized to `[-1, 1]`); configurable per dataset.
* **Variable-Length Generation & Extrapolation Contract (§4.1, App. B p. 17, Fig. 17):**
  * **Stop-Flag Mechanism:** Each time step appends a 2-dim categorical **generation flag**: `[1, 0]` while active (sequence does not end at this step) and `[0, 1]` on the final active step. Post-termination padding steps are zero-filled in **both** measurement channels and generation flags (`[0, 0]` in Fig. 17).
  * **Inference Stopping Rule:** Generator emits softmax probabilities $[p_1, p_2]$ ($p_1 + p_2 = 1$). Unrolling continues while $p_1 > p_2$ and terminates when $p_1 < p_2$, padding all remaining slots to $T_{\max}$ with zeros. Generation flags are passed to $D_1$ so sequence lengths are learned adversarially.
  * **Optional Length Control:** App. B notes users can alternatively unroll the LSTM for any desired fixed number of steps (note however that $D_1$ is a fixed-width MLP tied to training $T_{\max}$, so extrapolation beyond training $T_{\max}$ is never evaluated and unsupported during training).
  * **Timestamp Handling (§4.1, p. 5):** Two modes: (1) ignore timestamps when equally spaced and aligned across entities (used in all 3 benchmarks); (2) encode initial timestamp as extra static metadata and inter-arrival times as an extra measurement channel (described conceptually, not evaluated empirically).
* **Conditioning & Business-Secret Obfuscation (§4.4, §6.1):**
  * Supports conditional generation on arbitrary metadata $A^i$ by replacing or retraining only the isolated Stage-1 Metadata Generator MLP (leaving Stage-2 Min/Max and Stage-3 LSTM fixed), holding $\mathbb{P}(R^i \mid A^i)$ invariant while modifying $\mathbb{P}(A^i)$ (with explicit caveat in §6.1 that large marginal shifts break physical system invariants like resource exhaustion).
* **Hyperparameters Omitted from Paper:** Latent noise vector dimensions ($d_{z,\text{meta}}, d_{z,\text{minmax}}, d_{z,\text{rnn}}$), hidden-layer activations (ReLU/LeakyReLU), MLP normalization layers (BatchNorm/LayerNorm), Adam $(\beta_1, \beta_2)$, discriminator-to-generator step ratio ($n_{\text{critic}}$; §5.2 p. 9 only says it was not tuned per dataset), exact batch size $S$ used for `WWT` main tables, `GCUT`, and `MBA`, exact `GCUT` padded $T_{\max}$, exact `[0,1]` vs `[-1,1]` setting per dataset, whether previous step outputs $R_{(k-1)S+1:kS}$ feed back into LSTM step $k$, and DP-SGD parameters (`noise_multiplier`, `l2_norm_clip`, $\delta$, microbatches) for Fig. 16.
* **Parameter Count:** **Not reported in the paper.** *(Analytical lower bound on core hidden-to-hidden weights only: Metadata MLP $100 \times 100 = 10\text{k}$; Min/Max MLP $100 \times 100 = 10\text{k}$; 1-layer LSTM $4 \cdot 100 \cdot (100 + d_{\text{in}} + 1) \ge 40\text{k}$; $D_1$ & $D_2$ hidden cores $2 \times 3 \times 200^2 = 240\text{k}$ — dominated in $D_1$ by the flattened input projection $200 \times D_{\text{flat}}$, which depends on unspecified noise dims, one-hot widths, and `GCUT` $T_{\max}$.)*
* **NFE / Forward Passes (Generation):** Single-pass adversarial synthesis (no iterative denoising/ODE steps): **1** Metadata MLP pass + **1** Min/Max MLP pass + **$\lceil T / S \rceil$** sequential LSTM passes (e.g., on WWT $T=550$: `110` LSTM passes at $S=5$ or `50` passes at $S=11$).

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (8 Tables Total: 5 in Section 5 Main Body + 3 in Appendix A)

All 8 compiled tables have been extracted verbatim into RFC-4180 CSVs under `tables_paper/`:

| Table # | CSV File | PDF Location | LaTeX Label | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 5.1.1, p. 8 | `tbl:data` | Qualitative checklist of 3 studied datasets (`WWT`, `MBA`, `GCUT`) × 3 challenges (time & metadata correlation, multi-dim measurements, variable length). |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 5.2, p. 10 | `tbl:fcc-wd` | `MBA` Wasserstein-1 distance ($\downarrow$, GB) of 2-week total bandwidth CDF for `DSL` and `Cable` across 5 models (`DoppelGANger` bolded best: `0.68`, `0.74`). |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 5.2, p. 10 | `tbl:wiki-autocorr-mse` | `WWT` autocorrelation MSE ($\downarrow$, median across multiple runs) for 7 baselines (`50k` train) + `DoppelGANger` (`50k`: `0.0009`, `500`: `0.0024`). No cells bolded. |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | Sec. 5.2, p. 11 | `tab:training-time` | `WWT` average training time (hrs, $\downarrow$) on 50k samples for 8 models (`Naive GAN`: `5h`, `DG`: `17h`, `TimeGAN`: `258h`). No cells bolded. |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | Sec. 5.2, p. 11 | `tbl:rank` | Spearman rank correlation ($\uparrow$) of downstream prediction algorithms (`B→B'` vs `A→A'`) on `GCUT` and `WWT` across 5 models. **Contains `HMM = 0.01` typo (true value from Fig. 25 is `0.10`)**. |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | App. A, p. 17 | `tbl:google-schema` | Full schema of `GCUT`: 1 categorical metadata, 9 continuous float measurements, variable-length timestamp. |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | App. A, p. 18 | `tbl:web-schema` | Full schema of `WWT`: 3 categorical metadata, 1 integer measurement (`views`), daily timestamp. |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | App. A, p. 18 | `tbl:mba-schema` | Full schema of `MBA`: 3 categorical metadata, 2 continuous measurements (`ping loss rate`, `traffic byte counter`), timestamp *(example date typo `2015-09-01` vs 2017 prose)*. |

* **Boldface Highlights Recorded in Tables 2 & 5:**
  * **Table 2:** `DoppelGANger` bolded on both `DSL` (`0.68`) and `Cable` (`0.74`) — mathematically correct minima.
  * **Table 5:** `GCUT`: `DoppelGANger` (`1.00`), `AR` (`1.00`), `RNN` (`1.00`) bolded; `WWT`: `DoppelGANger` (`0.80`), `AR` (`0.80`) bolded — mathematically correct maxima (though `HMM` GCUT value `0.01` is a typo for `0.10`).

#### Compiled Figures (26 Compiled Figures Covering 70 Unique PDF Assets / 72 Inclusions + 1 Unused Asset = 71 Files)

Full visual inspections, axes, vector-verified exact numbers, and figure-level anomalies are documented in [`figures_paper.md`](figures_paper.md):
* **Schematics (5):** Fig. 2 (p. 4, canonical GAN), Fig. 3 (p. 5, batch generation $S=3$), Fig. 7 (p. 7, DG architecture), Fig. 12 (p. 11, $A/A'/B/B'$ split), Fig. 17 (p. 18, generation flag).
* **Design Ablations (3):** Fig. 4 (p. 5, WWT MSE vs. $S \in \{1,5,10,25,50\}$), Fig. 5 (p. 6, WWT auto-normalization traces), Fig. 6 (p. 7, WWT `(max+min)/2` aux-discriminator & TimeGAN/RCGAN ablation).
* **Structural Fidelity & Resource Cost (9):** Fig. 1 (p. 3, WWT autocorrelation), Fig. 8 (p. 9, GCUT CPU–memory Pearson corr. CDF), Fig. 9 (p. 9, GCUT length hist DG vs. RNN), Fig. 10 (p. 10, GCUT end-event hist), Fig. 11 (p. 10, WWT MSE vs. training size, 5 runs), Fig. 14 (p. 12, IBM container max CPU %; plus 1 unused fonted twin `container-3_cpu-usage-pct_max_hist_combined.pdf`), Fig. 18 (p. 19, GCUT length hist all 5 models), Fig. 19 (p. 19, WWT Wikipedia domain hist), Fig. 20 (p. 19, MBA DSL & Cable 2-week bandwidth CDFs).
* **Memorization Audits (3):** Figs. 21, 22, 23 (pp. 19–20, 3 random synthetic samples + top-3 squared-error training neighbors for WWT, GCUT, MBA; 36 sub-plots total).
* **Downstream Utility & Ranking (4):** Fig. 13 (p. 11, GCUT 5-classifier TSTR accuracy), Fig. 24 (p. 20, WWT 4-regressor TSTR $R^2$), Fig. 25 (p. 20, GCUT TSTS ranking — **scrambled legend bug**), Fig. 26 (p. 20, WWT TSTS ranking).
* **Privacy Analysis (2):** Fig. 15 (p. 12, WWT LOGAN membership inference vs. $N \in [200, 50\text{k}]$), Fig. 16 (p. 13, WWT DP-GAN autocorrelation at epoch 15 across 5 $\epsilon$ values).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (3 Public Benchmarks + 1 Proprietary Industrial Case Study)

| Dataset | Paper Citation & Raw Source | Raw Size & Filtering Rules (App. A) | Final Used Entities ($N$) | Train / Test Split ($A / A'$) | Metadata ($m$, Types & Known Cardinalities) | Measurements ($K$, Types) | Sequence Length ($T^i$) | Sampling Cadence & Span |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **WWT** (*Wikipedia Web Traffic*) | Google (2018), Kaggle `web-traffic-time-series-forecasting` | `145k` raw pages → remove pages with any missing data → `117k` remaining → sample `100k` | `100,000` | `50,000 / 50,000` | `3` categorical: `Wikipedia domain` (**9** classes in Fig. 19), `access type` (`mobile-web`, `desktop`, `all-access`, etc.), `agent` (`spider`, `all-agent`, etc.) | `1` numeric (integer): daily `views` | Fixed `550` | Daily, `2015-07-01` to `2016-12-31` |
| **MBA** (*FCC Measuring Broadband America*) | FCC (Dec 2018, 7th Report) | `4,378` homes (Sep–Oct 2017 hourly); only `45` homes complete hourly in `10/01–10/15/2017` → average into 6-hr bins (valid if $\ge 1$ obs/6h) → `739` valid homes → sample `600` | `600` | `300 / 300` *(inferred 50/50 per Fig. 12)* | `3` categorical: `technology` (`cable`, `fiber`, `DSL`, etc.), `ISP` (`AT&T`, `Verizon`, etc.), `state` (`PA`, `CA`, etc.) | `2` numeric: `ping loss rate` (float; min across measured servers), `traffic byte counter` (int; bytes sent+received excl. active tests) | Fixed `56` (14 days × 4 6-hr bins) | 6-hourly average, `2017-10-01` to `2017-10-15` |
| **GCUT** (*Google Cluster Usage Traces*) | Reiss, Wilkes & Hellerstein (2011) | From pool of `112,372` tasks *(implied by filtering %)*, drop: `197` (`0.17%`) no end event, `1,403` (`1.25%`) discontinuous timestamps, `7,018` (`6.25%`) empty records, `3,754` (`3.34%`) mismatched end times → uniformly sample `100,000` tasks | `100,000` | `50,000 / 50,000` | `1` categorical: `end event type` (**4** classes in Fig. 10: `EVICT` 6,529, `FAIL` 16,156, `FINISH` 21,276, `KILL` 6,039 in 50k) | `9` continuous floats: `CPU rate`, `maximum CPU rate`, `sampled CPU usage`, `canonical memory usage`, `assigned memory usage`, `maximum memory usage`, `unmapped page cache`, `total page cache`, `local disk space usage` | Variable: max `2,497`; `97.06%` have $T^i \le 50$ *(Fig. 9 confirms $>50$ retained)* | 5-min aggregated logs (from 1-s stats), 29 days in May 2011 |
| **IBM Cloud Container** *(Case Study §5.3 only)* | Internal IBM cloud ML service (proprietary) | Not reported | Not reported | Not reported | `1` categorical: `container image name` | Resource usage measurements (at least `CPU usage %`; full schema not reported) | Not reported | Not reported |

* **Omitted Dataset Details:** Exact categorical cardinalities for `WWT` (`access type`, `agent`) and `MBA` (`technology`, `ISP`, `state`), exact `GCUT` padding horizon $T_{\max}$ used in training, subsampling seeds (`117k→100k`, `739→600`, `→100k`), and exact `WWT`/`MBA`/`GCUT` feature normalization transforms prior to per-sample auto-normalization (e.g., whether log-transform was applied to heavy-tailed `views` or `traffic byte counter`).

#### Preprocessing, Scaling & Post-Processing
* **Missing-value handling:** Complete-case entity filtering — `WWT` drops all pages with any missing day (`145k → 117k`); `GCUT` drops tasks with missing end events, gaps, empty records, or mismatched end times; `MBA` aggregates hourly data into 6-hour means and drops any home missing an entire 6-hour bin (`4,378 → 739`).
* **Scaling / Normalization:**
  * Paper (§4.2, App. B) states continuous features are configurable between `[0, 1]` (sigmoid) and `[-1, 1]` (tanh), plus per-sample **auto-normalization** storing $(\max\{f^i\} \pm \min\{f^i\})/2$ as fake metadata.
  * Memorization plots (Figs. 21–23) and Fig. 5–6 visually confirm `WWT` is scaled to **`[-1, 1]`**, while `GCUT` and `MBA` are scaled to **`[0, 1]`**.
  * Whether global min/max scaling (used to map fake min/max metadata into `[0, 1]` or `[-1, 1]`) is fitted strictly on training split $A$ or on full $A \cup A'$ is **not specified in the paper**.
  * **Post-processing / clamping:** None described; Figure 5(bottom) exhibits rescaled WWT values exceeding `+1.0` (up to `~+1.1`), indicating unclipped inverse auto-normalization.
* **Baselines Configuration (§5.1.2, App. B):**
  * `HMM`: Unspecified number of hidden states/emissions; generates metadata independently from empirical training multinomial.
  * `AR`: Nonlinear MLP ($p=3$ lags: $R_t = f(A, R_{t-1}, R_{t-2}, R_{t-3})$), 4 hidden layers × 200 units, Adam `lr=0.001`, `batch_size=100`; metadata drawn from training multinomial, $R_1$ drawn from fitted Gaussian.
  * `RNN`: 1-layer LSTM (100 units), teacher-forced next-step prediction conditioned on metadata $A$, Adam `lr=0.001`, `batch_size=100`; metadata drawn from training multinomial, $R_1$ from fitted Gaussian.
  * `Naive GAN`: MLP generator (4×200) and MLP discriminator (4×200), WGAN-GP ($\lambda=10.0$), Adam `lr=0.001`, `batch_size=100`, jointly generating flattened metadata + measurements.
  * `TimeGAN`: Modified official code (`timegan-code`) run on `WWT` **without metadata** (unable to handle metadata or variable-length GCUT natively; length truncation copies empirical training lengths).
  * `RCGAN` (`RGAN` unconditioned variant): Official code (`rcgan-code`) with hyperparameters copied from its longest (`T=30`) experiment, run on `WWT` **without metadata**.
  * `Market Simulator`: Public VAE-based financial simulator (`market-sim`), run on `WWT` (Table 3, Table 4, Fig. 1; no hyperparameters reported).

#### Split Topology & Authors' Exact Motivation
* **Split Classification:** **`ENTITY_HOLDOUT` (50/50 Entity-Level Random Split)** across all three primary datasets (`WWT`: 50k/50k pages; `GCUT`: 50k/50k tasks; `MBA`: 300/300 homes inferred from 600 total and 50% diagram).
* **Exact Split Construction (§5.2 p. 11, Fig. 12):** Real dataset $\mathcal{D}$ is partitioned into two equal-sized disjoint entity sets: training set **$A$ (50%)** and held-out test set **$A'$ (50%)**. Each generative model is trained strictly on $A$ and generates synthetic sets **$B$ (50%)** and **$B'$ (50%)** (total synthetic size equals real dataset size: $50\text{k} + 50\text{k}$ on WWT/GCUT).
* **Authors' Exact Motivation for This Split:**
  1. **Testing cross-domain predictive generalization (TSTR vs. TRTR, §5.2 p. 11):** *"We split real data into two sets of equal size: a training set A and a test set A'. We then train a generative model (e.g., DG or a baseline) on training set A. We generate datasets B and B' for training and testing. Finally, we evaluate event prediction algorithms by training a predictor on A and/or B, and testing on A' and/or B'. This allows us to compare the generalization abilities of the prediction algorithms both within a class of data (real/generated), and generalization across classes (train on generated, test on real) [37]."*
  2. **Testing algorithm-ranking preservation when users possess only synthetic data (TSTS vs. TRTR, §5.2 p. 11):** *"For this use case, users have only generated data, so we want the ordering (accuracy) of algorithms on real data to be preserved when we train and test them on generated data. In other words, for each class of generated data, we train each of the predictive models on B and test on B'... We compare this ranking with the ground truth ranking, in which the predictive models are trained on A and tested on A'."*
* **Ambiguity on Microbenchmark Comparison Target:** Figures 9, 10, 18, and 19 plot exact histograms over `50,000` real and `50,000` synthetic samples (matching $|A| = |A'| = 50,000$), and Section 5.2 states models in Tables 3–4 are trained on `50,000` samples, but the paper **never explicitly states** whether the structural microbenchmarks (Figs. 1, 6, 8–11, 18–20; Tables 2–3) compare generated samples against training split $A$ or held-out split $A'$. (The memorization plots Figs. 21–23 explicitly search nearest neighbors in the **training** set.)

#### Evaluation Protocol (Metrics, Downstream Models, Privacy, Compute & Seeds)
* **Structural Microbenchmarks (§5.2, App. C):**
  1. *Autocorrelation & MSE (`WWT`, Fig. 1, Fig. 4, Fig. 11, Table 3):* Average autocorrelation across daily page-view series at lags $1 \dots 549$; quantitative MSE between generated and real mean autocorrelation curves (exact autocorrelation estimator—normalized vs. unnormalized, zero-variance handling—not written as a formula).
  2. *Sequence-Length Histogram (`GCUT`, Fig. 9, Fig. 18):* Qualitative histogram overlay of integer sequence lengths $1 \dots 49$.
  3. *Cross-Measurement Correlation CDF (`GCUT`, Fig. 8):* Empirical CDF of per-task Pearson correlation between `CPU rate` and `assigned memory usage` (handling of constant/length-1 tasks not specified).
  4. *`(max+min)/2` Range Histogram (`WWT`, Fig. 6):* Histogram of per-series $(\max+\min)/2$ over normalized series.
  5. *Metadata Marginal Histograms (`GCUT` Fig. 10, `WWT` Fig. 19):* Qualitative bar-count overlays on `end event type` (4 classes) and `Wikipedia domain` (9 classes).
  6. *Conditional Metadata–Measurement CDF & Wasserstein-1 Distance (`MBA`, Table 2, Fig. 20):* Integrated absolute error ($\int |F_{\text{real}}(x) - F_{\text{syn}}(x)|\,dx$, in GB) between 2-week total bandwidth CDFs conditioned on `technology = DSL` and `technology = Cable`.
  7. *Non-Memorization Audit (Figs. 21–23):* Top-3 squared-error nearest neighbors in training data for 3 uniformly sampled synthetic time series per dataset.
* **Downstream Predictive Modeling — TSTR ($B \to A'$ vs. $A \to A'$):**
  * *`GCUT` End Event Type Classification (§5.2 p. 11, Fig. 13):* Predict 4-class `end event type` from time-series observations (exact feature representation / padding / truncation fed to tabular classifiers is **not specified**). 5 classifiers: `MLP`, `NaiveBayes`, `LogisticRegression`, `DecisionTree`, `LinearSVM` (architectures/hyperparameters/sklearn defaults **not specified**). Metric: classification `Accuracy` ($\uparrow$).
  * *`WWT` Traffic Forecasting (App. D p. 20, Fig. 24):* Given first `500` days of daily page views, forecast next `50` days (`501–550`). 4 regression models: `MLP (5 layers)` (200 nodes each), `MLP (1 layer)` (100 nodes), `LinearRegression`, `KernelRidge` (RBF kernel; other hyperparameters/regularization unspecified). Metric: coefficient of determination $R^2 = 1 - \frac{\sum_i (y_i - f(x_i))^2}{\sum_i (y_i - \bar{y})^2}$ ($\uparrow$; whether pooled across all 50 target days or averaged per day is unspecified).
* **Downstream Algorithm Comparison — TSTS ($B \to B'$ vs. $A \to A'$; Table 5, Figs. 25–26):**
  * Compute **Spearman's rank correlation** ($\uparrow$) between classifier accuracy rankings (`GCUT`, $n=5$) or regressor $R^2$ rankings (`WWT`, $n=4$) on $B \to B'$ vs. ground truth $A \to A'$.
* **Privacy Evaluation (§6.2, Figs. 15–16):**
  * *DP-GAN (`WWT`, Fig. 16):* DoppelGANger trained with **TensorFlow Privacy** (`andrew2019tensorflow`) DP-SGD; evaluates autocorrelation qualitatively at epoch 15 across 5 $\epsilon$ levels (`1.87e+08`, `1.64e+06`, `1.05e+01`, `1.45e+00`, `4.56e-01`; $\delta$ and DP-SGD hyperparameters omitted).
  * *Membership Inference (`WWT`, Fig. 15):* LOGAN white/black-box attack framework (Hayes et al., 2019; exact variant—white-box discriminator score vs. black-box shadow/Monte-Carlo—and attacker architecture **not specified**). Metric: attack success rate (50% = random guessing) across training set sizes $N \in \{200, 500, 1000, 2000, 5000, 10000, 20000, 50000\}$.
* **Hardware, Runtime, Replicates & Seeds:**
  * *Compute (§5.2 p. 10, Table 4):* Single **NVIDIA Tesla V100 (16 GB VRAM)** + **Intel Xeon Gold 6148 CPU (24 GB RAM)** (via XSEDE Bridges PSC). Unoptimized WWT (50k) average training time: `DG = 17h` vs. `Naive GAN = 5h`, `Market Simulator = 6h`, `HMM = 8h`, `RNN = 22h`, `RCGAN = 29h`, `AR = 93h`, `TimeGAN = 258h`.
  * *Replicates:* **5 independent runs** explicitly stated for Fig. 11 (`median` plotted); Table 3 says *"multiple independent runs"* (`median` reported, exact count unstated); Figs. 13, 24, 25, 26 plot error bars without specifying run count or whether bars show SD, SE, or min/max; Table 2, Table 4, Fig. 4, Fig. 15, Fig. 16 report single values / curves without uncertainty bounds.
  * *Random Seeds:* **Zero random seeds** (data subsampling, 50/50 split, model initialization, synthetic sampling, classifier training) are reported anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **Direct Text-vs-Plot Contradiction in GCUT Predictive Modeling (Section 5.2 p. 11 vs. Figure 13):**
   * Section 5.2 claims *"we find that **DG performs better than other baselines for all five classifiers**."* Exact vector extraction from Figure 13 proves DG wins on only **3 of 5** (`MLP`: `0.6631`, `LogisticRegression`: `0.6489`, `LinearSVM`: `0.6718`) and **loses on 2 of 5**: on `NaiveBayes` DG (`0.3465 ± 0.0339`) ranks **4th of 5 synthetic models** behind `RNN` (`0.4092`), `AR` (`0.3849`), and `Naive GAN` (`0.3601`); on `DecisionTree` DG (`0.3722 ± 0.0412`) loses to `RNN` (`0.3864 ± 0.0275`).
2. **Digit-Transposition Typo in Table 5 (`HMM` on `GCUT`: `0.01` vs. True `0.10`):**
   * Table 5 (p. 11) reports `HMM` Spearman rank correlation = **`0.01`** on `GCUT`. For $n=5$ distinct classifiers, $\rho = 1 - \frac{6\sum d_i^2}{120} = 1 - \frac{\sum d_i^2}{20}$ can only be an integer multiple of `0.10`. Computing $\rho$ on the exact vector bar heights of Figure 25 reproduces **9 of 10** Table 5 entries identically (`1.00, 1.00, 1.00, 0.90` on GCUT; `0.80, 0.80, 0.20, -0.60, -0.60` on WWT) and yields **`0.10`** for `HMM` on `GCUT` ($\sum d_i^2 = 18$), proving `0.01` is a transposition typo.
3. **Scrambled Legend Bug in Figure 25 (`google_cluster/rank_NSDI2020.pdf`):**
   * Figure 25 sorts the 5 classifiers descending by real-data accuracy (`MLP 0.8220 > DecisionTree 0.8070 > LinearSVM 0.7127 > LogisticRegression 0.6893 > NaiveBayes 0.3697`, matching Figure 13 to 4 decimals), but assigns the **unsorted** legend labels `[MLP, NaiveBayes, LogisticRegr., DecisionTree, LinearSVM]`, mislabeling 4 of the 5 bar series!
4. **Wrong Model Name in Figure 6(d) Legend (`RCGAN/_2.pdf` Labeled `TimeGAN`):**
   * Figure 6(d) (`wiki_web/design_choice/RCGAN/_2.pdf`) is captioned `(d) RCGAN`, but the legend embedded inside the PDF reads **`TimeGAN`** (copy-paste plotting bug).
5. **Mislabeled X-Axis Unit in Figures 9 & 18 (`Task duration (seconds)` vs. 5-Minute Record Count):**
   * Figures 9 and 18 overlay the LaTeX x-axis label `Task duration (seconds)` spanning `0–50`, whereas Appendix A specifies 5-minute measurement intervals and `97.06%` of tasks having length $\le 50$ records (exact bar sum over bins `1..49` is `48,502 / 50,000 = 97.00%`). Thus the axis shows **record count (units of 5 minutes)**, not seconds (off by a factor of 300×).
6. **Math Error in Auto-Normalization Worked Example (§4.2 p. 6) & Sign-Order Error in Figure 7:**
   * Section 4.2 (L160–161) writes: for $f^1(t) = \sin(t)$, *"We have $\min(f^1) = -1$, **$\max(f^1) = 2$**"* (should be `1`, as written 5 lines later in $\tilde{A}^1 = (-1, 1)$).
   * Figure 7 writes `(min±max)/2` (where `(min - max)/2 ≤ 0`), whereas Section 4.2 fn. 3 writes `(\max\{f^i\} \pm \min\{f^i\})/2` (non-negative half-range). Figure 7 also prints lowercase `s` in `R_{T-s+1}` vs. uppercase `S` in `R_S`.
7. **Function-Composition Typo in WGAN-GP Objective (Appendix B, p. 17):**
   * App. B writes $\mathbb{E}_{x\sim p_x}[T_i(D_i(x))]$ instead of $\mathbb{E}_{x\sim p_x}[D_i(T_i(x))]$ (applying projection $T_i$ outside scalar critic $D_i$).
8. **Missing Probability Operator & Negation Omission in Privacy Section (§6.2, pp. 12–13):**
   * Page 12 defines $(\epsilon, \delta)$-DP as $\mathcal{M}(z; \mathcal{D}) \le e^\epsilon \mathcal{M}(z; \mathcal{D}') + \delta$ without $\Pr[\cdot]$ over output events.
   * Page 13 (L99) writes *"However, DP alone **does quantify** the efficacy of membership inference attacks"* (missing *"not"*).
   * Figure 16 reports DP budgets $\epsilon$ at epoch 15 without disclosing $\delta$, noise multiplier, or gradient clipping norm.
9. **Wrong Cross-Reference, Wrong Metric Name, & Missing Regression Model in Main Text:**
   * Section 5.2 (p. 9, L160) refers to **`Figure 7`** (`\ref{fig:architecture}`) instead of **`Figure 6`** (`\ref{fig:(max+min)/2}`) when discussing the `(max+min)/2` distribution.
   * Section 5.2 (p. 9, L156) refers to Figure 8 (CPU–memory cross-measurement Pearson correlation) as *"the true **auto-correlation** coefficient distribution."*
   * Section 5.2 (p. 11, L321) lists only 3 WWT regressors (*"MLP, linear regression, and Kernel regression"*), omitting that two distinct MLPs (`1 layer` and `5 layers`, total **4** regressors) are used in App. D, Fig. 24, Fig. 26, and Table 5.
10. **Schema Date & Spelling Errors (Appendix A Tables 6–8 & Table 5):**
    * Table 8 (`MBA` schema) lists example timestamp **`2015-09-01 1:00`**, contradicting Appendix A prose stating the MBA data spans **September–October 2017** (`10/01/2017–10/15/2017`).
    * Tables 6, 7, 8 misspell `"Timestamp Discription"`; Table 8 writes `"activate measurements"` (for *active*); Table 5 caption writes `"predication algorithms"` (for *prediction*); Table 3 writes `"MarketSimulator"` vs. Table 4 `"Market Simulator"`; Appendix A repeats `"from 10/01/2017 from 10/15/2017"` twice.
11. **Unclamped Out-of-Range Rescaling in Figure 5(bottom):**
    * Several auto-normalized WWT traces exceed `+1.0` (up to `~+1.1`) despite being described as normalized to `[-1, 1]`, demonstrating absence of post-generation range clamping.
12. **Severe Underspecification of Key Reproducibility Hyperparameters & Baseline Fairness Gaps:**
    * Missing: latent noise dims, critic update ratio $n_{\text{critic}}$, MLP activations/normalization, exact $S$ per dataset (`WWT`, `GCUT`, `MBA`), `GCUT` max padded length $T_{\max}$, exact downstream classifier/regressor inputs and hyperparameters, LOGAN attack variant, DP-SGD parameters, and all random seeds.
    * `TimeGAN` and `RCGAN` were evaluated **only on `WWT` without metadata** (with `RCGAN` using hyperparameters copied from a `T=30` experiment onto `T=550`, leading to near-total collapse at `-1`), and neither is included in Table 2 (`MBA`), Table 5 (`GCUT`/`WWT` rank), Fig. 8–10, Fig. 13, or Fig. 24.

---

## Stage 2: Official Repository Forensic Audit

*(Audit Status Note: Stage 1 above is sealed verbatim. Stages 2–5 below are based on a complete 100%-line forensic inspection of every file in the cloned official repository.)*

### 2.1 Repository Provenance, Layout & License

* **Official GitHub URL:** `https://github.com/fjxmlzn/DoppelGANger`
* **Branch & Exact Commit SHA:** `master` | `05f36ec6c3850863751d4f3f88d180e9b12cb3eb` (HEAD commit message: `Update README.md`)
* **License:**
  * Root [`LICENSE`](file:///Users/alfa/.gemini/antigravity/brain/ad917800-e1ea-4d24-a7ef-d4b11008c8d1/scratch/catB_repos/15_doppelganger/LICENSE#L1-L11): **The Clear BSD License** (Copyright © 2019 Carnegie Mellon University).
  * [`gan/op.py.LICENSE`](file:///Users/alfa/.gemini/antigravity/brain/ad917800-e1ea-4d24-a7ef-d4b11008c8d1/scratch/catB_repos/15_doppelganger/gan/op.py.LICENSE#L1-L23): **MIT License** (Copyright © 2016 Taehoon Kim; portions of `gan/op.py` adapted from `carpedm20/DCGAN-tensorflow`).
* **Repository Size & Complete File Inventory (24 `.py` files + 2 `README.md` + 2 licenses + 3 `.gitkeep`):**
  * `gan/` (core TensorFlow 1.x library, 7 `.py` files, 1,912 lines total): `__init__.py` (`0` L), `output.py` (`22` L), `load_data.py` (`20` L), `op.py` (`115` L), `util.py` (`233` L), `network.py` (`497` L), `doppelganger.py` (`1,025` L).
  * `example_training/` (`config.py`, `gan_task.py`, `main.py`): GPUTaskScheduler-driven training sweep for `google`, `web`, and `FCC_MBA`.
  * `example_training(without_GPUTaskScheduler)/main.py`: Standalone WWT (`data/web`, `sample_len=10`) trainer.
  * `example_generating_data/` (`config_generate_data.py`, `gan_generate_data_task.py`, `main_generate_data.py`) & `example_generating_data(without_GPUTaskScheduler)/main.py`: Checkpoint-loop synthetic data dumpers.
  * `example_dp_training/` (`config.py`, `gan_task.py`, `main.py`) & `example_dp_generating_data/` (`config_generate_data.py`, `gan_generate_data_task.py`, `main_generate_data.py`): TensorFlow Privacy DP-SGD WWT (`epoch=15`) runners.
  * `example_retraining_attribute/` (`config.py`, `gan_task.py`, `main.py`): Fixed-feature attribute-generator retraining demo (`web_retraining`, `fix_feature_network=True`).
  * `data/` (`README.md`, `FCC_MBA/.gitkeep`, `google/.gitkeep`, `web/.gitkeep`): **Empty placeholder directories only.**
* **Third-Party Adopters / Modern Ports Mentioned in `README.md:16-22`:** `README.md` provides **no official PyTorch port** from the authors. Under `## Users` (`README.md:16-22`), it links to external blog/docs posts from **Hazy**, **Boogie Software**, **Gretel.ai** (KDnuggets post showcasing Gretel's independent open-source PyTorch `DGAN` reimplementation in `gretel-synthetics`), and **YData** (`ydata-synthetic` 1.3).

---

### 2.2 Data Acquisition, Preprocessing, Normalization & Split Code

* **Data Acquisition (`data/README.md:12`, `README.md:68, 78`, `gan/load_data.py:6-20`):**
  * **Zero raw data download scripts, zero raw-to-NPZ filtering/aggregation scripts, and zero 50/50 split (`A / A'`) scripts exist anywhere in the repository.**
  * `README.md:68, 78` and `data/README.md:12` point solely to an external Google Drive folder (`https://drive.google.com/drive/folders/19hnyG8lN9_WWIac998rT6RtBB9Zit70X?usp=sharing`) hosting opaque pre-processed, pre-split, pre-normalized archives (`data_train.npz`, `data_feature_output.pkl`, `data_attribute_output.pkl`) for `web` (WWT), `google` (GCUT), and `FCC_MBA` (MBA). The proprietary **IBM** container dataset is completely absent.
  * `gan/load_data.py:6-20` loads `data_{flag}.npz` (default `flag="train"` — `data_test.npz` is **never loaded** anywhere in the repository) and unpickles `data_feature_output.pkl` and `data_attribute_output.pkl`. Every runner executes a namespace monkeypatch `sys.modules["output"] = output` (`example_training/gan_task.py:18`, `example_training(without_GPUTaskScheduler)/main.py:5`, etc.) because the Google Drive `.pkl` files were serialized against a pre-refactor top-level `output` module.
* **Global Scaling Fit Scope & Leakage Check:**
  * `README.md:34-35` specifies that continuous columns in `data_train.npz` must *already* be globally scaled to `[0, 1]` or `[-1, 1]` prior to ingestion. Because the raw-to-NPZ scripts are unreleased, **whether global min/max (or log) scalers were fitted strictly on split $A$ or leaked across $A \cup A'$ is unverifiable from the repository.**
* **Per-Sample Auto-Normalization (`gan/util.py:96-188`):**
  * `normalize_per_sample()` (`gan/util.py:137-188`) computes per-sample `min`/`max` across the time axis (`np.amin(data_feature, axis=1)`, `np.amax(data_feature, axis=1)`, `lines 140-141`), pads them by `eps = 1e-4` (`max_ + eps`, `min_ - eps`, `lines 150-151`), and appends two fake continuous attributes per continuous feature:
    1. `(max_ + min_) / 2.0` with `normalization = output.normalization` (`ZERO_ONE` → sigmoid, or `MINUSONE_ONE` → tanh; `lines 153-159`),
    2. `(max_ - min_) / 2.0` with **`normalization = Normalization.ZERO_ONE`** (always sigmoid `[0, 1]`; `lines 154, 160-164`).
  * **Variable-Length Limitation (`gan/util.py:139`):** Line 139 explicitly comments `# assume all samples have maximum length`. Computing `np.amin`/`np.amax` over the full padded array includes trailing zeros, which would corrupt `min`/`max` on variable-length sequences (explaining why `self_norm` is disabled on `google`/GCUT).
  * **Inverse Auto-Normalization & Absence of Clamping (`gan/util.py:96-134`):** `renormalize_per_sample()` recovers `max_ = max_plus_min_d_2 + max_minus_min_d_2` and `min_ = max_plus_min_d_2 - max_minus_min_d_2` (`lines 108-113` — confirming paper footnote 3's `(max ± min)/2`, refuting Fig. 7's `(min ± max)/2`), maps `MINUSONE_ONE` features to `[0, 1]` via `(x + 1)/2`, rescales by `x * (max_ - min_) + min_` (`lines 118-123`), masks inactive timesteps by `* tmp_gen_flags` (`lines 129-130`), and drops fake attributes (`line 132`). **No post-hoc clipping** to `[0, 1]` or `[-1, 1]` is performed — directly explaining why Stage 1 Figure 5(bottom) exhibits rescaled WWT spikes exceeding `+1.0` (since independently generated `midpoint ∈ [-1, 1]` + `half_range ∈ [0, 1]` can sum up to `+2.0`).
* **Variable-Length Generation Flag (`gan/util.py:191-233`, `gan/doppelganger.py:48-82`):**
  * `add_gen_flag()` enforces `length % sample_len == 0` (`gan/util.py:218-219`, `gan/doppelganger.py:196-197`; raises `Exception` otherwise).
  * Appends a 2-dim `DISCRETE` flag (`is_gen_flag=True`) where dim 0 is `shift_gen_flag` (1 if next step is active, 0 otherwise) and dim 1 is `(1 - shift_gen_flag) * data_gen_flag_t`, where `data_gen_flag_t` marks **entire `sample_len` chunks** containing $\ge 1$ active step (`gan/util.py:220-231`). Thus, if a sequence ends mid-chunk (e.g., length 1 with `sample_len=3`, documented at `gan/doppelganger.py:58-60`), the remaining slots *within that final active chunk* receive `[0, 1]` (not `[0, 0]`), and `[0, 0]` zero-padding begins only at the next chunk boundary.
* **Split Construction & Seeding:**
  * **No train/test split code exists** for real data; only synthetic output splitting into `generated_data_train.npz` ($B$) and `generated_data_test.npz` ($B'$) exists (`example_generating_data/gan_generate_data_task.py:181-211`), using `generate_num_train_sample = 50000` and `generate_num_test_sample = 50000` globally across all datasets (`example_generating_data/config_generate_data.py:39-40`).
  * **Zero random seeds** (`tf.set_random_seed` / `np.random.seed`) appear anywhere across all 24 `.py` files. `"run": [0, 1, 2]` in `config.py:41, 51, 61` is solely a directory-naming tag for 3 unseeded runs.

---

### 2.3 Model Architecture, Training Loop & DP-SGD Implementation (`gan/network.py`, `gan/doppelganger.py`, `gan/op.py`, `example_*/config*.py`)

* **TensorFlow 1.x Framework:** Built strictly on static-graph **TensorFlow 1.x** (`tf.Session`, `tf.placeholder`, `tf.variable_scope`, `tf.layers.dense`, `tf.contrib.layers.batch_norm`, `tf.nn.rnn_cell.LSTMCell`, `tf.nn.rnn_cell.MultiRNNCell`, `tf.while_loop`, `tf.train.AdamOptimizer`, `tf.train.Saver`).
* **Generator (`DoppelGANgerGenerator`, `gan/network.py:107-497`):**
  * *Stage 1 (`attribute_real`) & Stage 2 (`attribute_addi`) MLPs (`lines 213-282`):* `attribute_num_layers = 3` (`config.py:24`) builds `3 - 1 = 2` hidden layers of `100` units (`linear → ReLU → tf.contrib.layers.batch_norm(momentum=0.9, epsilon=1e-5, updates_collections=None)` at `lines 226-232`, `gan/op.py:24-40`), followed by per-attribute `linear` heads (`softmax` for `DISCRETE`, `sigmoid` for `ZERO_ONE`, `tanh` for `MINUSONE_ONE`; `lines 238-262`).
  * **Undisclosed `tf.stop_gradient` + Hard `argmax` Coupling (`gan/network.py:245-248, 277-281, 218-222, 358`):** Softmax outputs (`part_attribute`) go to `all_attribute` (fed to $D_1$ and $D_2$), whereas `part_discrete_attribute` applies **hard one-hot `tf.one_hot(tf.argmax(sub_output, axis=1), output.dim)`** for discrete outputs and wraps **all** outputs (discrete & continuous) in **`tf.stop_gradient(part_discrete_attribute)` (`line 277`)** before conditioning Stage 2 (`line 221`) and Stage 3 (`line 358`). Therefore, LSTM/feature discriminator gradients **never backpropagate** into Stage 1 or Stage 2 MLPs!
  * *Stage 3 (`feature`) Batched LSTM (`lines 292-497`):* `feature_num_layers = 1`, `feature_num_units = 100` (`tf.nn.rnn_cell.LSTMCell` wrapped in `MultiRNNCell`, `lines 294-301`). Initial state defaults to **`RNNInitialStateType.RANDOM`** (`tf.random_normal(mean=0.0, stddev=1.0)` for both `c_0` and `h_0`, `lines 315-326`; `config.py:28`). Per-step input concatenates `[all_discrete_attribute, feature_input_noise[i]]` (`noise=True`, `feed_back=False` in all configs; `lines 358-366`, `config.py:17-18`). Each pass emits `sample_len` ($S$) records via `sample_len * len(feature_outputs)` separate `linear` heads (`lines 371-395`) inside a dynamic `tf.while_loop` that halts early once all batch items emit `argmax(gen_flag) == 1` (`lines 400-428`), zero-filling remaining passes (`lines 439-458`) and zeroing whole post-termination chunks (`lines 475-490`).
  * **Latent Noise Dimensions (`gan/doppelganger.py:30, 771-777`):** `attribute_latent_dim = 5`, `feature_latent_dim = 5` (standard normal `np.random.normal`), never overridden in any `config.py`.
  * **Python 3 Float-Division Bug (`gan/network.py:494`):** `tf.reshape(feature, [batch_size, time * self.sample_len, self.feature_out_dim / self.sample_len])` uses `/` instead of `//`, yielding a Python `float` in Python 3 (`TypeError` in `tf.reshape`).
* **Discriminators (`Discriminator` & `AttrDiscriminator`, `gan/network.py:43-99`):**
  * Both default to `num_layers = 5`, `num_units = 200` (`5 - 1 = 4` hidden layers of `200` units with `linear → ReLU` and **no** BatchNorm — `batch_norm` lines are commented out at `lines 62-63, 90-91`), followed by a `linear(1)` scalar head.
  * `Discriminator` flattens and concatenates `[input_feature, input_attribute]` (`lines 54-56`); `AttrDiscriminator` flattens `input_attribute` (which contains **both** real metadata and Stage-2 fake min/max metadata when `self_norm=True`, `doppelganger.py:336-338, 378-380`).
* **Training Objective, Optimization & Dataset Configs (`gan/doppelganger.py:446-578, 912-1025`, `example_training/config.py:10-68`):**
  * *WGAN-GP Loss (`lines 449-529`):* Joint gradient penalty on `[interpolates_input_feature, interpolates_input_attribute]` for $D_1$ (`d_gp_coe = 10.0`, `EPS = 1e-8` inside `tf.sqrt`), separate gradient penalty on `interpolates_input_attribute` for $D_2$ (`attr_d_gp_coe = 10.0`), and generator loss `g_loss = g_loss_d + g_attr_d_coe * g_loss_attr_d` with `g_attr_d_coe = 1.0`.
  * *Optimizer & Schedule:* `tf.train.AdamOptimizer(lr=0.001, beta1=0.5)` for $G$, $D_1$, $D_2$ (`doppelganger.py:32-34, 531-577`); `batch_size = 100`, **`d_rounds = 1`**, **`g_rounds = 1`**, `num_packing = 1` (`config.py:11-21`).
  * *Minibatch Sampling WITH Replacement (`doppelganger.py:936-938`):* Every epoch draws `data_id = np.random.choice(N, size=(N, num_packing))` with `replace=True` (default), NOT permutation without replacement.
  * *Exact Dataset Configs (`example_training/config.py:37-68`):*
    * **`google` (GCUT):** `epoch=400` (`200,000` batches at 50k), `run=[0,1,2]`, `sample_len=[1, 5, 10]`, **`aux_disc=False`**, **`self_norm=False`**.
    * **`web` (WWT):** `epoch=400` (`200,000` batches at 50k), `run=[0,1,2]`, `sample_len=[1, 5, 10, 25, 50]`, **`aux_disc=True`**, **`self_norm=True`**. *(Standalone `example_training(without_GPUTaskScheduler)/main.py:16` hardcodes `sample_len=10`.)*
    * **`FCC_MBA` (MBA):** `epoch=17000` (`51,000` batches at 300), `run=[0,1,2]`, `sample_len=[1, 4, 8]`, **`aux_disc=False`**, **`self_norm=False`**.
  * *Checkpoint Dumping (`example_generating_data/gan_generate_data_task.py:138-175`):* Generates `50k + 50k` samples for **every** `extra_checkpoint_freq` epoch (`80` checkpoints on WWT/GCUT, `20` on MBA) reusing identical noise arrays (`lines 131-138`) — leaving checkpoint selection undocumented in the paper.
* **DP-SGD & Attribute Retraining (`gan/doppelganger.py:10-14, 537-571, 916-933`, `example_dp_training/config.py`, `example_retraining_attribute/`):**
  * *DP-SGD:* Uses legacy TF 1.x `dp_optimizer.DPAdamGaussianOptimizer` (`num_microbatches = batch_size = 100`, `dp_delta = 1e-5`) on `d_loss_unflattened` and `attr_d_loss_unflattened` (generator untouched via post-processing). Exact Fig. 16 config (`example_dp_training/config.py:39-48`): `dataset="web"`, `epoch=15`, `run=0`, `sample_len=10`, `aux_disc=True`, `self_norm=True`, `dp_noise_multiplier ∈ [0.01, 0.1, 1.0, 2.0, 4.0]`, `dp_l2_norm_clip=1.0`.
  * *DP Accountant Approximation (`doppelganger.py:918-932`):* When `aux_disc=True`, halves `noise_multiplier` (`* 0.5`) rather than doubling steps / scaling by $1/\sqrt{2}$ under RDP composition, ignores `d_rounds > 1`, and applies a Poisson-subsampling accountant to `replace=True` draws.
  * *Attribute Retraining (`example_retraining_attribute/gan_task.py:120`, `doppelganger.py:306-312, 348-360, 531-535, 891-908`):* `fix_feature_network=True` restores `/feature` and `/attribute_addi` checkpoints and masks their outputs to zero before $D_1$, while still passing full `generator.trainable_vars` to Adam and running `generator.build(..., train=True)` (`line 301`), which **still mutates Stage-2 `/attribute_addi` BatchNorm moving statistics** inline (`gan/op.py:36`, `updates_collections=None`)!

---

### 2.4 Evaluation Code, Dependencies & Build Risk

* **Evaluation & Baseline Code:** **Completely absent (`0` files / `0` lines).** No scripts exist for autocorrelation MSE, Wasserstein-1 CDFs, Pearson correlation CDFs, histograms, nearest-neighbor checks, GCUT/WWT TSTR classifiers/regressors, TSTS Spearman rank correlation, LOGAN membership inference, or any of the 7 paper baselines (`HMM`, `AR`, `RNN`, `Naive GAN`, `TimeGAN`, `RCGAN`, `Market Simulator`). Only training-time qualitative PNG plotters (`gan/util.py:8-94`) and a raw critic-scoring helper (`doppelganger.py:643-666`, `discriminate_from`) exist.
* **Dependencies & Build Risk:**
  * **No `requirements.txt`, `setup.py`, `pyproject.toml`, or container specification.**
  * `README.md:25` targets **Python 2.7.5 / 3.5.2** and **TensorFlow 1.4.0–1.15** (EOL since 2020), plus optional legacy `tensorflow_privacy` (TF 1.x API) and external `GPUTaskScheduler` (`https://github.com/fjxmlzn/GPUTaskScheduler`, `README.md:71`), `numpy`, `matplotlib`, `tqdm`.
  * **Severe Modern-Hardware / Environment Incompatibility:** `tf.contrib.layers.{batch_norm,layer_norm}` (`gan/op.py:34, 48`) and TF 1.x `tf.Session`/`tf.placeholder` were removed in TensorFlow 2.x; TensorFlow 1.15 wheels only support Python $\le 3.7$ and CUDA $\le 10.0$ (incompatible with Python 3.10+, CUDA 11/12, and NVIDIA Ampere RTX A5000 GPUs without major container/fork hacks), and `gan/network.py:494` contains a Python 3 float-division `tf.reshape` crash.
* **Read-Only Static Verification (`ast.parse`):** Ran `ast.parse` across all **24** `.py` files in the repository: **24/24 parsed cleanly** (`0` Python 3 syntax errors), confirming the blockers are runtime TF 1.x / `tf.contrib` obsolescence, `gan/network.py:494` float division, missing raw/split/eval pipelines, and missing dependency manifests.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Category | Stage 1 (Paper Claim — `arXiv:1909.13403v5`) | Stage 2 (Repo Reality — Exact `file:line`) | Impact / Root Cause |
| :--- | :--- | :--- | :--- |
| **`aux_disc` & `self_norm` Disabled on GCUT & MBA** | §4.2–4.4 presents auto-normalization + auxiliary discriminator as core DG design; §5.2 p. 9 (Fig. 10) explicitly claims GCUT mode collapse is mitigated *"with our second discriminator"*. | `example_training/config.py:45-46, 65-66` & `example_generating_data/config_generate_data.py:51-52, 71-72`: **`aux_disc=False` AND `self_norm=False`** on **both `google` (GCUT) and `FCC_MBA` (MBA)**! Only `web` (`WWT`, `lines 55-56`) enables them. `gan/util.py:139` explicitly notes `normalize_per_sample` assumes fixed max length (`# assume all samples have maximum length`). | **Major paper-vs-code contradiction:** Full DoppelGANger is only ever run on WWT; GCUT Fig. 10 never used the auxiliary discriminator; auto-normalization does not support variable-length series. |
| **Undisclosed `tf.stop_gradient` & Hard `argmax` Coupling** | §4.3 & Fig. 7 depict end-to-end joint adversarial training of Stage 1 → Stage 2 → Stage 3 from combined $D_1 + \alpha D_2$. | `gan/network.py:245-248, 277-281, 221, 358`: Discrete attributes are discretized via hard `argmax` one-hot and **all** Stage 1 & Stage 2 conditioning outputs are wrapped in **`tf.stop_gradient()`** before entering Stage 2/3. | Feature-LSTM discriminator gradients never backpropagate into Metadata or Min/Max MLPs; major undisclosed architectural choice. |
| **Raw Data, Filtering, Global Scaling & 50/50 Split Scripts** | App. A specifies exact filtering (`145k→117k→100k`, `112,372→100k`, `4378→739→600`) and §5.2 Fig. 12 specifies 50/50 split $A / A'$. | `data/{web,google,FCC_MBA}/` contain only `.gitkeep`; `README.md:68,78` points to opaque pre-processed Google Drive `.npz`/`.pkl` binaries; `gan/load_data.py:6-8` only loads `data_train.npz` (never `data_test.npz`). **0 raw-data, filtering, scaling, or split scripts.** | Cannot reproduce from raw sources or audit whether global scaling leaked $A'$ statistics into $A$. |
| **Evaluation & Baseline Code** | Tables 2–5 & Figs. 1, 4–6, 8–11, 13–16, 18–26 evaluate 7 baselines, autocorrelation MSE, W1 CDFs, Pearson CDFs, 5 GCUT classifiers, 4 WWT regressors, Spearman $\rho$, and LOGAN MIA. | **0 evaluation scripts, 0 baseline implementations, 0 LOGAN MIA scripts** in the entire repository (only training PNG plots in `gan/util.py:8-94` and raw `discriminate_from` at `doppelganger.py:643-666`). | None of the paper's quantitative tables or figures can be reproduced from the official repo alone. |
| **Batch Size `S` (`sample_len`) & Training Budget** | §4.1 p. 5 highlights $S=5$ as working well (Fig. 4 min at $S=5$); §4.4 recommends $T/S \approx 50$; App. B mentions *"up to 200,000 batches (400 epochs at 50k)"*. | `example_training/config.py:42,52,62` sweeps `google: [1,5,10]`, `web: [1,5,10,25,50]`, `FCC_MBA: [1,4,8]` (`epoch=17000` → `51,000` batches on MBA, undisclosed in paper); standalone WWT (`without_GPUTaskScheduler/main.py:16`), DP (`example_dp_training/config.py:42`), and retraining (`example_retraining_attribute/config.py:36,44`) all default to **`sample_len=10`** (`T/S = 55`). | Paper never identifies which `sample_len` and which of the 80 saved checkpoints (`gan_generate_data_task.py:138-142`) produced each reported table/figure. |
| **Replicate Count, Seeding & Batch Sampling** | Fig. 11 states **5** independent runs; Table 3 states *"multiple independent runs"*; Figs. 13, 24–26 show error bars; zero seeds stated. | `example_training/config.py:41,51,61` configures **`run: [0, 1, 2]` (3 runs, not 5)** with **zero RNG seeds** anywhere; `gan/doppelganger.py:936-938` draws minibatches via `np.random.choice(..., replace=True)` (with replacement). | Non-deterministic training; run count mismatch (3 vs. 5); sampling-with-replacement differs from standard epoch shuffling. |
| **Undisclosed Network, Optimizer & Normalization Details** | App. B omits noise dims, Adam $\beta_1$, $n_{\text{critic}}$, hidden activations, BatchNorm, LSTM initial state, `feed_back`, and clamping. | `gan/doppelganger.py:30-34`, `gan/network.py:61,89,230-232,315-326`, `config.py:14-28`: `latent_dim=5` (both attr & feat), Adam `beta1=0.5`, `d_rounds=1`, `g_rounds=1`, `feed_back=False`, `initial_state="random"` ($N(0,1)$), ReLU+BatchNorm in Stage 1/2 MLPs, ReLU-only in $D_1$/$D_2$, unclipped `renormalize_per_sample` (`gan/util.py:112-124` — explains Fig. 5(bottom) $>+1.0$ spikes and confirms `(max ± min)/2` over Fig. 7's `(min ± max)/2`). | Substantial hyper/architectural details omitted from the IMC '20 paper text. |
| **Stop-Flag Padding at `sample_len > 1`** | App. B & Fig. 17 show `[1,0]` active, `[0,1]` final step, `[0,0]` for all subsequent steps. | `gan/util.py:218-231` & `gan/doppelganger.py:55-66`: requires `length % sample_len == 0` and pads post-end slots *within the final active chunk* with `[0, 1]`, starting `[0, 0]` only at the next chunk boundary. | Implementation detail omitted from Fig. 17 (`S=1` only). |
| **MBA Generated Sample Count** | MBA has `600` total (`300` train / `300` test) homes. | `example_generating_data/config_generate_data.py:39-40, 65-73`: hardcodes `generate_num_train_sample = 50000`, `generate_num_test_sample = 50000` in `global_config` for all datasets including `FCC_MBA`. | Oversamples MBA by 166× unless manually edited per dataset. |
| **DP-SGD Config & Accounting** | §6.2 Fig. 16 omits $\delta$, noise multiplier, clip norm, and accounting method. | `example_dp_training/config.py:40-48` & `gan/doppelganger.py:36, 918-932`: `epoch=15`, `sample_len=10`, `dp_noise_multiplier ∈ [0.01, 0.1, 1.0, 2.0, 4.0]`, `dp_l2_norm_clip=1.0`, `dp_delta=1e-5`. Halves `noise_multiplier` (`* 0.5`) when `aux_disc=True` (conservative heuristic vs. $\sigma/\sqrt{2}$ RDP composition; ignores `d_rounds > 1` and `replace=True`). | Resolves Stage 1 DP omissions while exposing accounting approximations. |
| **Legacy TF 1.x Stack, Python 3 Bug & Retraining BN Drift** | §4.4 claims code enables independent validation and reproduction. | Hard TF 1.4–1.15 + `tf.contrib` (`gan/op.py:34,48`), no `requirements.txt`, Python 3 float-division bug (`gan/network.py:494`), `fix_feature_network=True` still updates Stage-2 BN moving stats (`doppelganger.py:301`, `op.py:36`), and `README.md:144` copy-paste typo on `disc_num_units`. | Official repo is non-functional on modern Python 3.10+ / CUDA 11–12 / Ampere GPUs without a full framework rewrite. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Paper `1909.13403v5` Original Benchmarks (`WWT`, `MBA`, `GCUT`, `IBM`)
1. **Does DISB need DoppelGANger's exact 50/50 splits (`WWT`, `MBA`, `GCUT`) for a fair head-to-head comparison?**
   * **No.** Although DoppelGANger's conceptual 50/50 `ENTITY_HOLDOUT` ($A / A'$) motivation (evaluating TSTR generalization $B \to A'$ and TSTS ranking preservation $B \to B'$) is methodologically sound in spirit, its published benchmark tables cannot be anchored reproducibly: (a) raw-to-NPZ filtering, global scaling, and 50/50 splits are trapped inside opaque Google Drive binaries with no scripts; (b) zero evaluation or baseline scripts exist in `fjxmlzn/DoppelGANger`; (c) two core DoppelGANger mechanisms (`aux_disc`, `self_norm`) were silently turned off on GCUT and MBA; (d) key published numbers contain internal errors (Table 5 `0.01` vs. `0.10`, Fig. 13 overclaim, Fig. 25 scrambled legend); and (e) the `IBM` case study is proprietary. Rather than attempting to reconstruct unanchored IMC '20 networking splits, Paper 4 positions DoppelGANger conceptually relative to our canonical entity-level mixed-type sequential pipelines **`P02`** and **`P03`**.
2. **Methodological flaws in original split, preprocessing, and official code:**
   * *Unverifiable global scaler fit scope:* Global `[0,1]` / `[-1,1]` preprocessing occurs off-repo prior to `data_train.npz`, preventing leakage verification between $A$ and $A'$.
   * *Checkpoint-selection & unseeded variance:* Generating 80 checkpoints per run with 0 seeds and high GAN run-to-run MSE variance (Fig. 11: up to 9× spread across runs) creates severe cherry-picking risk unless evaluation checkpointing is fixed a priori.
   * *Unclamped inverse auto-normalization & fixed-length `normalize_per_sample`:* `gan/util.py:139` fails on variable-length padded data, and `gan/util.py:112-123` permits out-of-range rescaled values (`> +1.0`).
   * *Missing microbenchmark holdout hygiene:* Structural microbenchmarks (50k real vs. 50k synthetic) never specify whether real samples come from held-out $A'$ or training $A$.
3. **Exact DISB Packing Contract (if `WWT`/`MBA`/`GCUT` were ever added as optional networking diagnostics — NOT primary Paper 4 pipelines):**
   * *`WWT` (`50k/50k` pages):* `W = 550`, `p = 3` static categorical metadata (`domain, access, agent`), `q = 1` continuous (`views`, train-only `log1p` + quantile/standard codec), active mask $m \in \{1\}^{550}$, supplied design $D = \text{calendar date / day-of-week}$, blockwise recoupling `[static page metadata | daily views]`, unconditional joint synthesis (no SMC).
   * *`GCUT` (`50k/50k` tasks):* Variable-length `W` (e.g., `W = 64` or truncated/full horizon with explicit binary active mask $m \in \{0,1\}^W$ — strictly avoiding DoppelGANger's fixed-length `normalize_per_sample` flaw), `p = 1` (`end event type`), `q = 9` continuous resource metrics, supplied design $D = \{0,\dots,W-1\}$, blockwise recoupling `[end event + duration mask | CPU metrics | memory & cache metrics | disk]`, unconditional joint synthesis.
   * *`MBA` (`300/300` homes):* `W = 56` (6-hourly over 14 days), `p = 3` static categorical (`technology, ISP, state`), `q = 2` continuous (`ping loss rate, traffic byte counter`), $m \in \{1\}^{56}$, supplied design $D = \text{6-hr timestamp index}$, blockwise recoupling `[static ISP/tech/state | ping loss & traffic]`, unconditional joint synthesis.

---

### 4.2 Positioning DoppelGANger Relative to Canonical Paper 4 Pipelines (`P02` & `P03`)
1. **Does DISB need `P02` (`ENTITY_HOLDOUT`: `Rossmann 892/223`, `Airbnb 8k/2k`, `Berka 3.6k/900`) and `P03` (`NO_HOLDOUT_POPULATION`: `CMAPSS`, `PTB-XL`, `Citi Bike`, `Walmart`) splits to position against DoppelGANger?**
   * **Yes (architecturally & historically), but NOT via the obsolete official TF 1.x repo.** DoppelGANger's data abstraction $O^i = (A^i, R^i)$ (static mixed attributes + multi-dimensional variable-length mixed sequences) maps directly onto two-table **`P02`** (`store→historical`, `users→sessions`, `accounts→trans`) and **`P03`** (`ptbxl_database→ECG`, single-table `CMAPSS`, `Citi Bike`). However, the official `fjxmlzn/DoppelGANger` TF 1.x codebase (`05f36ec6`) is **unusable as a runnable baseline on modern PyTorch/CUDA 11–12 hardware** (obsolete TF 1.4–1.15 + `tf.contrib`, Python 3 float-division crash, broken `normalize_per_sample` on variable-length sequences, strict `W % sample_len == 0` constraint incompatible with prime `W = 61` on Rossmann unless `S = 1`, and no multi-child relational support for `Walmart`).
   * **Recommended Paper 4 Disposition:** Treat official `fjxmlzn/DoppelGANger` as `BLACK_BOX_AVOID` and cite Lin et al. (IMC '20) as a seminal **Category B historical predecessor** (decoupled attribute MLP + auxiliary attribute critic + chunked RNN + auto-normalization). Because `P02` already covers 7 modern reproducible Category B generators (`TabDiT`, `TabularARGN`, `REaLTabFormer`, `ClavaDDPM`, `RDBDiff`, `RelDiff`, `SDV-PAR`) and `P03` covers 5+, DISB requires **zero** custom split changes for DoppelGANger. If a modern DoppelGANger implementation is ever desired on `P02`/`P03` as an extra GAN ablation, it must be imported and audited separately via an actively maintained third-party PyTorch port (e.g., Gretel's `gretel-synthetics` `DGAN`, mentioned via blog link in `README.md:21`), explicitly distinguished from the official CMU TF 1.x repo.
2. **Methodological harmonization if a PyTorch `DGAN` port were ever added to `P02`/`P03`:**
   * Fit all global/categorical/datetime codecs strictly on `protocol/prepare.py` training entities (fixing DoppelGANger's opaque preprocessing); disable or mask-fix `normalize_per_sample` on variable-length series (`Airbnb`, `Berka`, `CMAPSS`, `Citi Bike`); clamp inverse-scaled continuous channels to valid physical bounds (fixing `gan/util.py:112-123` overshoot); handle irregular timestamps via explicit `(start_time ∈ A^i, Δt ∈ R^i)` (§4.1 mode 2); fix explicit RNG seeds and evaluate fixed epoch budgets without post-hoc checkpoint selection.
3. **Exact DISB Packing Contract (`P02` & `P03` — Shared Canonical Contracts):**
   * DISB runs **once** per canonical `P02` dataset (`Rossmann`: `W=61, p=9, q=6`; `Airbnb`: `W=64, p=15, q=5, active mask m`; `Berka`: `W=128, p=5, q=6, active mask m`) and `P03` cohort (`CMAPSS`: `W=362, q=24, m`; `PTB-XL`: `W=100, p=17, q=12`; `Citi Bike`: `W=192, q=13, m`; `Walmart`: revised canonical store-week roster) with mixed-type train-only codecs, blockwise recoupling separating static entity attributes from dynamic channels (strictly generalizing DoppelGANger's decoupled MLP+LSTM without `stop_gradient` or `W % S == 0` constraints), and unconditional joint synthesis on supplied design `D` (no frozen-network SMC required).

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Paper, Dataset, Task`) | Verdict | Strict Evidence, Provenance & Exact Blocker Summary |
| :--- | :--- | :--- |
| **Paper `arXiv:1909.13403v5` WWT Fidelity, Downstream Forecasting, Ranking & Privacy (Tables 3–5, Figs. 1, 4–6, 11, 15–16, 19, 21, 24, 26)** | **`BLACK_BOX_AVOID`** | (1) **Zero raw-data acquisition, filtering (`145k→117k→100k`), global scaling, or 50/50 (`A/A'`) split scripts** in `fjxmlzn/DoppelGANger` (`05f36ec6`) — only opaque Google Drive `.npz`/`.pkl` links (`README.md:68,78`, `data/web/.gitkeep`), and `data_test.npz` is never loaded (`gan/load_data.py:6-8`); (2) **0 lines of evaluation, baseline, or LOGAN MIA code** across all 24 `.py` files; (3) **Obsolete EOL TensorFlow 1.4–1.15 + `tf.contrib`** (`gan/op.py:34,48`), zero `requirements.txt`, Python 3 float-division crash (`gan/network.py:494`), incompatible with Python 3.10+ / CUDA 11–12 / Ampere GPUs; (4) **Zero RNG seeds**, undocumented checkpoint selection across 80 saved epochs (`gan_generate_data_task.py:138-142`), `sample_len` ambiguity (`S=5` vs. `10`), and undisclosed `tf.stop_gradient` + `replace=True` sampling. |
| **Paper `arXiv:1909.13403v5` GCUT Fidelity, Downstream TSTR Classification & Ranking (Table 5, Figs. 8–10, 13, 18, 22, 25)** | **`BLACK_BOX_AVOID`** | All four blockers above **plus**: (1) **Direct paper-vs-code contradiction** — `example_training/config.py:45-46` sets **`aux_disc=False`** and **`self_norm=False`** on `google`, contradicting Sec. 5.2 p. 9 crediting the auxiliary discriminator for Fig. 10 (`gan/util.py:139` confirms `normalize_per_sample` fails on variable-length sequences); (2) **Multiple internal paper defects** — Sec. 5.2 Fig. 13 overclaim (DG wins 3/5, not 5/5 classifiers), Table 5 `HMM = 0.01` transposition typo (true `0.10`), Fig. 25 scrambled legend, and Figs. 9/18 mislabeled x-axis (`seconds` vs. 5-min records). |
| **Paper `arXiv:1909.13403v5` FCC MBA Conditional Bandwidth Fidelity (Table 2, Figs. 20, 23)** | **`BLACK_BOX_AVOID`** | All blockers above (no raw FCC Dec 2018 6-hr aggregation/split scripts, no W1/CDF evaluator or baselines, obsolete TF 1.x stack, `gan/network.py:494` Py3 bug) **plus** `example_training/config.py:65-66` disables **`aux_disc=False`** and **`self_norm=False`**, trains `17,000` epochs (undisclosed), and `example_generating_data/config_generate_data.py:39-40` globally hardcodes `50k + 50k` synthetic generation on a 300-home training set. |
| **Paper `arXiv:1909.13403v5` IBM Cloud Container Case Study (Sec. 5.3, Fig. 14)** | **`BLACK_BOX_AVOID`** | Proprietary internal IBM dataset (unreleased, schema/counts/splits/hyperparameters omitted) and zero code in repository. |
| **Standalone Official `fjxmlzn/DoppelGANger` (`05f36ec6`) Reuse on Paper 4 Pipelines (`P02`, `P03`)** | **`BLACK_BOX_AVOID`** *(official TF 1.x repo)* | Official CMU repo is strictly locked to EOL **TensorFlow 1.4–1.15** (`tf.contrib.layers`, `tf.Session`, Python 2.7/3.5, CUDA $\le 10.0$), fails on Python 3 (`gan/network.py:494`), lacks `requirements.txt`/packaging/seed API, breaks auto-normalization on variable-length sequences (`gan/util.py:139`), enforces `W % sample_len == 0` (`gan/util.py:218` — forces `S=1` on prime `W=61` Rossmann), and cannot natively model multi-child relational tables (`Walmart`). Retain as historical Category B citation (`lin2020using`); any future runnable DoppelGANger ablation on `P02`/`P03` would require separately auditing an independent modern PyTorch port (e.g., Gretel `gretel-synthetics` `DGAN`, noted in `README.md:21`). |
