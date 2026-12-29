# Paper Audit: TimeVAE & KoVAE (`29_timevae_kovae`)

* **Paper ID:** `29_timevae_kovae` (Category C, Roster #29 — Companion VAE Time-Series Generation Audit)
* **Covered Works:**
  * **Part A — TimeVAE:** *TimeVAE: A Variational Auto-Encoder for Multivariate Time Series Generation* (Desai et al., 2021) — `arXiv:2111.08095v3` (`cs.LG`; v1: `2021-11-15`, v3: `2021-12-07`; 10 pages, 4 figures, 3 tables; preprint header `"Under review as a conference paper at ICLR 2022"`).
  * **Part B — KoVAE:** *Generative Modeling of Regular and Irregular Time Series Data via Koopman VAEs* (Naiman et al., ICLR 2024) — `arXiv:2310.02619v2` (`cs.LG`; v1: `2023-10-04`, v2: `2024-05-13`; 27 pages, 16 numbered figures + 1 unnumbered inset, 10 tables; published at *The Twelfth International Conference on Learning Representations, ICLR 2024*).
* **Audit Status:** **COMPLETE (Stages 1–5)**
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `29a_timevae/tex_src/*`, `29b_kovae/tex_src/*`, PDFKit text/page mapping of `2111.08095v3.pdf` and `2310.02619v2.pdf`, and downscaled JPEG previews of figure assets) before opening any repository. Stages 2–5 were produced via full forensic inspection of the cloned official repositories (`abudesai/timeVAE@9914576b`, `abudesai/syntheticdatagen@139d63f1`, and `azencot-group/KoVAE@bf8cc95d`).

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citations, Provenance & Paper-Claimed URLs

* **BibTeX Entries:** Both entries are saved verbatim in [`citation.bib`](citation.bib):
  * Part A key: `desai2021timevae`
  * Part B key: `naiman2024kovae`

#### Part A — TimeVAE (`arXiv:2111.08095v3`)
* **Authors & Affiliations (`29a_timevae/tex_src/main.tex` L36–47):**
  * **Abhyuday Desai** — independent / Verint Systems Inc (commented-out double-blind block L24–33 lists Verint Systems Inc; compiled author block lists email only: `abhyuday.desai@gmail.com`).
  * **Cynthia Freeman & Ian Beaver** — Verint Systems Inc, Melville, NY USA (`{cynthia.freeman,ian.beaver}@verint.com`).
  * **Zuhui Wang** — Stony Brook University (`wzhings@gmail.com`; commented-out affiliation block also lists Verint Systems Inc).
* **Venue & Formatting Provenance:** Compiled PDF (`2111.08095v3.pdf`, 10 pages, pdfTeX 1.40.21 / TeX Live 2020) prints the arXiv stamp `arXiv:2111.08095v3 [cs.LG] 7 Dec 2021` and the running header `"Under review as a conference paper at ICLR 2022"` on all 10 pages (authors edited `iclr2022_conference.sty` L88 so `\iclrfinalcopy` displays author names while retaining the `"Under review"` header). The arXiv source archive also contains a complete duplicate subdirectory `tex_src/ICLR 2022 Data Generator/`.
* **Paper-Claimed URLs (Paper Claims Only — Unverified in Stage 1):**
  * **TimeVAE Data / Code URL (Section 4.1, fn. 1, p. 6):** `https://github.com/abudesai/syntheticdatagen` *(Note: The roster mentions `abudesai/timeVAE`, which does **not** appear anywhere in `arXiv:2111.08095v3`; only `abudesai/syntheticdatagen` is printed in the paper.)*
  * **Commented-Out Dataset URLs in LaTeX Source (`main.tex` L227, NOT compiled in PDF):**
    * `energy`: `https://github.com/jsyoon0823/TimeGAN/tree/master/data`
    * `air`: `https://archive.ics.uci.edu/ml/datasets/Air+Quality`
  * **Baseline & Evaluator URLs Cited in Compiled Paper (§4.2–4.3, pp. 6–7):**
    * `RCGAN`: `https://github.com/ratschlab/RGAN`
    * `TimeGAN` (model + discriminative/predictive metric code): `https://github.com/jsyoon0823/TimeGAN`

#### Part B — KoVAE (`arXiv:2310.02619v2`)
* **Authors & Affiliations (`29b_kovae/tex_src/main.tex` L41–60):**
  * **Ilan Naiman** — Ben-Gurion University, UC Berkeley (`naimani@post.bgu.ac.il`)
  * **N. Benjamin Erichson** — LBNL and ICSI (`erichson@lbl.gov`)
  * **Pu Ren** — LBNL (`pren@lbl.gov`)
  * **Michael W. Mahoney** — ICSI, LBNL, and UC Berkeley (`mmahoney@stat.berkeley.edu`)
  * **Omri Azencot** — Ben-Gurion University (`azencot@cs.bgu.ac.il`)
* **Venue & Formatting Provenance:** Compiled PDF (`2310.02619v2.pdf`, 27 pages, pdfTeX 1.40.25 / TeX Live 2023) prints `arXiv:2310.02619v2 [cs.LG] 13 May 2024` and the camera-ready header `"Published as a conference paper at ICLR 2024"` across all 27 pages (`arxiv_meta.xml` confirms acceptance to *The Twelfth International Conference on Learning Representations, ICLR 2024*).
* **Paper-Claimed URLs (Paper Claims Only — Unverified in Stage 1):**
  * **KoVAE Official Code URL (Section 5, p. 6, L311):** `https://github.com/azencot-group/KoVAE`
  * **Dataset Citations (Appendix E & Appendix G; no direct download URLs printed in paper):**
    * `Sines`, `Stocks`, `Energy`, `MuJoCo`: cited via TimeGAN (Yoon et al., 2019), GT-GAN (Jeon et al., 2022), UCI Appliances Energy Prediction (`Candanedo, 2017`, `misc_appliances_energy_prediction_374`), and MuJoCo (`Todorov et al., 2012`, DOI `10.1109/IROS.2012.6386109`).
    * `ERA5 2m Temperature` (Appendix G): Hersbach et al. (2020), *The ERA5 global reanalysis*, QJRMS 146(730):1999–2049.

---

### 1.2 Model & Paradigm Summaries

#### Part A — TimeVAE (`arXiv:2111.08095v3`)
* **Core Paradigm & Transported Object:**
  * Non-sequential-prior **Variational Auto-Encoder (VAE)** over fixed-length multivariate continuous time-series tensors $X \in \mathbb{R}^{N \times T \times D}$ (batch size $N$, length $T$, feature count $D$).
  * **Prior & Latent Space (§3.1, §3.3):** Static isotropic standard normal prior $p_\theta(z) = \mathcal{N}(0, I_m)$ over a single global sequence-level latent vector $z \in \mathbb{R}^m$ (not a temporal sequence of latent states).
  * **Mixed-Type Handling:** **Continuous-only.** All 4 evaluated datasets (`sines`, `stockv`, `energy`, `air`) are continuous real-valued multivariate series; no categorical, discrete, static-metadata, or missing-mask channels are modeled.
* **Backbone Architectures (§3.3–3.4, Figs. 1–3):**
  * **Encoder (shared by Base & Interpretable variants):** Input $X \in \mathbb{R}^{N \times T \times D}$ → stack of 1D Convolutional layers (`Conv1D`, ReLU) → `Flatten` → `Dense` → two parallel `Dense` heads outputting $(\mu, \sigma)$ for $q_\phi(z|x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ → reparameterized sample $z \in \mathbb{R}^m$. *(Note prose-vs-Fig. 1 discrepancy: prose describes a single $2m$-unit dense layer after `Flatten`, whereas Fig. 1 inserts an extra intermediate `Dense` layer before branching into two `Dense` heads.)*
  * **Base Decoder (empirically evaluated variant):** $z \in \mathbb{R}^m$ → `Dense` → `Reshape` to 3D → stack of `Conv1DTranspose` layers (ReLU) → `TimeDistributed(Dense)` → $\hat{X} \in \mathbb{R}^{N \times T \times D}$.
  * **Interpretable Decoder (architectural proposal only — NOT evaluated empirically in the paper):** Additive sum of toggleable parallel branches fed by $z$:
    1. *Trend Block (N-BEATS polynomial basis, Oreshkin et al., 2019):* $z$ → 2 `Dense` layers (Fig. 3) → `Reshape` to $\theta_{tr} \in \mathbb{R}^{N \times D \times P}$ → matrix multiply with polynomial time basis $R = [1, r, \dots, r^p]$ ($r = [0, 1, \dots, T-1]/T$) → `Transpose` axes (1, 2) → $V_{tr} \in \mathbb{R}^{N \times T \times D}$ (with $p=0$ giving level). *(Contains off-by-one dimension error $P$ vs. $P+1$; see Anomalies.)*
    2. *$S$ Seasonality Blocks:* For each seasonal pattern $j \in \{1,\dots,S\}$ with $m$ seasons of duration $d$, $z$ → 2 `Dense` layers → `Reshape` to $\theta_{sn}^j \in \mathbb{R}^{N \times D \times m}$ → indexed by deterministic season-index array $K$ via TensorFlow `tf.gather` → $V_{sn}^j \in \mathbb{R}^{N \times T \times D}$; summed as $V_{sn} = \sum_{j=1}^S V_{sn}^j$.
    3. *Optional Residual Base Decoder:* Base `Conv1DTranspose` decoder output added element-wise to $V_{tr} + V_{sn}$.
* **Training Objective (§3.2, §3.5):**
  * Weighted negative ELBO:
    $$L_{\theta,\phi} = -w_{\text{rec}}\,\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] + D_{\text{KL}}\!\left(q_\phi(z|x) \,\|\, p_\theta(z)\right),$$
    where reconstruction weight $w_{\text{rec}} \in [0.5, 3.5]$ across experiments (exact likelihood formula—MSE vs. Gaussian NLL—and per-dataset $w_{\text{rec}}$ values are not specified).
* **Conditioning Mechanism:** **Unconditional only.** Domain knowledge in Interpretable TimeVAE is injected structurally via fixed user-specified polynomial degree $P$ and seasonalities $(m_j, d_j)$, not via conditioning variables.
* **Length & Extrapolation Contract (§3.3, L173):** Fixed window length $T$; variable-length inputs are handled solely by **left-padding with zeros** at the beginning of sequences to reach $T$. No temporal extrapolation beyond $T$ is supported (Convolutional flatten/reshape dimensions are tied to fixed $T$).
* **Parameter Count & NFE:**
  * **Parameter count:** **Not reported in the paper.**
  * **NFE / Generation passes:** **1** non-autoregressive forward pass through the decoder from $z \sim \mathcal{N}(0, I_m)$ (no iterative denoising or recurrent unrolling).
* **Hyperparameters Omitted from TimeVAE Paper:** Sequence length $T$ for all 4 datasets, Conv1D / Conv1DTranspose layer counts, filter counts, kernel sizes, strides, latent dimension $m$, exact reconstruction weight $w_{\text{rec}}$ per dataset, exact reconstruction loss formula, optimizer, learning rate, batch size, number of training epochs, stopping criteria, and all random seeds.

#### Part B — KoVAE (`arXiv:2310.02619v2`)
* **Core Paradigm & Transported Object:**
  * **Sequential Dynamical VAE with a Linear Koopman Latent Prior** for **regular** ($x_{1:T} \in \mathbb{R}^{T \times d}$) and **irregularly-sampled** ($x_{t_1:t_N}$, $t_j \in [1,\dots,T]$) multivariate continuous time series.
  * **Transported Object:** Sequence of step-wise latent codes $z_{1:T} \in \mathbb{R}^{T \times k}$ governed by a batch-estimated finite-dimensional linear Koopman operator $A \in \mathbb{R}^{k \times k}$ ($z_t = A\bar{z}_{t-1}$) decoded into continuous physical trajectories $\tilde{x}_{1:T} \in [0, 1]^{T \times d}$ (via final `sigmoid` activation).
  * **Mixed-Type Handling:** **Continuous-only.** All benchmarked datasets (`Sines`, `Stocks`, `Energy`, `MuJoCo`, `Nonlinear Pendulum`, `ERA5 Temperature`) are continuous numeric multivariate series; irregular sampling handles missing time observations via continuous-time NCDE interpolation rather than mixed categorical/tabular schemas.
* **Backbone Architecture (§4.1–4.2, Fig. 1, App. B):**
  * **Irregular Embedding Module (Irregular setting only):** Neural Controlled Differential Equation (`NCDE`, Kidger et al., 2020): $h(t_{i+1}) = h(t_i) + \int_{t_i}^{t_{i+1}} f(h(t); \theta_f)\,dX(t)$ interpolating irregular observations $x_{t_1:t_N}$ onto a regular latent sequence $\tilde{x}_{1:T}$. Omitted in the regular setting.
  * **Sequential Posterior $q(z_{1:T} | x_{t_1:t_N})$ (Fig. 1A):** `GRU` + `BatchNorm (BN)` → $\tilde{z}_{1:T}$ → two parallel `Linear` layers emitting $\mu(\tilde{z}_t), \sigma^2(\tilde{z}_t)$ → reparameterization trick yielding $z_t \sim \mathcal{N}(\mu(\tilde{z}_t), \sigma^2(\tilde{z}_t))$.
  * **Decoder $p(x_{1:T} | z_{1:T})$ (Fig. 1A):** `GRU` → `Linear` → `Sigmoid`.
  * **Linear Koopman Sequential Prior $p(z_{1:T})$ (Fig. 1B, §4.2):**
    1. Starting from $\tilde{z}_0 = \vec{0}$, a prior `GRU` outputs $\tilde{z}_{1:T}$; two `Linear` layers produce $\mu(\tilde{z}_t), \sigma^2(\tilde{z}_t)$ and reparameterization yields $\bar{z}_{0:T}$ (with $\bar{z}_0 \sim \mathcal{N}(\mu(0;\theta), \sigma^2(0;\theta))$).
    2. **DMD-style Koopman Module:** Forms snapshot matrices $\bar{Z}_0 = [\bar{z}_0, \dots, \bar{z}_{T-1}]$ and $\bar{Z} = [\bar{z}_1, \dots, \bar{z}_T]$ and solves the least-squares linear system $A \bar{Z}_0 = \bar{Z}$ for operator $A \in \mathbb{R}^{k \times k}$.
    3. Advances the linear latent sequence via $z_t := A \bar{z}_{t-1}$.
* **Training Objective (§4.2–4.3, App. C–D):**
  * Penalized sequential ELBO (Eq. 6, L290):
    $$\mathcal{L} = \mathbb{E}_{z_{1:T} \sim q}[\log p(x_{t_1:t_N} | z_{1:T})] + \alpha\,\mathcal{L}_{\text{pred}}(z_{1:T}, \bar{z}_{1:T}) - \beta\,\mathrm{KL}\!\left[q(z_{1:T} | x_{t_1:t_N}) \,\|\, p(z_{1:T})\right],$$
    where in practice (Appendix C, L563):
    * Reconstruction term $\mathbb{E}[\log p(x|z)]$ is evaluated as **MSE** between $x_{1:T}$ and decoder output $\tilde{x}_{1:T}$.
    * Koopman linearity penalty $\mathcal{L}_{\text{pred}} = \mathbb{E}[\log p(z_{1:T} | \bar{z}_{1:T})]$ is evaluated as **MSE** between $z_{1:T} = A\bar{z}_{0:T-1}$ and $\bar{z}_{1:T}$.
    * KL regularization approximates $p(z_{1:T}) := \delta(z_{1:T} - A\bar{z}_{1:T})p(\bar{z}_{1:T}) \approx p(\bar{z}_{1:T})$ (setting $\delta(\cdot) \approx 1$; see Anomalies) and evaluates closed-form Gaussian KL against $p(\bar{z}_{1:T})$.
  * **Optional Spectral Physics Constraint (§4.3, §5.2, Eq. 7):** $\mathcal{L}_{\text{eig}} = \sum_{j=1}^r \bigl||\lambda_j| - c_j\bigr|^2$ penalizing moduli of selected eigenvalues $\lambda_j$ of $A$ toward known domain constants $c_j$ (e.g., $c_p = c_q = 1$ for the two dominant modes of the nonlinear pendulum; weight on $\mathcal{L}_{\text{eig}}$ not specified).
* **Conditioning Mechanisms:**
  1. *Unconditional* for all main regular/irregular benchmarks (`Sines`, `Stocks`, `Energy`, `MuJoCo`) and `Nonlinear Pendulum`.
  2. *Physics-Constrained Spectral Regularization* (§4.3, §5.2): constrains moduli of $A$'s eigenvalues during training (or inference).
  3. *Spatial Coordinate Conditioning* (Appendix G, L634): adds a simple MLP embedding geospatial coordinates $s$ and conditions prior and decoder via $p(z_{1:T}|s)\,p(x_{1:T}|z_{1:T}, s)$.
* **Length & Extrapolation Contract:** Regular benchmarks train and sample at a fixed horizon $T$; irregular benchmarks ingest variable-cardinality timestamped sequences $x_{t_1:t_N}$ via NCDE and output regular sequences of length $T$. No out-of-horizon temporal extrapolation beyond $T$ is evaluated.
* **Parameter Count & NFE:**
  * **Parameter count (Appendix I, Table 5, p. 22):** `Sines`: **`32,929`**; `Stocks`: **`33,410`**; `Energy`: **`230,860`**; `MuJoCo`: **`195,902`** (vs. GT-GAN `41,913`, `41,776`, `57,104`, `47,346`).
  * **NFE / Generation passes:** Single sequential pass through the prior GRU ($T$ recurrent steps) + DMD least-squares solve / linear map $A$ ($T$ matrix-vector steps) + single sequential pass through the decoder GRU ($T$ recurrent steps); no iterative diffusion/ODE reverse sampling (in the regular setting; irregular training invokes an ODE solver inside the encoder NCDE only).
* **Hyperparameters Omitted from KoVAE Paper:** Sequence length $T$ for all 4 core benchmarks (`Sines`, `Stocks`, `Energy`, `MuJoCo`), GRU hidden sizes and layer counts, latent dimension $k$ per core dataset (only $\kappa = 4$ for pendulum is stated), NCDE interpolation scheme & vector-field MLP architecture & ODE solver tolerances, optimizer, learning rate, batch size, training epochs, chosen $(\alpha, \beta)$ per dataset (except best regular Stocks pair $\alpha = 9\times 10^{-3}, \beta = 9\times 10^{-4}$ in Fig. 14 caption), $\mathcal{L}_{\text{eig}}$ loss weight, spatial conditioning MLP dimensions (App. G), evaluator hyperparameters/replicate counts, and all random seeds.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (13 Tables Total: 3 TimeVAE + 10 KoVAE — 204 Data Rows Extracted Verbatim)

All 13 compiled tables across both papers (main text + appendices) have been extracted verbatim from `tex_src/main.tex` into RFC-4180 CSVs under `tables_paper/` and verified programmatically via `python3 -B` + `csv.reader`:

##### Part A — TimeVAE Tables (3 Tables, 49 Data Rows)

| Table # | CSV File | PDF Page | LaTeX Label | Rows | Contents & Highlight Audit |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/timevae_table_1.csv`](tables_paper/timevae_table_1.csv) | p. 7 | `table:disc` | 20 | Discriminative scores (`accuracy - 0.5`, $\downarrow$, `mean +/- SD`) for 4 models × 5 `% train` (`100, 20, 10, 5, 2`) × 4 datasets (`air, energy, sine, stockv`). Preserves 2 `N/A` cells (`TimeGAN`, `RCGAN` at `stockv 2%`). **Bold anomaly:** at `stockv 2%`, `TimeVAE` (`0.300 +/- 0.147`) and `T-Forcing` (`0.300 +/- 0.316`) tie in mean, but only `TimeVAE` is bolded. |
| **Table 2** | [`tables_paper/timevae_table_2.csv`](tables_paper/timevae_table_2.csv) | p. 9 | `table:pred` | 25 | Predictive scores (next-step MAE, $\downarrow$, `mean +/- SD`) for `Original` + 4 models × 5 `% train` × 4 datasets. Preserves 2 `N/A` cells. Bold highlights among non-Original models are all mathematically exact minima. |
| **Table 3** | [`tables_paper/timevae_table_3.csv`](tables_paper/timevae_table_3.csv) | p. 9 | `table:times` | 4 | Training wall-clock times (seconds, $\downarrow$) at `100%` data for 4 models × 4 datasets on claimed AWS `ml.g4dn.xlarge` (`4 vCPU, 1 V100 GPU, 16 GB RAM`). No cells bolded. |

##### Part B — KoVAE Tables (10 Tables, 155 Data Rows)

| Table # | CSV File | PDF Page | LaTeX Label | Rows | Contents & Highlight Audit |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/kovae_table_1.csv`](tables_paper/kovae_table_1.csv) | p. 6 | `tab:regular_discriminative` | 12 | Regular TS discriminative score (`\|0.5 - acc\|`, $\downarrow$, means only) for 11 models + `RI` ($\uparrow$) row × 4 datasets (`Sines, Stocks, Energy, MuJoCo`). `KoVAE` shaded+bold on all 4 datasets (`0.005, 0.009, 0.143, 0.076`; RI `54.54%, 75.00%, 35.29%, 66.07%`) — mathematically correct. |
| **Table 2** | [`tables_paper/kovae_table_2.csv`](tables_paper/kovae_table_2.csv) | p. 6 | `tab:regular_predictive` | 12 | Regular TS predictive score (MAE, $\downarrow$, means only) for 11 models + `Original` row × 4 datasets. **Bold/tie anomalies:** On `Sines`, `TimeGAN` (`0.093`) ties `KoVAE` & `TimeVAE` (`0.093`) but is unbolded; on `Stocks`, `TimeVAE` (`0.037`) ties `KoVAE` (`0.037`) but is unbolded. |
| **Table 3** | [`tables_paper/kovae_table_3.csv`](tables_paper/kovae_table_3.csv) | p. 7 | `tab:irregular` | 25 | Irregular TS (`30%, 50%, 70%` dropped), means only: 12 Discriminative rows + 13 Predictive rows (incl. `Original`) × 12 `(rate, dataset)` columns. Shaded+bold highlights are all mathematically exact minima (`KoVAE` wins 22/24 cells; `GT-GAN` wins `Energy 70%` Disc `0.325` and `Stocks 50%` Pred `0.018`). |
| **Table 4** | [`tables_paper/kovae_table_4.csv`](tables_paper/kovae_table_4.csv) | p. 9 | `tab:ablation` | 3 | Discriminative ablation (`KoVAE`, `α=0`, `α=0, no GRU`) across `regular`, `30%`, `50%` × 4 datasets. Preserves `-` verbatim for `α=0, no GRU` on regular. All shaded+bold highlights mathematically correct (`KoVAE` wins 11/12; `α=0` wins `MuJoCo 50%` at `0.108` vs `0.117`). |
| **Table 5** | [`tables_paper/kovae_table_5.csv`](tables_paper/kovae_table_5.csv) | p. 22 (App. I) | `tab:computational_res` | 4 | `# Parameters` & `Wall Clock Time` ($\downarrow$) for `KoVAE (Ours)` vs. `GT-GAN` on RTX 3090 across 4 datasets. Header typo `Copm.` for `Comp.`; highlights mathematically exact. |
| **Table 6** | [`tables_paper/kovae_table_6.csv`](tables_paper/kovae_table_6.csv) | p. 24 (App. I) | `tab:regular_discriminative_app` | 12 | Extended Table 1 with `mean ± SD` + `RI` row. Means match Table 1 100% (48/48 cells), but row order swaps `TimeGAN` and `TimeVAE` relative to Table 1. |
| **Table 7** | [`tables_paper/kovae_table_7.csv`](tables_paper/kovae_table_7.csv) | p. 24 (App. I) | `tab:regular_predictive_app` | 12 | Extended Table 2 with `mean ± SD` + `Original` (missing SDs). Means match Table 2 100% (48/48 cells). Same 2 tie-highlighting omissions (`TimeGAN` Sines `.093±.019`; `TimeVAE` Stocks `.037±.033`, where `.033` appears copy-pasted from Table 6). |
| **Table 8** | [`tables_paper/kovae_table_8.csv`](tables_paper/kovae_table_8.csv) | p. 25 (App. I) | `tab:irregular30` | 25 | Extended Table 3 (`30%` dropped) with `mean ± SD`. Means match Table 3 100% (100/100 cells). **Label typos:** Row 1 prints **`VKAE (Ours)`** instead of `KoVAE (Ours)`; bottom row prints **`Original**`** with undefined `**`. |
| **Table 9** | [`tables_paper/kovae_table_9.csv`](tables_paper/kovae_table_9.csv) | p. 25 (App. I) | `tab:irregular50` | 25 | Extended Table 3 (`50%` dropped) with `mean ± SD`. Means match Table 3 100% (100/100 cells). Highlights mathematically exact. |
| **Table 10** | [`tables_paper/kovae_table_10.csv`](tables_paper/kovae_table_10.csv) | p. 26 (App. I) | `tab:irregular70` | 25 | Extended Table 3 (`70%` dropped) with `mean ± SD`. Means match Table 3 100% (100/100 cells). **Bold anomaly:** `KoVAE (Ours)` Discriminative `Energy` (`.392±.004`) is erroneously bolded (`Bold_Only_Columns`) despite losing to both `GT-GAN` (`.325±.047`, shaded+bold) and `T-Forcing-D` (`.336±.032`). |

#### Compiled Figures (21 Compiled Figures Total: 4 TimeVAE + 17 KoVAE)
Full per-figure extractions separating Text/Caption Claims vs. Plot-Read Observations are documented in [`figures_paper.md`](figures_paper.md):
* **Part A — TimeVAE (4 compiled figures using 7 PNG files + 5 uncompiled PNGs):**
  * Schematics (3): Fig. 1 (p. 4, Base TimeVAE), Fig. 2 (p. 5, Interpretable TimeVAE), Fig. 3 (p. 5, Trend & Seasonality blocks).
  * Empirical (1): Fig. 4 (p. 8, 80-panel 2D t-SNE grid across 4 models × 5 training percentages × 4 datasets).
* **Part B — KoVAE (16 numbered figures + 1 unnumbered wrapfigure inset using 17 PDF files + 10 uncompiled files):**
  * Schematics (2): Fig. 1 (p. 4, posterior & Koopman prior), Unnumbered Inset (p. 5, nonlinear vs. linear prior).
  * Qualitative t-SNE & KDE PDFs (4): Fig. 2 (p. 7, Irregular 50%), Fig. 11 (p. 22, Regular), Fig. 12 (p. 23, Irregular 30%), Fig. 13 (p. 23, Irregular 70%).
  * Spectral Analysis & Physics-Constrained Pendulum (3): Fig. 3 (p. 8, pendulum spectra), Fig. 4 (p. 9, pendulum t-SNE & PDF), Fig. 5 (p. 17, regular 4-dataset spectra).
  * Conditional ERA5 Weather Case Study (5): Fig. 6 (p. 18, CA mean map), Fig. 7 (p. 19, "Central America"/Central US mean map), Fig. 8 (p. 19, max/min maps), Fig. 9 (p. 20, 10 CA traces), Fig. 10 (p. 21, 10 Central US traces).
  * Sensitivity & Reconstructions (3): Fig. 14 (p. 24, $(\alpha, \beta)$ heatmap on Stocks), Fig. 15 (p. 26, regular reconstructions), Fig. 16 (p. 27, irregular 50% reconstructions).

---

### 1.4 Claimed Experimental Pipelines, Split Topologies & Evaluation Protocols

#### Part A — TimeVAE (`arXiv:2111.08095v3`)

##### Datasets (§4.1, p. 6)
| Dataset | Paper Description & Source | Reported Sample Count ($N$) | Features ($D$) | Sequence Length ($T$) | Generative / Raw Spec |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`sines`** | Synthetic multivariate sine waves | `10,000` | `5` | *Not reported* | $x_i(t) = a\sin(2\pi\eta t + \theta)$, $\eta \sim U[0.1, 0.15]$, $\theta \sim U[0, 2\pi]$, $a \sim U[1.0, 3.0]$ *(prose claims correlated features without specifying correlation formula)* |
| **`stockv`** | Daily values of an **unnamed** stock from Yahoo Finance (claimed *"10 years"*) | `3,919` | `6` | *Not reported* | 6-dim daily stock attributes *(3,919 trading days ≈ 15.5 years, contradicting "10 years")* |
| **`energy`** | UCI Appliances Energy Prediction (commented-out TeX fn. points to TimeGAN GitHub `data/`) | `19,711` | `28` | *Not reported* | Continuous appliance energy sensor measurements *(Note: raw UCI CSV has 19,735 rows; $19,735 - 24 = 19,711$ strongly implies $T=24$ sliding windows, though $T$ is never stated in text)* |
| **`air`** | UCI Air Quality (commented-out TeX fn. points to UCI repo) | `9,333` | `15` | *Not reported* | Hourly-averaged air quality sensor responses *(raw UCI has 9,357 rows; $9,357 - 24 = 9,333$ again implies $T=24$ windows; handling of UCI `-200` missing sentinels is unspecified)* |

##### Preprocessing, Scaling & Baselines (§4.2, p. 6)
* **Preprocessing / Scaling for TimeVAE:** **Not stated in the paper** (for `T-Forcing`, §4.2 L243 mentions `[0, 1]` min-max scaled outputs following TimeGAN's supplementary description; scaling of TimeVAE inputs/outputs and handling of missing values in UCI `air` are omitted).
* **Baselines Compared (3 baselines; `C-RNN-GAN` explicitly excluded in fn. 2 due to inability to reproduce Yoon et al. 2019 & severe instability):**
  * `TimeGAN`: Official repo (`jsyoon0823/TimeGAN`) applied directly.
  * `RCGAN`: Official repo (`ratschlab/RGAN`) adjusted for dataset dimension and sample size.
  * `T-Forcing`: Re-implemented by authors (3-layer GRU, hidden dim $4D$, `tanh` hidden activation, `sigmoid` output, `[0, 1]` min-max scaled outputs, $\lambda=1, \eta=10$).

##### Split Topology & Authors' Exact Motivation (TimeVAE)
* **Split Classification:** **`NO_HOLDOUT_POPULATION` (with Suffix-Truncation Data-Volume Sweep: Last $p\% \in \{100\%, 20\%, 10\%, 5\%, 2\%\}$)**.
* **Exact Split Construction (§4.3–4.4, pp. 7–9):**
  * For each threshold $p \in \{100\%, 20\%, 10\%, 5\%, 2\%\}$, each generative model is trained on the **last $p\%$** of the dataset (no generator-level train/test holdout).
  * Each trained generator synthesizes a synthetic set of size **equal to that $p\%$ subset**.
  * Post-hoc **discriminative** model trains on real ($p\%$) vs. synthetic ($p\%$) and evaluates `accuracy - 0.5` on a held-out split inside the discriminator (split ratio unspecified, inherited from `TimeGAN` repo).
  * Post-hoc **predictive** model (claimed 2-layer LSTM) trains on the synthetic data ($p\%$) and evaluates next-step MAE on the **original** dataset (Tables 2's shrinking `Original` Energy MAE from `0.229` at 100% down to `0.106` at 2% confirms evaluation is performed on the same truncated $p\%$ real slice, not a fixed 100% or held-out test set!).
* **Authors' Exact Motivation for This Split:**
  * *Limited-history / cold-start real-world data availability (§1, L94):* *"in many real-world cases involving time-series data, the amount of available data can be limited in terms of number of samples, or in length of history. Examples include stock market predictions involving companies soon after initial public offering or predicting a retail organization's staffing needs in newly opened locations. Such situations require a data generation method that functions well despite low volume of data."*
  * *Experimental procedure (§4.4, L351):* *"For each data set mentioned in subsection 4.1, we use 100%, 20%, 10%, 5%, and 2% as training data for each methodology. For example, we consider how well RCGAN performs when only trained on the last 20% of the air data set. The synthetic data generated by these trained models is then used to train the post-hoc sequence models to obtain discrimination and prediction scores... The amount of data generated for training the post-hoc sequence models is equivalent to the percentage of original training data used to train the generators."*

##### Evaluation Protocol, Hardware & Replicates (TimeVAE)
* **Metrics (§4.3, p. 7):**
  1. *2D t-SNE visualization* with flattened temporal dimension (Fig. 4).
  2. *Discriminative Score:* `(accuracy - 0.5)` ($\downarrow$, missing absolute value in prose) on held-out discriminator split using `jsyoon0823/TimeGAN` code.
  3. *Predictive Score:* Post-hoc next-step predictor claimed as a **2-layer LSTM** (despite claiming direct use of `jsyoon0823/TimeGAN` metric code, which uses a 2-layer GRU in TimeGAN) trained on synthetic data and evaluated by MAE ($\downarrow$) on original data.
* **Hardware & Compute (Table 3, p. 9):** Claimed AWS `ml.g4dn.xlarge` (`4 vCPU, 1 V100 GPU, 16 GB memory` — hardware spec mismatch, see Anomalies). Training times at 100% data: `TimeVAE` (`95–1,661 s`) is ~2×–32× faster than `TimeGAN` (`3,035–3,619 s`) and ~14×–21× faster than `RCGAN` (`1,443–23,806 s`), slower than deterministic `T-Forcing` (`109–135 s`).
* **Replicates & Seeds:** Tables 1–2 report `mean +/- uncertainty`, and §5 L362 casually calls the interval a *"confidence interval"*, but **neither the number of runs/replicates nor whether `+/-` is SD vs. CI nor any random seeds** are disclosed.

---

#### Part B — KoVAE (`arXiv:2310.02619v2`, ICLR 2024)

##### Datasets (§5.1–5.2, App. E, App. G)
| Dataset / Task | Paper Citation & Description | Samples ($N$) | Channels ($d$) | Seq. Length ($T$) | Regimes Evaluated |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`Sines`** | Synthetic periodic waves: $x_t^i(j) = \sin(2\pi\eta t + \theta)$, $\eta \sim \mathcal{U}[0, 1]$, $\theta \sim \mathcal{U}[-\pi, \pi]$ (following Yoon et al. 2019; Jeon et al. 2022) | *Not reported* | `5` | *Not reported* | Regular; Irregular `30%, 50%, 70%` dropped |
| **`Stocks`** | Daily historical Google stock data (`2004–2019`: High, Low, Open, Close, Adj Close, Volume) | *Not reported* | `6` | *Not reported* | Regular; Irregular `30%, 50%, 70%` dropped; $(\alpha,\beta)$ grid search |
| **`Energy`** | UCI Appliances Energy Prediction (`Candanedo, 2017`) | *Not reported* | `28` | *Not reported* | Regular; Irregular `30%, 50%, 70%` dropped |
| **`MuJoCo`** | Simulated multi-joint contact physics (`Todorov et al., 2012`) | *Not reported* | `14` | *Not reported* | Regular; Irregular `30%, 50%, 70%` dropped |
| **`Nonlinear Pendulum`** | ODE $\ddot{\theta} + (g/l)\sin\theta = 0$ ($l=1, g=9.8$), $\theta^j(0) \sim \mathcal{U}(0.5, 2.7)$, $t \in [0, 17]$, $\Delta t = 0.1$, noisy observations $\bar{x}_t = x_t + 0.08\rho$, $\rho \sim \mathcal{N}(0, 1)$ | *Not reported* | `2` | `170` | Physics-constrained generation ($\kappa = 4$, $\|\lambda_p\|=\|\lambda_q\|=1$) |
| **`ERA5 2m Temperature`** (App. G) | Reanalysis 2-meter temperature (`Hersbach et al., 2020`) on two $80 \times 80$ grids ("California" & "Central America" [actually Central US]), 4-month span | `6,400` per region (`80×80`) | `1` (+ 2D spatial coord $s$) | `120` | Coordinate-conditioned spatial generation (`80% / 20%` split) |

##### Preprocessing, Scaling & Baselines (§4.1, §5.1, App. E)
* **Preprocessing / Scaling:** Never explicitly stated in prose! Decoder ends in a `sigmoid` layer (§4.1, Fig. 1), and KDE PDF plots (Figs. 2, 4, 11–13) span `[0, 1]`, implying `[0, 1]` MinMax scaling across all 4 core benchmarks and the nonlinear pendulum. For irregular data, $30\%, 50\%$, and $70\%$ of observations are randomly omitted following GT-GAN (Jeon et al., 2022), then interpolated via continuous-time NCDE inside KoVAE's encoder (interpolation method—linear vs. cubic Hermite—not specified).
* **Baselines Compared:**
  * *Regular (10 baselines):* `GT-GAN`, `TimeVAE`, `TimeGAN`, `CR-VAE`, `RCGAN`, `C-RNN-GAN`, `T-Forcing`, `P-Forcing`, `WaveNet`, `WaveGAN`.
  * *Irregular `30%, 50%, 70%` (11 baselines):* `GT-GAN`, plus `-Δt` (time-gap input) and `-D` (exponential decay GRU-D) variants of `TimeGAN`, `RCGAN`, `C-RNN-GAN`, `T-Forcing`, `P-Forcing` (following Jeon et al., 2022; neither `TimeVAE` nor `CR-VAE` is evaluated in the irregular setting).
  * *Ablations (Table 4):* `KoVAE` vs. `α=0` (no Koopman predictive penalty) vs. `α=0, no GRU` (regular setting left `-`, only 30%/50% irregular reported).

##### Split Topologies & Authors' Exact Motivations (KoVAE)
1. **Core Regular & Irregular Benchmarks (`Sines`, `Stocks`, `Energy`, `MuJoCo`) + `Nonlinear Pendulum`:**
   * **Split Classification:** **`NO_HOLDOUT_POPULATION`** (full regular dataset or randomly observation-dropped 30%/50%/70% dataset trains the generative model; held-out split exists only inside the post-hoc discriminative classifier; predictive evaluator follows TSTR evaluated on the real data).
   * **Authors' Exact Motivation (§5.1, L378–381):**
     * *Following TimeGAN / GT-GAN standard evaluation:* *"Yoon et al. (2019) suggested two tasks for evaluating generative time series models: the discriminative task and the predictive task. In the discriminative test, we measure the similarity between real and artificial samples. First, we generate a collection of artificial samples $\{y_{1:T}^j\}_{j=1}^N$ and we label them as 'fake'. Second, we train a classifier to discriminate between the fake and the real dataset $\{x_{1:T}^j\}_{j=1}^N$. Finally, we report the value $|\frac{1}{2} - \text{acc}|$, where $\text{acc}$ is the accuracy of the discriminator on a held-out set... The predictive task is based on the 'train on synthetic, test on real' protocol. We train a predictor on the generated artificial samples. Then, the predictor is evaluated on the real data."*
     * *Irregular missingness protocol:* *"We consider the discriminative and predictive tasks in two evaluation cases: regular, where we use the entire dataset; and irregular, where we omit a portion of the dataset. Specifically, in the irregular setting, we follow Jeon et al. (2022), and we randomly omit 30%, 50%, and 70% of the observations."*
2. **Conditional ERA5 Weather Benchmark (Appendix G):**
   * **Split Classification:** **`ENTITY_HOLDOUT` (80% / 20% Spatial Grid-Cell Holdout over a Shared 4-Month Window)** (`5,120` train / `1,280` test spatial grid points per region, all sharing the exact same 120-step 4-month temporal window).
   * **Authors' Exact Motivation (App. G, L633–637):** *"due to the limited availability of weather stations, scientists are faced with the challenge of the inherent sparsity of observational weather data, especially in specific geographical areas of interest. Generative models can produce synthetic weather data to supplement sparse or incomplete observational datasets... Our objective is to generate the temperature data at any location within a specific region of interest. Hence, the proposed KoVAE model here is conditioned on the geospatial coordinates of the specific region... Both of these regions include a grid of $80\times 80$, which means we have 6400 time series samples in total... We select 4-month observation data within the specific area for training and evaluating our VAE model. It contains 120 time steps for each time series sample. We split the train and test sets with a ratio of 80% and 20%."*

##### Evaluation Protocol, Hardware & Replicates (KoVAE)
* **Quantitative Metrics (§5.1, App. H–I):**
  1. *Discriminative Score:* $|\frac{1}{2} - \text{acc}|$ ($\downarrow$) on a held-out discriminator split (classifier architecture, train/test split ratio, and training epochs not specified in KoVAE prose).
  2. *Predictive Score:* Post-hoc TSTR next-step MAE ($\downarrow$) evaluated on real data (predictor architecture not specified; **see Anomaly B.1** regarding the 5.5× jump in `Original` MAE between regular and irregular tables!).
  3. *Relative Improvement (RI):* Defined in §5.1 as $|s_2 - s_1| / s_2$ ($\uparrow$) relative to the second-best baseline.
  4. *Computational Cost (App. I, Table 5):* Parameter count and wall-clock training time on **NVIDIA RTX 3090** (`CentOS Linux 7 (Core)`, `Python 3.9.16`): KoVAE trains in `2h 49m` (`Sines`, `Stocks`), `5h 16m` (`Energy`), `3h 46m` (`MuJoCo`) vs. GT-GAN `10h 12m` – `13h 12m`.
* **Qualitative Metrics:** 2D t-SNE projections, 1D KDE PDF overlays (vs. GT-GAN), Koopman eigenvalue spectra in $\mathbb{C}$, 5-channel reconstructions (regular & 50% irregular), and spatial mean/max/min maps + 10-location temperature traces (ERA5).
* **Replicates & Seeds:** Appendix Tables 6–10 report `mean ± SD`, but **neither the number of training/evaluation runs behind the SDs nor any random seeds** are reported anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Strictly from Paper Sources)

##### Part A — TimeVAE Anomalies (`arXiv:2111.08095v3`)
1. **Interpretable TimeVAE Is Never Empirically Evaluated:** Despite framing interpretable trend/seasonality decomposition as a headline contribution (Abstract, §1, §3.4, Figs. 2–3), **zero experiments** test Interpretable TimeVAE; §6 Conclusions explicitly admits only `Base TimeVAE` was evaluated and defers testing temporal constructs to future work.
2. **Paradoxical `Original` Predictive Improvement Under 50× Smaller Data (`energy`: `0.229 → 0.106`):** In Table 2, as `% train` drops from `100% → 20% → 10% → 5% → 2%`, `Original` next-step MAE on `energy` improves monotonically from `0.229` to `0.187`, `0.162`, `0.144`, **`0.106`** (and `air` discriminative scores drop from `0.381 → 0.154`). Because §4.4 slices the **last $p\%$** of the series and evaluates on that narrower, locally stationary tail segment rather than a fixed held-out test set, smaller $p\%$ becomes an artificially easier forecasting/discrimination task.
3. **Severe Energy Discriminative Collapse (`0.498 ± 0.006`) vs. Strong Visual Overlap Claim:** Every model in Table 1 scores `0.492–0.500` on `energy` (near-100% classifier separation), contradicting §5's visual claim from Fig. 4 that TimeVAE achieves heavy overlap on all datasets (visual inspection of Fig. 4 confirms TimeVAE collapses onto a narrow denoised 1D core inside the wide real cloud on `energy` and `stockv`, and separates into two clusters on `stockv | p = 2`).
4. **Boldface Tie Omission in Table 1 (`stockv`, `2%`):** `TimeVAE` (`0.300 +/- 0.147`) and `T-Forcing` (`0.300 +/- 0.316`) tie in mean, yet only `TimeVAE` is bolded without any stated tie-breaker rule. Also §5 prose (L359) omits `energy` from TimeVAE's 100% wins even though `0.498` is bolded in Table 1.
5. **Hardware Specification Mismatch in Table 3 Caption:** Table 3 caption specifies `ml.g4dn.xlarge AWS instance with 4 vCPU, 1 V100 GPU, and 16 GB of memory` (and §2 L116 mentions a `V100 GPU`), whereas AWS `ml.g4dn.xlarge` is equipped with an **NVIDIA T4 GPU**, not a V100 (`ml.p3.*` instances carry V100s with $\ge 8$ vCPU / 61 GB RAM).
6. **Math, Notation & Attribution Errors in Sections 2–4:**
   * §3.1 (L143): Claims *"The computation of **$p_\theta(z)$** is very expensive and, quite commonly, intractable"* (error: the prior $p_\theta(z) = \mathcal{N}(0, I)$ is closed-form; the intractable integral is the marginal likelihood $p_\theta(x)$ / posterior $p_\theta(z|x)$).
   * §3.4 (L189): Writes *"$T$ be the number of time steps (**i.e. number of epochs**)"*.
   * §3.4 (L199–203): Off-by-one basis dimension error — defines polynomial degrees $p = 0, 1, \dots, P$ inclusive (which has **$P+1$** terms) while declaring $\theta_{tr}$ of shape $N \times D \times P$ and $R = [1, r, \dots, r^p]$ of shape $P \times T$.
   * §3.3 vs. §3.4: Symbol collisions ($m$ = latent dimension in §3.3 and season count in §3.4; $N$ = dataset size in §3.1 and batch size in §3.3–3.4).
   * §4.1 (L232–233): `sines` prose claims *"each feature is correlated with others"* while printing independent per-feature uniform draws with no correlation mechanism; `stockv` reports `3,919` daily samples (~15.5 trading years) while calling it *"10 years"* and omitting the stock ticker and date span.
   * §4.3 (L252–254): Defines discriminative score as `(accuracy - 0.5)` without absolute value; claims the post-hoc predictor is a **2-layer LSTM** while simultaneously claiming direct use of `jsyoon0823/TimeGAN` metric code (which uses a GRU in TimeGAN).
   * §2 (L114): Cites Esteban et al. (2017) as *"Hyland et all"*.
7. **Prose-vs-Diagram Mismatches (Figs. 1 & 3) & LaTeX Case Bug (Fig. 4):** Fig. 1 includes an intermediate `Dense` layer before two parallel `Dense` $(\mu, \sigma)$ heads (prose says one $2m$-neuron dense layer); Fig. 3 depicts two sequential `Dense` layers inside each Trend/Seasonality block (omitted in prose); `main.tex` L263 includes `images/Tforcing_tsne_results.png` while the archive file is `TForcing_tsne_results.png`.
8. **Severe Reproducibility Underspecification:** Window length $T$, Conv1D layer/filter/kernel specs, latent dim $m$, per-dataset reconstruction weight $w_{\text{rec}}$, optimizer/LR/batch size/epochs, dataset scaling/imputation rules, replicate count (SD vs. CI), and all random seeds are completely omitted.

##### Part B — KoVAE Anomalies (`arXiv:2310.02619v2`)
1. **Unexplained 5.5× Discrepancy Between Regular and Irregular `Original` Predictive MAE:**
   * In Regular Tables 2 & 7, `Original` predictive MAE is `Sines = 0.094`, `Stocks = 0.036`, **`Energy = 0.250`**, `MuJoCo = 0.031`.
   * In Irregular Tables 3, 8, 9, 10 (`30%`, `50%`, `70%`), `Original` predictive MAE is `Sines = 0.071 ± 0.004`, `Stocks = 0.011 ± 0.002`, **`Energy = 0.045 ± 0.001`** (5.5× lower!), `MuJoCo = 0.041 ± 0.002` (identical across all 3 drop rates). KoVAE never discloses that the regular and irregular predictive evaluators compute fundamentally different forecasting targets/architectures (inherited from TimeGAN vs. GT-GAN), making raw predictive scores non-comparable between Table 2 and Table 3!
2. **Algebraic Sign Inversion & Reversed Inequality in Appendix D "Variational Penalized ELBO" Proof (L586–605):**
   * Rearranging Eq. (L587–589) from $\mathrm{KL}[q\|p(z|x)] = \log p(x) + \mathrm{KL}[q\|p(z)] - \mathbb{E}_q[\log p(x|z)]$ yields $\log p(x) - \mathrm{KL}[q\|p(z|x)] = \mathbb{E}_q[\log p(x|z)] - \mathrm{KL}[q\|p(z)]$. Instead, L594–596 flips BOTH RHS signs to write $-\mathbb{E}_q[\log p(x|z)] + \mathrm{KL}[q\|p(z)]$ (the negative ELBO!), and L602–604 then writes $\log p(x) + \mathcal{L}_{\text{pred}} \le -\mathbb{E}_q[\log p(x|z)] + \mathrm{KL}[q\|p(z)] + \mathcal{L}_{\text{pred}}$, which is false whenever $\log p(x) > -\mathrm{ELBO}$ (they dropped a minus sign on $\log p(x)$ when attempting an upper bound on $-\log p(x)$). Furthermore, adding the identical $+\mathcal{L}_{\text{pred}}$ term to both sides cancels tautologically and proves nothing about the Koopman penalty.
3. **Invalid Dirac-Delta Density Approximation in Appendix C (L563):** Writes $p(z_{1:T}) := \delta(z_{1:T} - A\bar{z}_{1:T})p(\bar{z}_{1:T})$ (also indexing slip $\bar{z}_{1:T}$ instead of $\bar{z}_{0:T-1}$) and then *"approximate[s] $\delta(z_{1:T} - A\bar{z}_{1:T})$ by $1$, leading to $p(z_{1:T}) \approx p(\bar{z}_{1:T})$"*. While mathematically invalid as a density approximation, it transparently documents that the KL loss is computed against the pre-Koopman GRU prior $p(\bar{z}_{1:T})$. (Appendix A L540 also misspells *Leibler* as *Liebler* and writes $q(z)$ for $q(z|x)$.)
4. **Log-Scale Y-Axis Plotting Bug on `Energy` t-SNE in All Three Irregular Figures (Figs. 2, 12, 13):** `Energy 30%`, `50%`, and `70%` plot 2D t-SNE y-coordinates on a log scale (`10^-6` or `10^-4` to `10^0`), silently clipping all $y \le 0$ points (unlike linear `[-3, 3]` in Regular Fig. 11).
5. **Boldface / Highlighting, Naming & Suspected Copy-Paste Errors Across Tables 2, 5, 6, 7, 8, 10:**
   * *Table 2 & Table 7:* Tie-highlighting omissions on `Sines` (`TimeGAN = 0.093` unbolded alongside bolded `KoVAE`, `TimeVAE = 0.093`) and `Stocks` (`TimeVAE = 0.037` unbolded alongside bolded `KoVAE = 0.037`). Moreover, `TimeVAE`'s predictive SD on `Stocks` in Table 7 is **`.033`** (`.037±.033`), 33× larger than every other model's `.000–.001` and **identical** to `TimeVAE`'s *discriminative* SD on `Stocks` in Table 6 (`.036±.033`) — strongly suggesting a copy-paste error!
   * *Table 8 (App. I, p. 25):* Prints leftover draft model name **`VKAE (Ours)`** in Row 1 (matching `\label{eq:vkae_loss}` in L288) and undefined **`Original**`** in the bottom row.
   * *Table 10 (App. I, p. 26):* Erroneously bolds `KoVAE (Ours)` on `Energy 70%` Discriminative (`.392±.004`) even though `GT-GAN` (`.325±.047`) and `T-Forcing-D` (`.336±.032`) both outperform it (Main Table 3 does not bold `0.392`).
   * *Table 6 vs. Table 1:* Swaps `TimeGAN` and `TimeVAE` row ordering; *Table 7:* omits SDs on `Original`; *Table 5:* misspells `Comp.` as `Copm.` and duplicates `\bottomrule`.
6. **Relative Improvement (RI) Formula vs. 70% Irregular Arithmetic (§5.1, L381):** Defines $\mathrm{RI} = |s_2 - s_1|/s_2$, yet reports `43%` average RI at `70%` where KoVAE loses on `Energy` (`0.392` vs. GT-GAN `0.325`). Exact signed $(s_2 - s_1)/s_2$ yields `42.20%` (`-20.62%` on Energy); literal absolute value gives `52.51%`; `43%` (`43.09%`) is only obtained by normalizing the negative Energy gap by KoVAE's own score `0.392` (`-17.09%`).
7. **Nonlinear Pendulum Equation Contradiction & Purely Real Constrained Spectrum (§5.2, Eq. 8, Fig. 3):**
   * Eq. (8) specifies static equilibrium initial conditions $\theta(0) = 0, \dot{\theta}(0) = 0$, contradicted in the next sentence ($\theta^j(0) \sim \mathcal{U}(0.5, 2.7)$); $t = [0, 17]$ at $\Delta t = 0.1$ gives 171 points vs. stated $T = 170$; latent dim switches symbol from $k$ to $\kappa = 4$; $N$ and `[0, 1]` scaling (visible in Fig. 4D) are unstated.
   * In Fig. 3 (right), constrained Koopman eigenvalues sit strictly on the positive real axis (`~0.91`, `~0.99`, $\operatorname{Im}(\lambda) = 0$) rather than a complex conjugate oscillatory pair expected for a periodic pendulum.
8. **Weather Case Study Geographic Misnomer, Unmentioned Main-Text Conclusion & Spatial-Interpolation Split (Section 6, App. G, Figs. 6–10):**
   * Section 6 (Conclusion, p. 10) claims climate-dataset results that are **never mentioned in Sections 1–5** (confined strictly to Appendix G).
   * Appendix G calls the second US region **"Central America"**, while Fig. 7's map depicts the **Central United States / Midwest & Mississippi Valley** (and Fig. 6 includes AZ, NM, and NW Mexico with unmentioned ocean masking).
   * Figs. 6–8 lack colorbars/units; Figs. 9–10 omit Kelvin units and leave the shaded pink uncertainty bands undefined; the 80%/20% spatial split over a single 4-month period evaluates synchronized spatial interpolation rather than prospective forecasting or unconditional climate synthesis.
9. **Hyperparameter Heatmap Caption Claim vs. True Second-Best Model (Fig. 14, App. J):** Fig. 14 caption claims *"most of the values in the figure present better performance than the second-best method"* on Regular Stocks, whereas visually `< 0.036` (`TimeVAE`, actual 2nd-best in Table 1) covers only ~25–30% of the grid while `< 0.077` (`GT-GAN`, 3rd-best) covers ~55–65%. Also Appendix J L945 prints `0.00 05` with an internal space.
10. **Severe Reproducibility Underspecification:** Core sequence length $T$, sample counts $N$, scaling rules, GRU hidden sizes/layers, latent dimensions $k$, NCDE architecture/interpolation/solver, optimizer/LR/batch size/epochs, per-dataset $(\alpha, \beta)$ and $\mathcal{L}_{\text{eig}}$ weights, evaluator architectures/replicates, and all random seeds are omitted from the paper.

##### Cross-Paper Comparative Flag (`TimeVAE` in Desai et al. vs. `TimeVAE` in KoVAE)
* KoVAE (Tables 1–2, 6–7) evaluates `TimeVAE` on regular `Sines`, `Stocks`, `Energy`, and `MuJoCo`, reporting substantially better numbers than Desai et al.'s own paper on overlapping dataset families:
  * *Discriminative Score:* `Energy` = `0.323 ± 0.029` (KoVAE) vs. `0.498 ± 0.006` (Desai et al. `100%`); `Sines` = `0.016 ± 0.010` vs. `0.021 ± 0.040`; `Stocks`/`stockv` = `0.036 ± 0.033` vs. `0.009 ± 0.009`.
  * *Predictive Score (MAE):* `Sines` = `0.093 ± 0.000` (KoVAE) vs. `0.213 ± 0.000` (Desai et al.); `Stocks`/`stockv` = `0.037 ± 0.033` vs. `0.019 ± 0.001`; `Energy` = `0.254 ± 0.000` vs. `0.268 ± 0.004`.
* These large divergences confirm that Desai et al. (2021) did **not** run on the exact Yoon et al. (2019) / Jeon et al. (2022) benchmark configurations (custom amplitude-varied `sines` $a \in [1, 3], \eta \in [0.1, 0.15]$, unnamed `stockv` with 3,919 rows, `air` instead of `MuJoCo`, and distinct evaluator/scaling details), meaning raw scores from TimeVAE's paper and KoVAE's paper are **not directly cross-comparable** without harmonizing their pipelines in Stages 2–4.

---

## Stage 2: Official Repository Forensic Audit

*(Audit Status Note: Stage 1 above is sealed verbatim. Stages 2–5 below cover 100%-line forensic inspection of the standalone TimeVAE repo `abudesai/timeVAE@9914576b`, targeted tree/blob forensic audit of the paper-cited experiment repo `abudesai/syntheticdatagen@139d63f1`, and 100%-line forensic inspection of all core files in `azencot-group/KoVAE@bf8cc95d`.)*

---

### Part A — TimeVAE Official Repositories

#### 2A.1 Repository Provenance, Layout & Licenses
TimeVAE has **two official repositories** by Abhyuday Desai (`abudesai`):
1. **Paper Footnote-1 Experimental Archive:** `https://github.com/abudesai/syntheticdatagen` (branch `main`, commit `139d63f18ce12f2fd6e8df4403837acbc574ba4c`, HEAD message: `Update README.md`).
   * **License:** **None** (no root `LICENSE` file; only vendored `n-beats/LICENSE` exists inside the `n-beats/` subfolder).
   * **Role (`README.md`):** Explicitly states *"This repo was created for the TimeVAE paper: `https://arxiv.org/abs/2111.08095`. For a cleaner repo of TimeVAE, please use this repo instead: `https://github.com/abudesai/timeVAE.git`."*
   * **Size & Layout (799 files total):** Contains raw CSVs (`data/AirQualityUCI.csv`, `data/Energy-energydata_complete.csv`, `data/stock_data.csv`, `data/stocks_verint.csv`), pre-processed `.npz` archives (`data/processed_orig_data/`), saved synthetic `.npz` outputs (`data/generated_data/{T_forcing,rcgan,timegan,vae_conv_I}/`), data-processing notebooks (`true_data_processing/`), original TimeVAE implementation (`data_generators/time_vae/`: `vae_base.py`, `vae_conv_model.py`, `vae_conv_I_model.py`, `vae_dense_model.py`, `generate_data_main_NEW.ipynb`), baseline code (`TimeGAN/`, `RGAN/`, `C-RNN-GAN/`, `n-beats/`), and the exact evaluation notebooks & scores (`evaluations/disc_and_preds/{abu_testing.ipynb, summarize_scores_NEW.ipynb, metrics/*, scores/ALL_disc_and_pred_scores_PIVOTED.csv}`).
2. **Standalone Clean TimeVAE Repository:** `https://github.com/abudesai/timeVAE` (branch `main`, commit `9914576bd44a6facbc94a594a82dd14724969a50`, HEAD message: `add faq about window length choice`).
   * **License:** **MIT License** (`LICENSE:1-21`, Copyright © 2021 Abhyuday Desai, Cynthia Freeman, Zuhui Wang, Ian Beaver).
   * **Size & Complete File Inventory (12 `.py` files, 1,367 total lines + 20 `.npz` data archives + `requirements.txt` + `src/config/hyperparameters.yaml` + `README.md` + `LICENSE`):**
     * `data/`: 20 pre-windowed `.npz` files (`{air,energy,sine,stockv}_subsampled_train_perc_{100,20,10,5,2}.npz`).
     * `src/`: `paths.py` (`21` L), `data_utils.py` (`160` L), `vae_pipeline.py` (`140` L), `visualize.py` (`189` L), `config/hyperparameters.yaml` (`32` L), and `vae/{vae_base.py (213 L), timevae.py (300 L), vae_conv_model.py (111 L), vae_dense_model.py (68 L), vae_utils.py (165 L)}` + 3 empty `__init__.py`.
   * **Static Check (`ast.parse`):** **12/12 `.py` files parsed cleanly** (`0` Python 3 syntax errors).

#### 2A.2 Data Acquisition, Shipped `.npz` Inspection, Scaling & Split Code
* **Exact Shipped `.npz` Shapes, Ranges & Ordering (`abudesai/timeVAE/data/*.npz`, verified via Python inspection):**
  * **Window length `T = 24` across all 20 archives** (never stated in `arXiv:2111.08095v3`!).
  * **`air` (`air_subsampled_train_perc_{100,20,10,5,2}.npz`):** Shapes `(9333, 24, 13)`, `(1847, 24, 13)`, `(911, 24, 13)`, `(443, 24, 13)`, `(163, 24, 13)`, `float64`, `min = -200.0`, `max = 2775.0`, `0` NaNs.
    * **Actual feature count is `13`, NOT `15`** (`preprocess_stocks_air_energy_data.ipynb` cells 5 & 16 combine and drop `Date`/`Time` from 15-column `AirQualityUCI.csv`).
    * **Uncleaned `-200` missingness sentinels:** `400,469` entries (**`13.75%`** of all values in `air_subsampled_train_perc_100.npz`) are literal `-200` missing-value codes fed directly into scaling and training!
  * **`energy` (`energy_subsampled_train_perc_{100..2}.npz`):** Shapes `(19711, 24, 28)`, `(3923, 24, 28)`, `(1949, 24, 28)`, `(962, 24, 28)`, `(370, 24, 28)`, `min = -6.6`, `max = 1080.0`. Sorted strictly **forward chronologically** (`preprocess_stocks_air_energy_data.ipynb` cell 14 sorts by `date` ascending; `energy[:, 0, :]` matches `KoVAE/datasets/energy_data.csv[:-24]` identically) and retains duplicate uniform-noise columns **`rv1 == rv2`** (cols 26 & 27).
  * **`stockv` (`stockv_subsampled_train_perc_{100..2}.npz`):** Shapes `(3919, 24, 6)`, `(764, 24, 6)`, `(370, 24, 6)`, `(173, 24, 6)`, **`(54, 24, 6)`**, `min = 1.579`, `max = 1.707e7`.
    * **Exact Ticker & Span Solved (`syntheticdatagen:true_data_processing/get_stocks_data.ipynb` cell 1):** `yf.download('VRNT', '2006-01-01', '2021-09-01')` — **Verint Systems Inc (`VRNT`)** (the authors' own employer!), spanning **15.67 years** (`3,943` trading days → `3,919` windows), NOT *"10 years"*. (`syntheticdatagen` also generated `stocks` from Google `stock_data.csv`, then dropped Google `stocks` from the paper and renamed `stocks2` → `stockv`.)
  * **`sine` (`sine_subsampled_train_perc_{100..2}.npz`):** Shapes `(10000, 24, 5)`, `(2000, 24, 5)`, `(1000, 24, 5)`, `(500, 24, 5)`, `(200, 24, 5)`, `min = -0.9999`, `max = 1.9998`.
    * **Exact Generation Code (`syntheticdatagen:true_data_processing/generate_true_sine_data.ipynb` cell 4):** Draws **one single scalar frequency** `freq = np.random.uniform(0.1, 0.15, 1)` shared across **all 10,000 samples and all 5 channels** (creating artificial cross-channel correlation at a single global frequency!), draws `phase ~ U[0, 2π]` and `amplitude ~ U[1, 3]` per `(sample, dim)`, computes `amplitude * sin(2π * freq * seq + phase)`, and applies `data = (data + 1) * 0.5`, mapping `[-3, +3]` onto **`[-1.0, +2.0]`**! Sub-percentages (`20%, 10%, 5%, 2%`) use `np.random.choice(N, N_small, replace=False)` with `np.random.seed(42)` (cell 5) — random subsampling, NOT suffix truncation!
* **Exact Suffix-Truncation Construction (`air`, `energy`, `stockv`):** `preprocess_stocks_air_energy_data.ipynb` cells 18–22 set `TEST_PERC = 0.00`, take **`data.tail(int(N * p / 100))`** on the raw 1D series FIRST, and THEN slide windows of length `T = 24` (`range(d.shape[1] - T)`). Hence `stockv 2%` has only `int(3943 * 0.02) - 24 = 78 - 24 = 54` windows (`1.38%` of 3,919) — strictly smaller than `batch_size = 128` in TimeGAN/RCGAN, explaining why both produced `N/A` on `stockv 2%`!
* **Per-`(t, d)` `MinMaxScaler` Bug & Unused Validation Split:**
  * Both `abudesai/timeVAE/src/data_utils.py:103-116` and `syntheticdatagen:generate_data_main_NEW.ipynb` cell 9 / `abu_testing.ipynb` cell 5 define `MinMaxScaler.fit(data)` via **`self.mini = np.min(data, 0); self.range = np.max(data, 0) - self.mini`** on a 3D `(N, T, D)` array, computing **`T × D` separate per-timestep-and-feature min/max scalers** instead of per-feature `(1, 1, D)` scaling! (`inverse_transform` mutates `data` in-place without restoring the `1e-7` epsilon.)
  * In `abudesai/timeVAE/src/vae_pipeline.py:35-61`, `split_data(data, valid_perc=0.1, shuffle=True, seed=123)` splits 90%/10% and fits `MinMaxScaler` on the 90% `train_data` only (`scale_data`, `data_utils.py:123-127`), **then discards `valid_data` completely** (`train_vae` passes only `scaled_train_data` with no `validation_data`). By contrast, `syntheticdatagen:generate_data_main_NEW.ipynb` cells 17 & 20 set `valid_perc = 0.0` and fitted `MinMaxScaler` on 100% of each `perc_p` archive.

#### 2A.3 Model Architecture, Loss Function & Training Code (`src/vae/*.py`)
* **Framework:** TensorFlow 2 / Keras (`Model` subclassing in `BaseVariationalAutoencoder`, `src/vae/vae_base.py:28-206`).
* **Encoder (`timevae.py:148-179`, `vae_conv_model.py:37-67`):** `3` strided `Conv1D(filters=[50, 100, 200], kernel_size=3, strides=2, activation='relu', padding='same')` → `Flatten` → directly into two parallel linear `Dense(latent_dim)` heads (`z_mean`, `z_log_var`) → `Sampling()`. **No intermediate `Dense` layer** exists between `Flatten` and `(z_mean, z_log_var)` (contradicting paper Fig. 1).
* **Decoder (`timevae.py:181-262`, `vae_conv_model.py:69-102`):**
  * **`level_model(z)` is ALWAYS enabled unconditionally** in `TimeVAE._get_decoder()` (`timevae.py:185, 218-231`: `Dense(D, relu) → Dense(D) → Reshape(1, D) * ones(1, T, 1)`), even when `trend_poly=0` and `custom_seas=None`! Thus default `timeVAE` (`hyperparameters.yaml:1-11`) is `level_model + residual Conv1DTranspose`, NOT strictly identical to `vae_conv` (contradicting `README.md:96`). In `syntheticdatagen:generate_data_main_NEW.ipynb` cell 13 & cell 20, the paper's Tables 1–2 were generated by `model = 'vae_conv_I'` (`VariationalAutoencoderConvInterpretable` with `trend_poly=0, num_gen_seas=0, custom_seas=None, use_residual_conn=True`, which likewise includes `level_model`).
  * **Residual / Base Decoder (`timevae.py:233-262`):** `Dense(encoder_last_dense_dim, relu) → Reshape(-1, 200) → Conv1DTranspose(100, k=3, s=2, relu) → Conv1DTranspose(50, k=3, s=2, relu) → Conv1DTranspose(D, k=3, s=2, relu) → Flatten → Dense(T * D, linear) → Reshape(T, D)`. **Uses a flattened dense layer `Dense(T * D)`**, NOT `TimeDistributed(Dense)` as claimed in §3.3 & Fig. 1, and outputs **unbounded linear** values (no sigmoid/clamping).
  * **Interpretable Layers (`timevae.py:26-111`):** `TrendLayer` uses 2 Dense layers (`relu`, linear) and polynomial powers `lin_space ** (p+1)` for `p in range(trend_poly)` (degrees `1..P`, resolving the paper's off-by-one bug since `level_model` covers degree `0`); `SeasonalLayer` uses only **1 linear `Dense` layer** per seasonality (contradicting Fig. 3's 2 Dense boxes) and calls deprecated **`K.stack()`** (`timevae.py:105`).
  * **Analytical Parameter Counts (`T=24`, `hidden=[50,100,200]`, `z=8`):** `sine (D=5)`: `181,616` (`vae_conv`: `181,541`); `stockv (D=6)`: `188,298` (`188,202`); `air (D=13)`: `267,384` (`267,085`); `energy (D=28)`: `627,264` (`626,200`).
* **Undisclosed Loss Terms & Broken Callbacks (`vae_base.py:52-66, 106-148`):**
  * `_get_reconstruction_loss` (`vae_base.py:106-120`) computes **sum-reduced** squared error across `(N, T, D)` **PLUS an undisclosed second loss term**: `get_reconst_loss_by_axis(X, X_recons, axis=[2])` (summed squared error of the cross-feature mean `tf.reduce_mean(X, axis=[2])` — miscommented `# by time axis` at line 118, and ignoring parameter `X_c` at line 109!). `kl_loss` (`lines 130-131`) is summed across batch & latent dim (`total_loss = reconstruction_wt * reconstruction_loss + kl_loss`, `line 134`).
  * **Dead `EarlyStopping` / `ReduceLROnPlateau` Bug (`vae_base.py:53-59` vs `144-148`):** `fit_on_data()` sets `loss_to_monitor = "total_loss"`, whereas `train_step()` returns key **`"loss"`** (not `"total_loss"`), so neither early stopping nor LR decay triggers in `abudesai/timeVAE`! (By contrast, `syntheticdatagen:generate_data_main_NEW.ipynb` cell 13 correctly monitored `'loss'` with `batch_size=32, epochs=2000, min_delta=0.1, patience=50`.)
  * **Paper-Exact Hyperparameters (`syntheticdatagen:generate_data_main_NEW.ipynb` cell 19):** `hidden_layer_sizes = [50, 100, 200]`, `batch_size = 32`, `epochs = 2000`, `valid_perc = 0.0`, `set_seeds(42)`/`set_seeds(0)`, and per-dataset `(latent_dim, reconstruction_wt)`: `stockv (stocks2) = (2, 2.5)`, `air = (4, 2.5)`, `sine = (10, 2.93)`, `energy = (10, 0.8)` — contrasting with `abudesai/timeVAE/src/config/hyperparameters.yaml:1-11` (`latent_dim=8, reconstruction_wt=3.0, batch_size=16, max_epochs=1000`, `set_seeds(123)` at `vae_utils.py:54`).

#### 2A.4 Evaluation Code, Dependencies & Build Risk (TimeVAE)
* **`abudesai/timeVAE` Evaluation Code:** **Zero quantitative evaluation scripts and zero baselines.** Only `src/visualize.py` exists: `visualize_and_save_tsne` (`lines 114-189`) averages over the **feature axis** `axis=2` (`lines 143-144`, contradicting §4.3 prose *"temporal dimension is flattened"*), and `plot_latent_space_samples` (`lines 89-93`) has a loop-index bug overwriting `k` inside nested `j`.
* **`abudesai/syntheticdatagen` Actual Paper Evaluation Code (`evaluations/disc_and_preds/`):**
  * `scores/ALL_disc_and_pred_scores_PIVOTED.csv` matches **every single cell** of TimeVAE Tables 1 & 2 verbatim (`vae_conv_I` = TimeVAE, `stocks2` = `stockv`).
  * **Discriminative Evaluator (`abu_testing.ipynb` cells 2, 9, 11 → `metrics/discriminative_metrics2.py`):** Custom TF2/Keras **1-layer `GRU(int(dim/2))`** (NOT TimeGAN's code!), trained with `BinaryCrossentropy(from_logits=True)` (`line 30`), outputting raw logits (`Dense(1)`, `line 45`), then **buggily thresholded at `y_test_hat > 0.5`** (`line 166` — probability $\sigma(0.5) \approx 0.622$ instead of $0.5$!). Runs `metric_iteration = 5` times on **1 single generated `.npz` bank** (`num_iters = 1`) and reports **95% Student-$t$ CI half-width** (`confidence_interval`, cell 6), NOT SD! Also scales `vae_conv_I` via `scaler_orig.transform(gen_data)` while leaving `timegan`/`rcgan`/`T_forcing` unscaled (`cell 9`).
  * **Predictive Evaluator (`abu_testing.ipynb` cell 9 → `metrics/predictive_metrics3.py:277-306, 431-451`):** Calls `predictive_score_metrics(..., predictor='conv', epochs=500)` — a custom TF2/Keras **2-layer causal `Conv1D`** (`ConvPredictor`, `filters=(dim-1)//2`, `kernel_size=3`, `tanh`, `padding='causal'`, two `TimeDistributed(Dense)` layers, predicting last column `[:, 1:, -1]` from `[:, :-1, :-1]`) — **NOT a 2-layer LSTM and NOT TimeGAN's GRU code!** When evaluating `orig`, `ConvPredictor` trains and tests on the **exact same `scaled_ori_data` array** (pure in-sample memorization with `epochs=500`), explaining why `Original` Energy MAE dropped from `0.229` (`19,711` windows) to `0.106` (`370` windows at `2%`)!
* **Dependencies & Build Risk:**
  * `abudesai/timeVAE/requirements.txt:1-6` pins `tensorflow==2.16.1`, `pandas==1.3.4`, `numpy==1.26.4`, `scikit-learn==1.4.2`, `matplotlib==3.7.2`, `pyyaml==6.0.1` — **double dependency conflict**: (1) `pandas==1.3.4` is ABI-incompatible with `numpy==1.26.4` and Python $\ge 3.11$; (2) `tensorflow==2.16.1` defaults to **Keras 3**, breaking legacy TF 2.x calls (`tensorflow.keras.backend.random_normal` at `vae_base.py:13`, `K.stack` at `timevae.py:105`, `v.get_shape()` at `vae_base.py:77`). Pinning `tensorflow==2.15.*` + `pandas>=2.0` (or patching the 3 Keras 3 API calls) resolves installation cleanly.
  * `abudesai/syntheticdatagen` has no root `requirements.txt` and mixes legacy TF 1.x (`TimeGAN`, `RGAN`) with TF 2.x (`time_vae`, `evaluations`).

---

### Part B — KoVAE Official Repository (`azencot-group/KoVAE`)

#### 2B.1 Repository Provenance, Layout & License
* **Official GitHub URL:** `https://github.com/azencot-group/KoVAE`
* **Branch & Exact Commit SHA:** `main` | `bf8cc95df918fc5cf57955ab28ba1ada0b634eef` (HEAD commit message: `fix sh param`)
* **License:** **None** (no `LICENSE` file anywhere in the repository — all rights reserved by default).
* **Repository Size & Complete File Inventory (33 `.py` files, 4,847 total lines + 2 `.csv` datasets + 2 `.sh` scripts + `environment.yml` + `README.md` + 2 `fig/*.png`):**
  * Top-level runners: `run_regular.py` (`181` L), `run_irregular.py` (`198` L), `sine_regular.sh`, `stock_regular.sh`.
  * `models/` (4 files, `514` L): `kovae.py` (`251` L), `losses.py` (`45` L), `modules.py` (`33` L), `neuralCDE.py` (`185` L).
  * `utils/` (3 files, `444` L): `utils.py` (`143` L), `utils_data.py` (`260` L), `utils_model.py` (`41` L).
  * `metrics/` (3 files, `417` L): `discriminative_torch.py` (`148` L), `predictive_metrics.py` (`122` L), `visualization_metrics.py` (`147` L).
  * `datasets/`: `stock_data.csv` (`3,685` data rows × `6` cols), `energy_data.csv` (`19,735` data rows × `28` cols), `__init__.py`.
  * Vendored ODE/CDE libraries: `controldiffeq/` (4 `.py` files, `548` L — Kidger's legacy Neural CDE package wrapping `torchdiffeq.odeint`) and `TorchDiffEqPack/` (14 `.py` files, `2,545` L — **completely unused**, never imported anywhere outside itself!).
* **Static Check (`ast.parse`):** **33/33 `.py` files parsed cleanly** (`0` Python 3 syntax errors).

#### 2B.2 Data Acquisition, Shipped CSVs, Preprocessing, Leakage & Bugs (`utils/utils_data.py`)
* **Shipped Datasets (`datasets/`):**
  * `stock_data.csv`: **`3,685` rows × `6` columns** (`Open, High, Low, Close, Adj_Close, Volume`; row 0 = `49.68..49.85`, row 3684 = `1196.0..1197.25` — **already ascending chronological** Google 2004–2019).
  * `energy_data.csv`: **`19,735` rows × `28` columns** (`Appliances, lights, T1, ..., Tdewpoint, rv1, rv2`; row 0 = `60, 30, 19.89, ...`, row 19734 = `430, 10, 25.5, ...` — **already ascending chronological**, with duplicate i.i.d. uniform-noise columns **`rv1 == rv2`** at indices 26 and 27!).
  * **Missing Datasets:** **Zero `MuJoCo` files/generators**, **zero `metro_data.csv`** (referenced at `utils_data.py:130`), and **zero `ERA5` weather data** exist in the repository.
* **Chronological Reversal Bug (`utils_data.py:133, 175`):** Both `real_data_loading()` (`line 133`) and `TimeDataset_irregular` (`line 175`) execute `ori_data = ori_data[::-1]` (`# Flip the datasets to make chronological datasets`), **reversing BOTH already-ascending `stock_data.csv` and `energy_data.csv` backwards in time!**
* **`sine_data_generation` Formula Contradiction (`utils_data.py:75-110`):** Generates `no=10000`, `seq_len=24`, `dim=5` with `freq = np.random.uniform(0, 0.1)`, `phase = np.random.uniform(0, 0.1)`, `sin(freq * j + phase)`, rescaled via `(temp + 1) * 0.5` → values in **`[0.5, 1.0]`** (omitting `2π`, contradicting Appendix E's $\eta \sim \mathcal{U}[0,1], \theta \sim \mathcal{U}[-\pi,\pi]$ by a factor of $62.8\times$ in frequency and explaining why KoVAE Figs. 2 & 11–13 Sines PDFs sit in `[0.5, 1.0]`).
* **Scaling Scope, Off-by-One Windowing & Pre-Masking Leakage (`utils_data.py:26-38, 135-229`):**
  * Regular (`utils_data.py:135, 140`): Global `MinMaxScaler` across the full series (`NO_HOLDOUT_POPULATION`), followed by `range(0, len(ori_data) - seq_len)` (`3,661` windows for Stocks, `19,711` for Energy), shuffled via `np.random.permutation` (`line 145`).
  * Irregular (`TimeDataset_irregular`, `utils_data.py:153-233`):
    1. **Global Pre-Masking Scaler Leakage (`line 176` vs `lines 200-203`):** Fits `MinMaxScaler(data)` on **100% of complete unmasked observations (`line 176`) BEFORE dropping `30%/50%/70%` of time rows to `NaN` (`lines 200-203`, fixed `SEED = 56789`)**!
    2. **Off-by-one window count (`line 191, 206`):** Uses `range(len(norm_data) - seq_len + 1)` (`3,662` Stocks / `19,712` Energy) vs. `len - seq_len` in `real_data_loading`.
    3. **Broken `sine` & `mujoco` branches:** For `sine` (`lines 185-204`), `sine_data_generation` returns a 3D Python `list`, immediately crashing at `norm_data.shape[0]` (`AttributeError`, `line 201`) and undefined `time` (`UnboundLocalError`, `line 204`). For `mujoco` (`lines 179-184`), `load_data(loc)` reads from the brand-new empty directory `loc` (`KeyError: 'train_X'`), and `real_data_loading` (`line 123`) rejects `'mujoco'` outright!
    4. **Broken import in `run_irregular.py:15`:** Writes `from utils.utils_data2 import TimeDataset_irregular` (`ModuleNotFoundError`; actual module is `utils.utils_data`).
    5. **Hardcoded `.cuda()` in preprocessing (`utils_data.py:215, 217`):** `NaturalCubicSpline` coefficient precomputation forces `.cuda()`, crashing on CPU-only environments.
* **Orphan Pendulum Helper (`utils_data.py:41-73`):** `pendulum_nonlinear(num_points, noise, theta=2.4)` uses exact Jacobi elliptic functions (`scipy.special.ellipj, ellipk`) with `omega_0 = np.sqrt(9.81)` (paper §5.2 says `g = 9.8`), `np.random.seed(1)`, `anal_ts = np.arange(0, 17.0, 0.1)` (`T = 170`), `angles ~ U(0.5, 2.7)`, additive noise, and `MinMaxScaler(X)` across axis 0 (per-timestep `(170, 2)` scaling!). Never called by any runner script.

#### 2B.3 Model Architecture, Actual Koopman Prior & ELBO Reality (`models/*.py`)
* **Framework:** PyTorch (`torch.nn.Module` in `models/kovae.py`, plus `controldiffeq` + `torchdiffeq` for NCDE).
* **Bidirectional 3-Layer Encoder & Decoder (`models/kovae.py:20-93`):**
  * Regular `VKEncoder` (`lines 50-71`): **`3-layer BIDIRECTIONAL nn.GRU`** (`bidirectional=True, num_layers=args.num_layers=3`) + `BatchNorm1d(hidden_dim * 2)` — non-causal, contradicting Eq. (2) $q(z_t|z_{<t}, x_{\le t})$!
  * Irregular `VKEncoderIrregular` (`lines 20-48`): `NeuralCDE(func=FinalTanh(inp_dim, hidden_dim, hidden_dim, num_layers=3))` using `controldiffeq.NaturalCubicSpline` + `rk4` (`step_size = min(dt) = 1.0`, `adjoint=True`) + output `Linear` + `torch.sigmoid` (`neuralCDE.py:82, 116-184`) → **`1-layer BIDIRECTIONAL nn.GRU`** + `BatchNorm1d(hidden_dim * 2)`.
  * `VKDecoder` (`lines 74-92`): **`3-layer BIDIRECTIONAL nn.GRU`** (`bidirectional=True, num_layers=3`) → `Linear(hidden_dim * 2, inp_dim)` → `sigmoid`.
  * Sequential Prior (`lines 114-117, 223-245`): **1-layer unidirectional `nn.GRUCell(z_dim, hidden_dim)`** unrolled from `z_t = 0, h_t = 0` for `seq_len` steps, emitting `z_means`, `z_logvars`, and reparameterized `z_out`. Hardcodes `.cuda()` at `lines 231, 232, 248, 249, 250`!
* **CRITICAL DISCOVERY — Koopman Operator `A` (`Ct_prior`) Is NEVER Used for Generation or Decoding (`models/kovae.py:141-172, 193, 216-220`):**
  * `sample_data(n_sample)` (`lines 216-220`) calls `sample_prior()` and passes nonlinear GRU sample `z_out` **directly to `self.decoder(z_out)`** — `Ct_prior` is NEVER applied to propagate latent states at inference or inside `forward()`!
  * `compute_operator_and_pred(z_prior)` (`lines 150-172`) is called **only inside `KoVAE.loss()` (`line 193`)** as a batch-level linearity regularizer: splits `z_past = z[:, :-1]`, `z_future = z[:, 1:]`, solves `z_past @ Ct ≈ z_future` via QR decomposition (`torch.linalg.qr` + `solve_triangular`, `pinv_solver=False` by default) over flattened `(B*(T-1), z_dim)` snapshots, and computes **Frobenius-norm-normalized MSE** (`F.mse_loss(z_hat, z_future) / torch.norm(z_hat, p='fro')`, `line 170` — NOT unnormalized MSE as claimed in App. C!).
  * **KL Implementation (`kovae.py:202`, `losses.py:5-11`):** Computes exact closed-form Gaussian KL strictly between posterior `(z_post_mean, z_post_logvar)` and pre-Koopman GRU prior `(z_prior_mean, z_prior_logvar)`, confirming Stage 1's reading of Appendix C.
* **CRITICAL BUG — Irregular Loss Attenuation (`run_irregular.py:154-157` + `kovae.py:188, 197, 204`):**
  * `run_irregular.py:154-157` masks NaNs by flattening into 1D vectors `x_no_nan = x[~torch.isnan(x)]` of length $N_{\text{obs}}$ (e.g., `~6,451` floats for 30%-missing Stocks, `~30,106` for 30%-missing Energy) and passes them to `model.loss(x_no_nan, x_rec_no_nan, Z_enc, Z_enc_prior)`.
  * Inside `KoVAE.loss()`, `batch_size = x.size(0)` (`kovae.py:188`) therefore evaluates to **$N_{\text{obs}}$ instead of `64`**, dividing `kld_z` (`line 204`) by $N_{\text{obs}}$ and silently shrinking effective `w_kl` by **43× to 470×** relative to `w_pred_prior`!
* **Exact Reverse-Engineering of Paper Table 5 Parameter Counts:**
  * Regular `KoVAE` defaults (`hidden_dim=20, z_dim=16, num_layers=3`) yield `42,109` (Sines) and `42,270` (Stocks) — NOT Table 5!
  * **Irregular `KoVAE` (`VKEncoderIrregular`)** reproduces **all 4 Table 5 parameter counts to the exact single parameter**:
    * `Sines (d=5)`: `h=20, z=16, L=3` → **`32,929`** (Table 5: `32,929`, diff `0`)
    * `Stocks (d=6)`: `h=20, z=16, L=3` → **`33,410`** (Table 5: `33,410`, diff `0`)
    * `Energy (d=28)`: **`h=48, z=24, L=3`** → **`230,860`** (Table 5: `230,860`, diff `0`)
    * `MuJoCo (d=14)`: **`h=48, z=24, L=3`** → **`195,902`** (Table 5: `195,902`, diff `0`)
  * Thus Table 5 measured the **irregular NCDE model** (never stated in App. I), and Energy/MuJoCo used undisclosed `(hidden_dim=48, z_dim=24)`!
* **Missing/Orphan Feature Code:** `models/losses.py:14-44` defines `eig_loss` and `eigen_constraints`, never imported or called anywhere. Zero conditional spatial MLP code (App. G ERA5), zero `no GRU` ablation code (Table 4), and zero baseline code exist.

#### 2B.4 Evaluation Code, Dependencies & Build Risk (KoVAE)
* **Runners (`run_regular.py:167-177`, `run_irregular.py:184-194`):**
  * Seeded via `set_seed_device(seed=10)` (`torch`, `np`, `tf.keras.utils.set_random_seed`), `DataLoader` generator seeded, `epochs=600`, `lr=7e-4`, `batch_size=64`, Adam. Only 2 launch scripts ship: `sine_regular.sh` (`--w_kl .007 --w_pred_prior .005`) and `stock_regular.sh` (`--w_kl .009 --w_pred_prior .03` — note `README.md:25,30` wrongly writes `--w_pred` instead of `--w_pred_prior`, and `stock_regular.sh` weights differ from Fig. 14's star $\alpha=9\times 10^{-3}, \beta=9\times 10^{-4}$!).
  * **Evaluates Discriminative Score ONLY (10 evaluator runs on 1 trained model / 1 generated dataset):** `metrics/discriminative_torch.py` implements a PyTorch **1-layer unidirectional `nn.GRU(inp_dim, int(inp_dim/2))`** (`lines 13, 27-28`), `2000` iterations, `batch_size=128`, 80/20 `train_test_divide`, computing `|0.5 - acc|`. Neither runner calls `predictive_metrics.py`!
* **Predictive Evaluator (`metrics/predictive_metrics.py`) — Solving Stage 1's 5.5× `Original` Energy Jump!**
  * Copied verbatim from TimeGAN (`jsyoon0823/TimeGAN`, TF 1.x compat: `tf.compat.v1.disable_eager_execution()`, `tf.compat.v1.nn.rnn_cell.GRUCell(int(dim/2))`, `tf.compat.v1.layers.dense`, `5000` iters, `batch_size=128`).
  * Predicts **only the last feature `dim - 1`** (`line 99: generated_data[i][1:, (dim-1)]`) from features `0..dim-2`. On `energy_data.csv`, column `dim - 1` is **`rv2`** (pure i.i.d. Uniform `[0, 1]` noise with irreducible Bayes MAE = **`0.250`**!), explaining why Regular `Original` Energy MAE is **`0.250`** in Tables 2 & 7!
  * **Zero irregular predictive evaluator exists in the repo** — Irregular Tables 3, 8–10 (`Original` Energy = `0.045`, Stocks = `0.011`) came from GT-GAN's unshipped external irregular evaluator (which predicts a different target / all channels).
* **Visualization (`metrics/visualization_metrics.py`):** Copied from TimeGAN + KDE histogram (`lines 115-147`) still labeled **`'VKAE (Ours)'`** (`lines 118, 137`), importing `seaborn` (omitted from `environment.yml`!).
* **Dependencies & Build Risk:**
  * `environment.yml` is a 199-line Linux-only conda export (`python=3.9.16`, `pytorch=2.0.0+cu117`, `tensorflow==2.12.0`, `jax==0.4.8`, `torchdiffeq==0.2.3`, `neptune==1.2.0`, missing `seaborn`).
  * `run_regular.py:4-5` and `run_irregular.py:4-5` unconditionally execute `import tensorflow as tf` (used only for `set_random_seed` and `tf.io.gfile.makedirs`) and `import neptune.new as neptune` (**completely unused**, crashes unless `neptune` is installed!).
  * **No custom C++/CUDA extensions:** Core PyTorch + `torchdiffeq` + bundled `controldiffeq` install cleanly in any standard PyTorch 2.x environment once the unused `neptune`/`tensorflow` imports, `utils_data2` typo, and hardcoded `.cuda()` calls are patched.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

### 3A. Part A — TimeVAE (`arXiv:2111.08095v3` vs. `abudesai/syntheticdatagen@139d63f1` & `abudesai/timeVAE@9914576b`)

| Category | Stage 1 (Paper Claim — `arXiv:2111.08095v3`) | Stage 2 (Repo Reality — Exact `file:line`) | Impact / Root Cause |
| :--- | :--- | :--- | :--- |
| **Repository URL Split** | §4.1 fn. 1 cites `abudesai/syntheticdatagen` only; roster cites `abudesai/timeVAE`. | `syntheticdatagen@139d63f1` (no LICENSE) holds the actual paper notebooks, evaluators, raw CSVs & scores; `timeVAE@9914576b` (MIT) is a refactored standalone model repo with 0 evaluators/baselines (`syntheticdatagen/README.md`). | Neither repo alone reproduces the paper cleanly; hyperparams & splits differ between the two. |
| **Dataset Dimensions, Ticker & Corruption** | §4.1 claims `air` has `15` features; `stockv` is *"10 years"* of an unnamed stock; `sines` has *"varying frequencies"* & *"correlated features"* with $a \in [1, 3]$; $T$ omitted. | `timeVAE/data/*.npz` & `syntheticdatagen/true_data_processing/*`: all use **`T = 24`**; **`air` has `13` features** with **`13.75%` raw `-200` missing sentinels**; **`stockv` = Verint (`VRNT`, 15.67 yrs, `2006–2021`)**; **`sines` uses 1 shared scalar `freq` across all 10k samples** and `(a*sin + 1)*0.5 ∈ [-1, 2]`. | Severe dataset-definition mismatch vs. paper text and vs. TimeGAN/KoVAE `P01` benchmarks. |
| **Suffix Truncation vs. Random Subsampling** | §4.4 describes taking last $p\%$ uniformly across all 4 datasets. | `air/energy/stockv` slice `data.tail(int(N*p/100))` BEFORE windowing (`stockv 2%` = 54 windows < batch 128 → TimeGAN/RCGAN `N/A`); **`sine` uses random `np.random.choice`** (`generate_true_sine_data.ipynb` cell 5). | Explains `N/A` entries and asymmetric behavior between `sine` and real series. |
| **Per-`(t, d)` `MinMaxScaler` & Discarded Validation** | No scaling rule or train/val split mentioned in paper. | `timeVAE/src/data_utils.py:103-116` & `abu_testing.ipynb` cell 5 compute `np.min(data, 0)` on 3D `(N, T, D)` → **`T × D` separate per-timestep scalers**. `timeVAE/src/vae_pipeline.py:35-61` holds out 10% `valid_data` then never uses it (`syntheticdatagen` used `valid_perc=0.0`). | Non-stationary distortion across time slots; 10% wasted data in `abudesai/timeVAE`. |
| **Encoder / Decoder Architecture & Always-On Level** | §3.3 & Fig. 1 show intermediate encoder `Dense` layer and `TimeDistributed(Dense)` decoder output; §3.4 & Fig. 3 show 2 Dense layers in Seasonality; §6 claims only Base TimeVAE evaluated. | `timevae.py:163-171, 233-262`: **no** intermediate encoder Dense; residual decoder uses **`Flatten → Dense(T*D) → Reshape`** (linear unbounded, no `TimeDistributed`); `SeasonalLayer` has **1** Dense layer; **`level_model` is unconditionally active** even in default `vae_conv_I` / `timeVAE` (`timevae.py:185`). | Architecture & Base-vs-Interpretable boundary diverge from diagrams and `README.md:96`. |
| **Undisclosed Extra Loss Term & Dead EarlyStopping** | §3.5 describes standard weighted ELBO with $w_{\text{rec}} \in [0.5, 3.5]$. | `vae_base.py:106-134` sums squared error over `(N, T, D)` **PLUS an undisclosed cross-feature mean squared error (`axis=[2]`)**; `vae_base.py:53-59` monitors `"total_loss"` while `train_step` returns `"loss"` (`line 145`), disabling `EarlyStopping`/`ReduceLROnPlateau` in `abudesai/timeVAE`. | Unreported composite objective; dead callbacks in clean repo. |
| **Hyperparameters Omitted in Paper vs. Tuned in Notebook** | Paper omits `latent_dim`, `hidden_layer_sizes`, `batch_size`, `epochs`, per-dataset $w_{\text{rec}}$. | `syntheticdatagen:generate_data_main_NEW.ipynb` cell 19 tuned per dataset (`stockv`: $m=2, w=2.5$; `air`: $m=4, w=2.5$; `sine`: $m=10, w=2.93$; `energy`: $m=10, w=0.8$; `batch_size=32, epochs=2000`), whereas `abudesai/timeVAE/src/config/hyperparameters.yaml` uses uniform `m=8, w=3.0, batch_size=16`. | `abudesai/timeVAE` defaults do not match paper Table 1–2 configs. |
| **Predictive Evaluator Contradiction & In-Sample Memorization** | §4.3 claims **2-layer LSTM** using **TimeGAN authors' code**. | `syntheticdatagen:abu_testing.ipynb` cell 9 → `predictive_metrics3.py:277-306, 431-451`: uses custom TF2 **2-layer causal `Conv1D`** (`predictor='conv'`, predicting last col only). `Original` trains and evaluates on the **exact same array** (in-sample memorization → Energy `0.229 → 0.106` at 2%!). | **Critical paper-vs-code contradiction:** neither LSTM nor TimeGAN code was used; Table 2 `Original` low-data drop is an in-sample overfitting artifact. |
| **Discriminative Evaluator Bug & Uncertainty Type** | §4.3 claims TimeGAN authors' code; omits replicate count & SD-vs-CI definition. | `abu_testing.ipynb` cell 2 → `discriminative_metrics2.py:30-45, 166`: custom TF2 1-layer GRU with `from_logits=True` **thresholded at raw logit `> 0.5` ($p > 0.622$)**! Runs `5` evaluator replicates on **1** generated bank (`num_iters=1`) and reports **95% $t$-CI half-width** (not SD); asymmetrically rescales `vae_conv_I` only (`cell 9`). | Corrupted classifier decision threshold and asymmetric scaling invalidate cross-paper comparison of Table 1. |
| **t-SNE Projection Axis** | §4.3 claims *"temporal dimension is flattened"*. | `timeVAE/src/visualize.py:143-144` averages across the **feature axis (`axis=2`)**. | Minor prose misdescription (matches TimeGAN visualization convention). |
| **Broken Dependency Pins** | No dependency spec in paper. | `timeVAE/requirements.txt` pins `tensorflow==2.16.1` (Keras 3 breaks `K.stack` & `backend.random_normal`) with `pandas==1.3.4` + `numpy==1.26.4` (Cython/NumPy ABI break). | Clean `pip install -r requirements.txt` fails on modern Python without pin fixes. |

---

### 3B. Part B — KoVAE (`arXiv:2310.02619v2` vs. `azencot-group/KoVAE@bf8cc95d`)

| Category | Stage 1 (Paper Claim — `arXiv:2310.02619v2`) | Stage 2 (Repo Reality — Exact `file:line`) | Impact / Root Cause |
| :--- | :--- | :--- | :--- |
| **Koopman Operator `A` Unused at Generation** | Abstract, §4.2, Fig. 1B claim prior generates $z_t := A\bar{z}_{t-1}$ via linear Koopman dynamics. | `models/kovae.py:141-148, 193, 216-245`: `sample_data()` decodes nonlinear `GRUCell` sample `z_out` directly! `Ct_prior` is computed **only inside `loss()` (`line 193`)** as an auxiliary linearity regularizer (`MSE / ||z_hat||_F`, `line 170`, QR-solved). | **Major conceptual gap:** At inference, KoVAE is a nonlinear `GRUCell`-prior VAE regularized toward linear latent transitions during training, NOT a linear-map generator. |
| **Bidirectional Non-Causal Encoder & Decoder** | §3 Eq. (2) writes causal posterior $q(z_t|z_{<t}, x_{\le t})$; Fig. 1A shows plain `GRU`. | `models/kovae.py:36-37, 62-63, 82-83`: Regular encoder & decoder are **3-layer BIDIRECTIONAL GRUs** (`bidirectional=True, num_layers=3`); irregular encoder uses `NeuralCDE` (`rk4` + `sigmoid`) → **1-layer bidirectional GRU**. | Undisclosed bidirectional non-causal architecture and layer depth (`3` layers). |
| **Chronological Reversal Bug & `rv1==rv2`** | App. E describes daily 2004–2019 Google Stocks & UCI Energy; omits $T$ & $N$. | `datasets/stock_data.csv` (`3,685×6`) & `energy_data.csv` (`19,735×28`, `rv1==rv2`) are **already ascending**, yet `utils_data.py:133, 175` execute **`[::-1]`**, reversing both backwards in time! `seq_len=24`; off-by-one window count regular (`len-24`) vs. irregular (`len-23`, `line 140` vs `191`). | Both real benchmarks trained backwards in time; Energy includes duplicate noise column `rv2`. |
| **`Sines` Formula Mismatch (62.8× Freq)** | App. E writes $\sin(2\pi\eta t + \theta)$, $\eta \sim \mathcal{U}[0,1]$, $\theta \sim \mathcal{U}[-\pi,\pi]$. | `utils_data.py:96-106`: `freq ~ U[0, 0.1]`, `phase ~ U[0, 0.1]`, no `2π`, `(sin+1)*0.5 ∈ [0.5, 1.0]` (exact TimeGAN generator). | Explains KoVAE Figs. 2, 11–13 Sines PDF support `[0.5, 1.0]` and smooth quarter-waves in Figs. 15–16. |
| **Pre-Masking Global Scaler Leakage (Irregular)** | §5.1 claims missing observations are dropped (`30/50/70%`) to simulate irregular training data. | `utils_data.py:176, 200-203`: Fits `MinMaxScaler` on **100% unmasked complete data (`line 176`) BEFORE setting dropped timestamps to `NaN` (`line 203`, `SEED=56789`)**. | Scaler leaks extrema from unobserved/dropped timestamps. |
| **Irregular Loss `batch_size = N_obs` Attenuation Bug** | §4.2 Eq. (6) uses fixed $(\alpha, \beta)$ loss weights for regular and irregular data. | `run_irregular.py:154-157` passes flattened 1D `x_no_nan` into `model.loss()`, making `batch_size = x.size(0) = N_obs` (`kovae.py:188, 204`) — dividing `kld_z` by `~2,700–30,000` instead of `64` (**43×–470× attenuation of `w_kl`**!). | Silent dataset- & missing-rate-dependent rescaling of $\beta$ relative to $\alpha$. |
| **Crashes Out of the Box (`run_irregular.py`, `sine`, `mujoco`, CPU)** | §5 & README claim unified regular/irregular code for all 4 benchmarks. | `run_irregular.py:15` imports nonexistent `utils.utils_data2`; `TimeDataset_irregular` crashes on `sine` (`list` has no `.shape`, `time` undefined, `utils_data.py:185-204`) and `mujoco` (missing data + `KeyError: 'train_X'`, `lines 179-184`; `real_data_loading:123` rejects `mujoco`); hardcoded `.cuda()` (`kovae.py:231-250`, `utils_data.py:215-217`); unused `import neptune.new` (`run_*.py:5`); README wrong flag `--w_pred` vs `--w_pred_prior`. | `run_irregular.py` cannot execute without code patches; `MuJoCo` data/loader is missing. |
| **Table 5 Parameter Counts Are Irregular NCDE (Undisclosed Energy/MuJoCo Dims)** | App. I Table 5 reports `32,929 / 33,410 / 230,860 / 195,902` params & `2h49m–5h16m` runtime without specifying regular vs. irregular or hidden dims. | Exact parameter arithmetic matches **`VKEncoderIrregular`** to 0 params across all 4: `Sines/Stocks` use `h=20, z=16, L=3`; `Energy/MuJoCo` use undisclosed **`h=48, z=24, L=3`** (regular model has `42,109 / 42,270` params at `h=20, z=16`). | Resolves Stage 1 hidden-dim omission and exposes Table 5 as irregular-only runtime/size. |
| **Missing Evaluators & 5.5× Regular-vs-Irregular Predictive Gap** | Tables 1–3, 6–10 report Discriminative + Predictive `mean ± SD` across regular & irregular settings. | `run_regular.py:170-175` & `run_irregular.py:187-191` run **10 discriminative runs on 1 model** (PyTorch 1-layer GRU) and **never call `predictive_metrics.py`**. Shipped `predictive_metrics.py` is TimeGAN's TF1 1-layer GRU predicting last col `dim-1` (on Energy, `rv2` uniform noise → `0.250`!), while **irregular predictive evaluator is completely unshipped** (`Original` Energy `0.045` came from GT-GAN's external evaluator). | Fully explains Stage 1's 5.5× `Original` predictive MAE jump (`0.250` vs `0.045`) and proves `± SD` is 10 evaluator replicates on 1 training seed (`seed=10`). |
| **Unshipped Pendulum, ERA5 Climate, Ablation & Baselines** | §5.2 (Figs. 3–4), Table 4 (`no GRU`), App. G (ERA5 Figs. 6–10), App. J (Fig. 14), and 10+ baselines. | Only orphan uncalled helpers `pendulum_nonlinear` (`utils_data.py:41-73`, `g=9.81` vs paper `9.8`) and `eig_loss` (`losses.py:14-29`) exist; **zero** ERA5 data/spatial MLP code, **zero** pendulum/ablation/grid runners, **zero** baselines, and **no `LICENSE`** file. | Pendulum, ERA5, `no GRU` ablation, and baselines cannot be reproduced from the repo. |
| **Hyperparameter Script Mismatch & Unused Bundled Library** | Fig. 14 caption claims best Stocks $(\alpha, \beta) = (9\mathrm{e}{-3}, 9\mathrm{e}{-4})$. | `stock_regular.sh` passes `--w_kl .009 --w_pred_prior .03` (different values); `TorchDiffEqPack/` (14 files, 2,545 L) is dead vendored code; `visualization_metrics.py:118, 137` still prints `'VKAE (Ours)'`. | Repro scripts do not match Fig. 14's claimed optimal `(α, β)` pair. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Core Continuous Unconditional Benchmark (`P01_uncond_ts_w24`: Sines, Stocks, Energy, MuJoCo)
1. **Does DISB need `P01`'s exact `NO_HOLDOUT_POPULATION` split ($W = 24$) for a fair head-to-head comparison against TimeVAE and KoVAE?**
   * **Yes — for matched `P01` comparison on `Sines`, `Stocks` (`3,685` rows), and `Energy` (`19,735` rows) (plus `ETTh1` where other Category C models overlap).** Both TimeVAE (via KoVAE's Table 1–2 benchmark & clean `abudesai/timeVAE` model) and KoVAE belong directly to our shared **`P01`** unconditional continuous $W=24$ pipeline alongside `Diffusion-TS`, `TimeBridge`, `FlowTS`, `PaD-TS`, `ImagenTime`, `Robust SBTS`, and `TimeGAN`. A **single DISB run per `P01` dataset** yields a valid matched comparison against both VAE models and all 7+ other `P01` generators when scored through `P01`'s single canonical `evaluate.py` (Context-FID, Correlational Error, 1-layer GRU Discriminative & Predictive MAE under matched ordering).
   * **No — for TimeVAE's suffix-truncation `100%..2%` protocol, UCI `air` (`-200` sentinels), `stockv` (`VRNT`), KoVAE's unshipped `MuJoCo`, `Nonlinear Pendulum`, and `ERA5` weather appendix.** None of those have reproducible end-to-end official pipelines (TimeVAE's suffix sweep suffers severe in-sample `Original` memorization and raw-logit discriminator thresholding; KoVAE's `MuJoCo`, `Pendulum`, and `ERA5` lack data/runners in `azencot-group/KoVAE`).
2. **Methodological flaws in upstream pipelines requiring a clean, leak-free DISB evaluation variant:**
   * *Chronological Reversal (`KoVAE` `utils_data.py:133, 175`):* Disable `[::-1]` flipping on already-ascending `stock_data.csv` and `energy_data.csv` (or report both `P01`-matched legacy order and strictly ascending order).
   * *Energy Duplicate-Noise Target (`rv1 == rv2`):* Under TimeGAN's legacy last-column predictor (`predictive_metrics.py:99`), predicting `rv2` (i.i.d. Uniform `[0, 1]` noise) caps `Original` MAE at `0.250`, masking genuine dynamical fidelity. In Paper 4's clean `P01` variant, drop `rv1, rv2` (26 physical channels) or evaluate multi-feature / physical-target (`Appliances`) predictive MAE alongside legacy 28-channel `P01` scores.
   * *Per-Timestep Scaler Distortion (`TimeVAE` `data_utils.py:104`):* Replace `np.min(data, 0)` per-`(t, d)` scaling with standard per-feature `(1, 1, D)` scaling fitted strictly on training sequences.
   * *Overlapping-Window Population Leakage (`NO_HOLDOUT_POPULATION`):* Because overlapping $W=24$ sliding windows share 23/24 consecutive timesteps across the population, complement matched `P01` evaluation with a clean **`CHRONOLOGICAL_SPLIT`** (e.g., 80%/20% temporal holdout on `Stocks` and `Energy` with train-only scalers) so DISB demonstrates genuine out-of-sample temporal generalization.
   * *Irregular 30%/50%/70% Leak-Free Protocol (if irregular ablation is run):* Fit scalers strictly on **observed (unmasked)** values only (fixing KoVAE `utils_data.py:176` pre-masking leakage), fix `batch_size = N_obs` KL attenuation (`run_irregular.py:154-157`), and evaluate using a single documented canonical irregular predictive evaluator.
3. **Exact DISB WindowAxial Packing Contract:**
   * **`P01` Regular Continuous Unconditional (`Sines`, `Stocks`, `Energy`, `ETTh1`):**
     * Window length `W = 24`; static attributes `p = 0`; continuous dynamic channels `q = 5` (`Sines`), `6` (`Stocks`), `28` (legacy `Energy`) / `26` (clean `Energy` dropping `rv1, rv2`), `7` (`ETTh1`).
     * Active mask: all-ones $m = \mathbf{1}_{W}$; supplied design $D = \{0, 1, \dots, 23\}$ (normalized within-window time index).
     * Codec & Encoder: train-only per-feature continuous codec (standard/quantile or `[0, 1]` MinMax matched to `P01`), WindowAxial continuous encoder; single continuous dynamic blockwise recoupling group (`[all q channels]`, or `[OHLCV prices | Volume]` on Stocks and `[Appliances+lights | T/RH sensors | weather]` on Energy).
     * Sampling mode: **unconditional joint synthesis** (direct paired/unconditional training; no frozen-network SMC needed).
   * **Optional Irregular `30%/50%/70%` Conditional/Completion Variant (matching KoVAE irregular tasks):**
     * Same `(W=24, p=0, q)` packing with observation mask $m_{t,c} \in \{0, 1\}$ supplied explicitly; train-only observed-value scaler; supports either direct masked training or **frozen-network SMC (Algorithm 11)** conditioning on observed entries to generate completed regular $W=24$ trajectories from irregular inputs without requiring NCDE interpolation or `torchdiffeq`.
   * *(Not recommended as primary Paper 4 pipelines: if `ERA5` spatial weather were ever revisited cleanly, it would use `W=120, p=2` static spatial coords `(lat, lon)`, `q=1` temperature in K, `m = 1_{120}`, with a **spatiotemporal** holdout rather than KoVAE's single-4-month pure spatial interpolation split.)*

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Paper, Dataset, Task`) | Verdict | Strict Evidence, Provenance & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **TimeVAE (`arXiv:2111.08095v3`) — Paper Tables 1–3 Exact Replication (`sines`, `stockv`, `energy`, `air` × `100..2%`) via `syntheticdatagen@139d63f1` / `timeVAE@9914576b`** | **`BLACK_BOX_AVOID`** | (1) **Severe paper-vs-code evaluator contradictions** in `syntheticdatagen@139d63f1`: predictive score uses custom 2-layer causal `Conv1D` (`predictive_metrics3.py:277-306`, `abu_testing.ipynb` cell 9) instead of claimed 2-layer LSTM / TimeGAN GRU, with pure in-sample `Original` memorization causing Energy `0.229 → 0.106`; discriminative score thresholds **raw logits at `> 0.5`** (`discriminative_metrics2.py:30, 166`) and asymmetrically rescales `vae_conv_I` only; `+/-` is 95% $t$-CI over 5 eval runs on 1 seed. (2) **Corrupted/mismatched datasets**: `air` has 13 dims (not 15) with `13.75%` raw `-200` sentinels; `sines` shares 1 scalar `freq` across 10k samples and spans `[-1, 2]`; `stockv` is 15.67-yr `VRNT` (not 10-yr). (3) `syntheticdatagen` has no root LICENSE or unified `requirements.txt` (mixes TF1 & TF2); `timeVAE@9914576b` has zero evaluators/baselines and broken `requirements.txt`. |
| **TimeVAE (`arXiv:2111.08095v3`) — Interpretable TimeVAE (Trend & Seasonality Blocks, §3.4, Figs. 2–3)** | **`BLACK_BOX_AVOID`** | Never empirically evaluated in the paper (§6 defers to future work); `SeasonalLayer` (`timevae.py:105`) calls `K.stack` which fails under `requirements.txt`'s pinned `tensorflow==2.16.1` (Keras 3). |
| **TimeVAE (`abudesai/timeVAE@9914576b`, MIT) — Standalone Model Reuse on Canonical `P01_uncond_ts_w24` (`Sines`, `Stocks`, `Energy`, `ETTh1`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Clean, compact MIT-licensed Keras model (`src/vae/timevae.py`, `vae_conv_model.py`; 12/12 `.py` `ast.parse` OK; trains in minutes on 1 GPU). Requires 4 small, fully documented fixes: (1) unpin incompatible `pandas==1.3.4` & pin `tensorflow==2.15.*` (or replace 3 Keras 3 API calls `backend.random_normal`/`K.stack`/`get_shape`); (2) fix dead callback monitor `"total_loss"` → `"loss"` (`vae_base.py:53`); (3) bypass per-`(t, d)` `MinMaxScaler` (`data_utils.py:104`) and 10% discarded `valid_data` (`vae_pipeline.py:35`) by feeding `P01` canonical normalized banks; (4) score via `P01` canonical `evaluate.py`. |
| **KoVAE (`arXiv:2310.02619v2`, `azencot-group/KoVAE@bf8cc95d`) — Regular `Sines` & `Stocks` Unconditional Generation (Tables 1–2, 6–7, Fig. 11)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Official PyTorch trainer (`run_regular.py`), launch scripts (`sine_regular.sh`, `stock_regular.sh`), shipped `datasets/stock_data.csv` (`3,685×6`), `sine_data_generation`, and PyTorch `metrics/discriminative_torch.py` all exist and pass `ast.parse` (33/33 OK), with no custom C++/CUDA extensions. Requires small documented fixes: (1) strip unused `neptune`/`tensorflow` imports (`run_regular.py:4-5, 57, 118`); (2) replace hardcoded `.cuda()` with `.to(device)` (`kovae.py:231-250`); (3) replace uncalled TF1-compat `predictive_metrics.py` with `P01` canonical `evaluate.py`; (4) harmonize `[::-1]` reverse-time flip (`utils_data.py:133`) & `sine` frequency formula (`utils_data.py:96-106`) for clean `P01` alignment. *(Note: No `LICENSE` file in repo; note paper-vs-code reality that `Ct_prior` is training regularizer only.)* |
| **KoVAE (`azencot-group/KoVAE@bf8cc95d`) — Regular `Energy` Unconditional Generation (Tables 1–2, 6–7, Fig. 11)** | **`ALMOST_SURELY_REPRODUCIBLE`** | `datasets/energy_data.csv` (`19,735×28`) and `run_regular.py --dataset energy` exist and run with the same small fixes as Regular Stocks/Sines, PLUS supplying the hidden/latent dimensions reverse-engineered from Table 5 (`--hidden_dim 48 --z_dim 24`) and tuning/documenting omitted `w_kl`/`w_pred_prior` (and harmonizing `[::-1]` flip & `rv1==rv2` in clean `P01`). |
| **KoVAE (`azencot-group/KoVAE@bf8cc95d`) — Irregular `30%/50%/70%` `Stocks` & `Energy` Generation (Tables 3, 8–10, Figs. 2, 12–13)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Core NCDE (`models/neuralCDE.py` + bundled `controldiffeq` + `torchdiffeq`), `run_irregular.py`, and shipped CSVs exist, but require small documented patches: (1) fix crash `from utils.utils_data2` → `utils.utils_data` (`run_irregular.py:15`); (2) remove unused `neptune`/`tf` and hardcoded `.cuda()` (`utils_data.py:215, 217`, `kovae.py:231-250`); (3) fix pre-masking scaler leak (`utils_data.py:176`) and `batch_size = N_obs` KL attenuation bug (`run_irregular.py:154-157`, `kovae.py:188, 204`) in clean variant; (4) supply omitted per-dataset `(w_kl, w_pred_prior)` and external canonical irregular predictive evaluator (GT-GAN's irregular predictor is absent). |
| **KoVAE (`azencot-group/KoVAE@bf8cc95d`) — Irregular `30%/50%/70%` `Sines` Generation (Tables 3, 8–10)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Same patches as Irregular Stocks/Energy **plus** fixing the broken `sine` branch in `TimeDataset_irregular` (`utils_data.py:185-204`, where 3D `list` crashes on `.shape` and `time` is undefined). |
| **KoVAE (`azencot-group/KoVAE@bf8cc95d`) — `MuJoCo` Regular & Irregular `30%/50%/70%` (Tables 1–3, 5–10)** | **`BLACK_BOX_AVOID`** | Zero `MuJoCo` data or simulation generator in repo; `real_data_loading` rejects `'mujoco'` (`assert`, `utils_data.py:123`); `TimeDataset_irregular` immediately crashes with `KeyError: 'train_X'` on empty cache dir (`utils_data.py:179-184`); unshipped GT-GAN irregular predictive evaluator. |
| **KoVAE (`azencot-group/KoVAE@bf8cc95d`) — `Nonlinear Pendulum` Physics-Constrained Generation (§5.2, Figs. 3–4)** | **`BLACK_BOX_AVOID`** | Only orphan uncalled helper functions exist (`pendulum_nonlinear` at `utils_data.py:41-73` with `g=9.81` vs. paper `9.8`; `eig_loss` at `losses.py:14-29`); zero training runner, zero sample count `N`, zero `eig_loss` weight, zero spectrum/t-SNE evaluation scripts. |
| **KoVAE (`azencot-group/KoVAE@bf8cc95d`) — `ERA5` Conditional Weather Generation (App. G, Figs. 6–10)** | **`BLACK_BOX_AVOID`** | Completely absent from repository: zero ERA5 data, zero spatial conditioning MLP code (`p(z\|s), p(x\|z, s)`), zero 80/20 spatial split script, zero quantitative metrics. |
| **KoVAE (`azencot-group/KoVAE@bf8cc95d`) — `no GRU` Ablation (Table 4), $(\alpha,\beta)$ Sweep (Fig. 14) & All 10+ Baselines (Tables 1–3)** | **`BLACK_BOX_AVOID`** | Zero `no GRU` ablation model, zero baseline implementations, and zero grid-search scripts exist in the repository (`α=0` ablation alone can be run via `--w_pred_prior 0`). |
