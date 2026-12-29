# Paper Audit: TSDiff (`25_tsdiff`)

* **Paper ID:** `25_tsdiff` (Category C, Roster #25)
* **Title:** *Predict, Refine, Synthesize: Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting*
* **arXiv Version Audited:** `arXiv:2307.11494v3` (`cs.LG`, cross-listed `cs.AI`, `stat.ML`; v1: `2023-07-21`, v3: `2023-11-22`)
* **Venue:** 37th Conference on Neural Information Processing Systems (**NeurIPS 2023**)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repo `amazon-science/unconditional-time-series-diffusion` (`main`, commit `3eafeffdffefd4d2f5344ac63e5627a746c331a3`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2307.11494v3.pdf`, `tex_src/main.tex`, `tex_src/math_commands.tex`, `tex_src/neurips_2023.sty`, `tex_src/neurips/sections/*.tex`, `tex_src/neurips/includes/*.tex`, and `tex_src/neurips/graphs/*`). No GitHub repositories or external web resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `kollovieh2023predict`).
* **Authors:** Marcel Kollovieh$^{2*\dagger}$, Abdul Fatir Ansari$^{1*}$, Michael Bohlke-Schneider$^1$, Jasper Zschiegner$^1$, Hao Wang$^1$, Yuyang Wang$^1$ ($^*$Equal contribution; $^\dagger$Work conducted during an internship at Amazon).
* **Corresponding Author:** Abdul Fatir Ansari (`ansarnd@amazon.de`).
* **Affiliations:** $^1$AWS AI Labs; $^2$Technical University of Munich.
* **Venue & Formatting Provenance:** Compiled PDF (`2307.11494v3.pdf`, 24 pages: 10 pages main body + 4 pages references + 10 pages appendix) uses `\usepackage[final]{neurips_2023}` (`neurips_2023.sty`), printing the official page-1 camera-ready footer **`37th Conference on Neural Information Processing Systems (NeurIPS 2023).`** and left-margin stamp `arXiv:2307.11494v3 [cs.LG] 22 Nov 2023`.
* **Abstract Provenance Check (`arxiv_meta.xml` vs. `2307.11494v3.pdf`):** **Exact match** (modulo LaTeX `---` em-dash vs. `--` and `\emph{}` italics).
* **Paper-Claimed Code, Baseline & Dataset URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model & Experiment Code (`arxiv_meta.xml` comment & Section 4, p. 6 fn. 4):** `https://github.com/amazon-science/unconditional-time-series-diffusion` (no license stated in paper).
  * **External Baseline Implementations (Appendix B.4, pp. 21–22 fns. 13–15):**
    * `CSDI`: `https://github.com/ermongroup/CSDI`
    * `TimeVAE`: `https://github.com/abudesai/timeVAE`
    * `TimeGAN`: `https://github.com/jsyoon0823/TimeGAN`
    * Other baselines use standard libraries without dedicated repo footnotes: R `forecast` package (`ARIMA`, `ETS`), `scikit-learn` (`Linear`), and `GluonTS` (`DeepAR`, `MQ-CNN`, `DeepState`, `Transformer`, `TFT`).
  * **Dataset Source URLs (Appendix B.1, p. 16 fns. 5–12; all loaded via GluonTS preprocessed datasets):**
    * `Solar`: `https://www.nrel.gov/grid/solar-power-data.html`
    * `Electricity`: `https://archive.ics.uci.edu/ml/datasets/ElectricityLoadDiagrams20112014`
    * `Traffic`: `https://zenodo.org/record/4656132`
    * `Exchange`: `https://github.com/laiguokun/multivariate-time-series-data`
    * `M4`: `https://github.com/Mcompetitions/M4-methods/tree/master/Dataset`
    * `KDDCup`: `https://zenodo.org/record/4656756`
    * `UberTLC`: `https://github.com/fivethirtyeight/uber-tlc-foil-response`
    * `Wikipedia`: `https://github.com/mbohlkeschneider/gluon-ts/tree/mv_release/datasets`

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **TSDiff** is a **task-agnostic, unconditionally trained discrete-time Denoising Diffusion Probabilistic Model (DDPM)** (Ho et al., 2020) trained per dataset to learn the unconditional marginal density $p_\theta(\mathbf{y})$ over fixed-length **univariate** time-series windows $\mathbf{y} \in \mathbb{R}^L$ ($L = \text{Context Length} + \text{Prediction Length}$).
  * **Transported object:** Continuous real-valued lagged sequence tensors $\mathbf{x}^t \in \mathbb{R}^{L \times C}$, constructed by appending $C - 1$ lagged copies of the univariate time series along the channel dimension so historical context beyond $L$ timesteps can be injected without increasing $L$ (Section 3, p. 4). Output shape matches input shape $\mathbb{R}^{L \times C}$.
  * **Forward / Reverse Diffusion Schedule (Section 2.1 & Appendix B.3 Table 6):**
    * $T = 100$ discrete diffusion steps; linear noise schedule from $\beta_1 = 0.0001$ to $\beta_{100} = 0.1$.
    * Standard DDPM simplified noise-prediction ($\bm{\epsilon}$-prediction) objective: $\mathbb{E}_{\mathbf{y}, \bm{\epsilon}, t}\left[\|\bm{\epsilon}_\theta(\mathbf{x}^t, t) - \bm{\epsilon}\|^2\right]$ (Eq. 5).
    * No conditioning masks, target masks, or auxiliary guidance networks are used during training.
* **Backbone Architecture (Section 3, Figure 2, Appendix B.3 Table 6):**
  * Modified **DiffWave** (Kong et al., 2020) / **SSSD** (Alcaraz & Strodthoff, 2023) backbone replacing dilated convolutions with **Structured State Space (S4)** layers (Gu et al., 2021) along the time axis and `Conv1x1` projections along the channel axis:
    1. *Input projection:* `Conv1x1` $\to$ `ReLU`.
    2. *Time-step embedding:* 128-dimensional sinusoidal positional embedding (Vaswani et al., 2017) $\to$ `Conv1x1` $\to$ `Swish` $\to$ `Conv1x1` $\to$ `Swish`, injected into each residual block via a block-specific `Conv1x1` and element-wise addition.
    3. *Residual Stack:* **$3$ residual layers** with **$64$ residual channels** (`Table 6`). Each block applies: `+` (with time embedding) $\to$ `S4` layer $\to$ gated activation (`Sigmoid` $\odot$ `tanh`) $\to$ split into two `Conv1x1` heads (residual add-back + skip output).
    4. *Output head:* Sum of all 3 block skip outputs $\to$ `Conv1x1` $\to$ `ReLU` $\to$ `Conv1x1` $\to \bm{\epsilon}_\theta(\mathbf{x}^t, t)$.
    5. *Dataset-dependent skip connection:* Appendix B.3 (p. 17) adds an input-to-output skip connection *"for some datasets as we observed improvements in the validation performance"* (neither illustrated in Figure 2 nor enumerated by dataset).
  * **Conditional Baseline (`TSDiff-Cond`, Figure 9 & Appendix B.4):** Identical hyperparameters and lags to `TSDiff`, adding a conditioning input $\mathbf{c}$ (observed values + observation mask) through a `Conv1x1` layer added **after** the `S4` layer inside each residual block; unlike SSSD, it uses only one `S4` layer per block (before conditioning addition) and computes the diffusion MSE loss over the **entire** sequence rather than unobserved timesteps only.
* **Inference Scheme 1 — Observation Self-Guidance (`Predict`, Section 3.1 & Algorithm 1):**
  * Repurposes the unconditional model $p_\theta(\mathbf{y})$ at inference time to sample $p_\theta(\mathbf{y}_{\mathrm{ta}} \mid \mathbf{y}_{\mathrm{obs}})$ for arbitrary observed index sets $\mathrm{obs} \subset \{1, \dots, L\}$ (standard forecasting or forecasting with missing context) via Bayes' rule score decomposition (Eqs. 8–10):
    $$p_\theta(\mathbf{x}^{t-1} \mid \mathbf{x}^t, \mathbf{y}_{\mathrm{obs}}) = \mathcal{N}\!\left(\mathbf{x}^{t-1};\; \mu_\theta(\mathbf{x}^t, t) + s\sigma_t^2 \nabla_{\mathbf{x}^t} \log p_\theta(\mathbf{y}_{\mathrm{obs}} \mid \mathbf{x}^t),\; \sigma_t^2 \mathbf{I}\right).$$
  * Uses DDIM-style one-step clean prediction $\hat{\mathbf{y}} = f_\theta(\mathbf{x}^t, t) = \frac{\mathbf{x}^t - \sqrt{1 - \bar{\alpha}_t}\bm{\epsilon}_\theta(\mathbf{x}^t, t)}{\sqrt{\bar{\alpha}_t}}$ (Eq. 12) to parameterize the likelihood $p_\theta(\mathbf{y}_{\mathrm{obs}} \mid \mathbf{x}^t)$ and computes $\nabla_{\mathbf{x}^t} \log p_\theta(\mathbf{y}_{\mathrm{obs}} \mid \mathbf{x}^t)$ via **automatic differentiation back through $\bm{\epsilon}_\theta$**:
    1. **Mean Square Self-Guidance (`TSDiff-MS`):** Multivariate Gaussian likelihood $p_\theta(\mathbf{y}_{\mathrm{obs}} \mid \mathbf{x}^t) = \mathcal{N}(\mathbf{y}_{\mathrm{obs}} \mid f_\theta(\mathbf{x}^t, t), \mathbf{I})$ (Eq. 11) $\Rightarrow$ MSE guidance on observed entries; fixed guidance scale $s = 4/32$ across all datasets (selected from $\{2/32, 3/32, 4/32, 5/32\}$).
    2. **Quantile Self-Guidance (`TSDiff-Q`):** Asymmetric Laplace likelihood with $b = 1$ and asymmetry parameter $\kappa \in (0, 1)$ (Eq. 13) $\Rightarrow$ pinball/quantile-loss guidance; uses evenly spaced quantile levels $\kappa \in (0, 1)$ across the 100 generated sample paths; per-dataset scale $s \in \{1, 2, 4, 8\}$ (Table 7: `Exchange=8, Solar=8, Electricity=4, Traffic=4, M4=2, KDDCup=1, UberTLC=2, Wikipedia=2`).
  * Self-guidance acts as a **soft constraint** on $\mathbf{y}_{\mathrm{obs}}$; diffused context values are not hard-clamped to observations (illustrated in Figure 5).
* **Inference Scheme 2 — Prediction Refinement (`Refine`, Section 3.2 & Algorithm 2):**
  * Refines initial forecasts $g(\mathbf{y}_{\mathrm{obs}})$ from any black-box base forecaster $g$ **directly in data space** by combining $\tilde{\mathbf{y}} = \text{Combine}(\mathbf{y}_{\mathrm{obs}}, g(\mathbf{y}_{\mathrm{obs}}))$ and sampling from or minimizing the regularized energy function (Eq. 15):
    $$E_\theta(\mathbf{y}; \tilde{\mathbf{y}}) = -\log p_\theta(\mathbf{y}) + \lambda \mathcal{R}(\mathbf{y}, \tilde{\mathbf{y}}), \qquad \lambda = 1.$$
  * Iteratively updates $\mathbf{y}_{(0)} = \tilde{\mathbf{y}}$ for **$N = 20$ iterations** via overdamped Langevin Monte Carlo (**LMC**, $\gamma > 0$) or deterministic gradient descent (**ML**, $\gamma = 0$) (Eq. 16): $\mathbf{y}_{(i+1)} = \mathbf{y}_{(i)} - \eta \nabla_{\mathbf{y}_{(i)}} E_\theta(\mathbf{y}_{(i)}; \tilde{\mathbf{y}}) + \sqrt{2\eta\gamma}\xi_i$, with regularizer $\mathcal{R} \in \{\text{MS}, \text{Q}\}$ (`LMC-MS`, `LMC-Q`, `ML-MS`, `ML-Q`).
  * **Single-Step Representative-Step ELBO Approximation (Eqs. 18–19):** Approximates $-\log p_\theta(\mathbf{y}) \approx \mathbb{E}_{\bm{\epsilon}, t}[\|\bm{\epsilon}_\theta(\mathbf{x}^t, t) - \bm{\epsilon}\|^2]$ using a **single** precomputed dataset-specific **representative step $\tau$** whose mean training loss best matches the step-averaged loss (computed once post-training on 1,024 random training windows, taking $\approx 13$ s on a Tesla T4 GPU; see Figure 7 for exact $\tau \in [15, 37]$).
* **Training Hyperparameters (Appendix B.3 Table 6):**
  * Optimizer: `Adam`, learning rate `1e-3`, gradient clipping `0.5`, batch size `64`, `1,000` epochs with `128` batches per epoch (`8,192` windows/epoch; `8,192,000` total window presentations).
* **Sequence Length & Extrapolation Contract:**
  * Fixed window length $L$ per frequency: **`L = 360`** (15 days) for all 6 hourly datasets and **`L = 390`** (~13 months) for both daily datasets (`Table 5`, Appendix B.1).
  * Unconditional generation (`Synthesize`) produces fixed-length $L$ univariate windows only; forecasting and refinement operate strictly within the fixed `(Context Length, Prediction Length)` partition summing to $L$ (with extra historical horizon optionally fed via $C - 1$ lag channels). No autoregressive multi-window rollout or arbitrary-length extrapolation beyond $L$ is evaluated.
  * Univariate only (multivariate support is mentioned only as hypothetical future work via a cross-feature Transformer layer after S4, Section 3 p. 4).
* **Parameter Count:** **Not reported anywhere in the paper** (for `TSDiff`, `TSDiff-Cond`, or any baseline).
* **NFE / Forward & Backward Passes:**
  * **Unconditional Synthesis (`Synthesize`):** **$T = 100$ forward NFEs** per synthetic window (reverse diffusion $t = 100 \to 1$, no guidance backprop).
  * **Observation Self-Guidance (`Predict`):** **$T = 100$ forward + 100 backward passes** through $\bm{\epsilon}_\theta$ per sample path (because $\nabla_{\mathbf{x}^t} \log p_\theta(\mathbf{y}_{\mathrm{obs}} \mid \mathbf{x}^t)$ differentiates through $\bm{\epsilon}_\theta(\mathbf{x}^t, t)$ at every step $t$), multiplied by `100` sample paths per test window for CRPS evaluation. Table 8 (`Exchange`) measures this gradient overhead as **+23.4% to +23.7% wall-clock inference time** over `TSDiff-Cond` (`201.08 s` for `TSDiff-MS` and `201.67 s` for `TSDiff-Q` vs. `162.97 s` for `TSDiff-Cond`).
  * **Prediction Refinement (`Refine`):** **$N = 20$ forward + 20 backward passes** through $\bm{\epsilon}_\theta$ (evaluated at single fixed diffusion step $\tau$) per sample trajectory — **5× fewer steps** than 100-step reverse diffusion.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (8 Tables Total: 4 Empirical Tables in Main Body + 4 Experimental/Timing Tables in Appendix)

All 8 compiled tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (82 data rows total across 8 files; missing cells preserved verbatim as `-`, never filled with `0`):

| Table # | CSV File | PDF Location | LaTeX Label | Rows (Data) | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 4.1, p. 7 | `tab:forecasting_results` | 13 | Standard forecasting CRPS (mean ± std, 3 runs) for 13 methods × 8 GluonTS datasets. Contains 5 unexplained `-` cells (`ARIMA`: Electricity/Traffic/Wikipedia; `MQ-CNN`: Traffic; `DeepState`: KDDCup). Bold = best, underline = 2nd best (all highlights verified mathematically consistent). |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 4.1, p. 8 | `tab:missing_values` | 6 | Missing-values forecasting CRPS (`RM`, `BM-B`, `BM-E`; 50% context masked) for `TSDiff-Cond` vs. `TSDiff-Q` on 6 datasets (`M4` and `Wikipedia` excluded). |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 4.2, p. 8 | `tab:refinement` | 20 | Refinement CRPS for 4 base models (`Seasonal Naive`, `Linear`, `DeepAR`, `Transformer`) × 5 settings (`Base`, `LMC-MS`, `LMC-Q`, `ML-MS`, `ML-Q`) × 8 datasets. Bold = best, underline = 2nd best (verified consistent; ties for 1st omit underline). `Base` rows match Table 1 verbatim. |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | Sec. 4.3, p. 9 | `tab:tstr` | 12 | TSTR synthetic-data CRPS for 3 downstream forecasters (`Linear (LPS)`, `DeepAR`, `Transf.`) × 4 training sources (`Real`, `TimeVAE`, `TimeGAN`, `TSDiff`) × 8 datasets. Bold = best among the 3 synthetic generators (verified consistent). `Real` rows match Table 1 verbatim. |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | App. B.1, p. 16 | `tab:dataset-details` *(also `tab:datasets`)* | 8 | Overview of all 8 GluonTS datasets: GluonTS name, Train Size, Test Size, Domain, Freq., Median Seq. Length, Context Length, Prediction Length. |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | App. B.3, p. 17 | `tab:hyperparameters` | 12 | Training and diffusion hyperparameters of `TSDiff` (LR, Adam, batch size 64, 1000 epochs, grad clip 0.5, 3 residual layers, 64 channels, 128 time emb., $T=100$, linear $\beta \in [0.0001, 0.1]$). |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | App. B.3, p. 18 | `tab:scales` | 8 | Selected quantile self-guidance scale $s \in \{1, 2, 4, 8\}$ per dataset (note dataset ordering starts with `Exchange`). |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | App. B.3, p. 19 | `tab:inference-time` | 3 | Wall-clock inference time (seconds) on `Exchange` for `TSDiff-Cond` (`162.97`), `TSDiff-MS` (`201.08`), and `TSDiff-Q` (`201.67`). |

#### Figures (17 Compiled Figures Covering 24 PDF Files + 1 Unused PNG Asset = 25 Graphic Files Total)

Full inspection, caption/text separation, visual discrepancy checks, and exact vector-extracted data tables (for Figures 7 and 8 and unused `CRPS.png`) are documented in [`figures_paper.md`](figures_paper.md):

* **Main Body (3 Figures):** Figure 1 (`whole_compressed_bluesr.pdf`, p. 2 — 3-task overview), Figure 2 (`guidance_camereaready.pdf`, p. 4 — self-guidance & TSDiff architecture), Figure 3 (`forecasts.pdf`, p. 7 — `TSDiff-Q` forecast examples on `Electricity`, `KDDCup`, `Exchange`).
* **Appendix A & B (6 Figures / 13 PDFs):** Figure 4 (`Unnorm.pdf`, p. 15 — Asymmetric Laplace PDF/NLL heatmaps), Figure 5 (`forecasts-context.pdf`, p. 18 — full-context diffused curves), Figure 6 (`missing_values.pdf`, p. 19 — `RM`/`BM-B`/`BM-E` schematic), Figure 7(a–h) (`*-repstep.pdf`, 8 PDFs, p. 20 — per-step diffusion losses & representative steps $\tau \in [15, 37]$), Figure 8 (`ref-vs-iter.pdf`, p. 20 — relative CRPS vs. refinement iterations on `Solar`), Figure 9 (`conditional.pdf`, p. 21 — `TSDiff-Cond` architecture).
* **Appendix C (8 Figures / 8 PDFs):** Figures 10–17 (`*-samples.pdf`, pp. 22–24 — 5×4 qualitative comparisons of `Real`, `TSDiff`, `TimeGAN`, `TimeVAE` across all 8 datasets).
* **Unused Graphic Asset (1 PNG):** `tex_src/neurips/graphs/CRPS.png` (uncompiled 5×6 ablation heatmap of CRPS vs. `Number of Samples ∈ {4, 8, 16, 32, 64}` and `Gradient Scale ∈ {1/32..6/32}`).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (8 Univariate GluonTS Benchmarks — Table 5, Appendix B.1 p. 16)

| Dataset | GluonTS Name | Train Size (# Series) | Test Size (# Eval Windows) | Rolling Windows / Series (`Test / Train`) | Domain | Freq. | Median Seq. Length | Context Length | Prediction Length | Window Length $L$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Solar** | `solar_nips` | 137 | 959 | 7× | $\mathbb{R}^+$ | H | 7,009 | 336 | 24 | 360 |
| **Electricity** | `electricity_nips` | 370 | 2,590 | 7× | $\mathbb{R}^+$ | H | 5,833 | 336 | 24 | 360 |
| **Traffic** | `traffic_nips` | 963 | 6,741 | 7× | $(0, 1)$ | H | 4,001 | 336 | 24 | 360 |
| **Exchange** | `exchange_rate_nips` | 8 | 40 | 5× | $\mathbb{R}^+$ | D *(see Anomaly #13)* | 6,071 | 360 | 30 | 390 |
| **M4** | `m4_hourly` | 414 | 414 | 1× | $\mathbb{N}$ | H | 960 | 312 | 48 | 360 |
| **KDDCup** | `kdd_cup_2018_without_missing` | 270 | 270 | 1× | $\mathbb{N}$ | H | 10,850 | 312 | 48 | 360 |
| **UberTLC** | `uber_tlc_hourly` | 262 | 262 | 1× | $\mathbb{N}$ | H | 4,320 | 336 | 24 | 360 |
| **Wikipedia** | `wiki2000_nips` | 2,000 | 10,000 | 5× | $\mathbb{N}$ | D | 792 | 360 | 30 | 390 |

#### Preprocessing, Scaling, Window Slicing & Post-Processing
* **GluonTS Preprocessed Benchmarks:** All 8 datasets are loaded via GluonTS (`Alexandrov et al., 2020`) with predefined train/test partitions, frequencies, and prediction lengths (Appendix B.1, p. 16).
* **Random Window Slicing:** Training sequences of length $L = 360$ (hourly, 15 days) or $L = 390$ (daily, ~13 months) are created by slicing the GluonTS training time series at random timesteps (Appendix B.1, p. 16). Each epoch consists of 128 batches × 64 sequences = 8,192 sliced windows (Appendix B.3, p. 17).
* **Mean Scaling & Inverse Rescaling (Appendix B.3, p. 17):** Uses the GluonTS **Mean Scaler**, normalizing each series individually by the mean absolute value of its observed context:
  $$\mathbf{y}_{\mathrm{obs}}^{\mathrm{norm}} = \frac{\mathbf{y}_{\mathrm{obs}}}{\mathrm{mean}(\mathrm{abs}(\mathbf{y}_{\mathrm{obs}}))}, \qquad \mathbf{y}_{\mathrm{ta}} = \mathbf{y}_{\mathrm{ta}}^{\mathrm{norm}} \cdot \mathrm{mean}(\mathrm{abs}(\mathbf{y}_{\mathrm{obs}})).$$
  *(Note: The paper does not specify how normalization behaves during unconditional training/generation where there is no obs/ta split, nor whether zero-mean-abs windows in sparse datasets like `Solar` or `UberTLC` use an additive $\epsilon$ or default scale floor, nor whether `Linear` ridge regression applies mean scaling.)*
* **Lag Features:** Section 3 (p. 4) appends $C - 1$ lagged versions of the univariate series along the channel dimension ($\mathbf{x}^t \in \mathbb{R}^{L \times C}$). **Exact lag offsets and channel count $C$ are not stated in the paper.**
* **Missing-Value Masking (Section 4.1 & Appendix B.3):** Masks 50% of the context window timesteps (e.g., 168 of 336 on `Solar`) at inference time under three masks: Random Missing (`RM`), Blackout Missing at Beginning (`BM-B`, first 50% of context), and Blackout Missing at End (`BM-E`, final 50% of context). Observation self-guidance imputes both missing context and forecast horizon simultaneously, but CRPS is scored **only on the forecast horizon**.

#### Split Topology & Authors' Exact Motivation
1. **Standard Forecasting & Refinement (Tables 1 & 3) — `CHRONOLOGICAL_ROLLING_WINDOW` (GluonTS Pre-Split):**
   * Uses standard GluonTS chronological train/test splits where the test set extends each training series forward in time into `1` (`M4`, `KDDCup`, `UberTLC`), `5` (`Exchange`, `Wikipedia`), or `7` (`Solar`, `Electricity`, `Traffic`) chronological rolling forecast windows (`Test Size = k × Train Size`, Table 5).
   * **Per-dataset training regime (Section 1 p. 2 fn. 3):** *"Note that in contrast to meta-learning and foundation models literature, we train models per dataset and only vary the inference task, e.g., forecasting with different missing value scenarios."*
   * **Validation split:** Appendix B.3 (pp. 17–18) states that input-to-output skip connections and self-guidance scales $s$ were selected *"on the basis of the validation performance"*, **without describing how the validation split is carved from the GluonTS training set**.
2. **Missing-Values Forecasting (Table 2, 6 datasets) — `CHRONOLOGICAL_TAIL_HOLDOUT` (Anti-Leakage Tail Exclusion):**
   * Before training `TSDiff` (and `TSDiff-Cond`) for the missing-value experiment, a contiguous tail segment is removed from the end of each training time series so that the historical context window presented during test-time masking was never seen during training.
   * **Authors' Exact Motivation (verbatim):**
     * Section 4.1 (p. 7): *"We removed a segment equal to the context window from the end of the training time series **to ensure that the model is not trained on this section.**"*
     * Appendix B.3 (p. 18): *"To ensure that TSDiff did not train on the timesteps that would be masked during inference, we excluded a window of length equal to $L$ (context length + prediction length) from the end of the training time series. Consequently, the M4 and Wikipedia datasets were excluded from the missing value experiments due to the resulting time series being too short."*
   * *(Note the paper-internal length discrepancy: Sec. 4.1 states removed length = `context length`, whereas App. B.3 states removed length = `L = context + prediction length`; see Anomaly #4.)*
3. **Synthetic Data Utility / TSTR (Table 4) — `TRAIN_ON_SYNTHETIC_TEST_ON_REAL`:**
   * Generative models (`TSDiff`, `TimeVAE`, `TimeGAN`) are trained unconditionally on the real GluonTS training sets and generate synthetic windows of length $L$. Downstream forecasters (`Linear`, `DeepAR`, `Transformer`) are trained exclusively on synthetic windows and evaluated on the real GluonTS chronological test sets.
   * **Authors' Exact Motivation for LPS (Section 4.3, p. 9):** *"In the absence of a standard downstream model (such as the Inception network in the case of images), prior works have proposed different network architectures for the downstream model. This makes the results sensitive to architecture choice, random initialization, and even the choice of deep learning library. Furthermore, training a downstream model introduces additional overhead per metric computation. We propose the Linear Predictive Score (LPS) to address these issues... a ridge regression model is cheap to fit — it can be solved in closed-form, eliminating variance introduced by initialization and training."*

#### Evaluation Protocol (Section 4, Appendix B.2 & Appendix B.4)
* **Primary Metric — Continuous Ranked Probability Score (CRPS, Appendix B.2 p. 17):**
  * Uses the **GluonTS** implementation, approximating $\text{CRPS}(F^{-1}, y) = \int_0^1 2\Lambda_\kappa(F^{-1}(\kappa), y)\,d\kappa$ as the **normalized average quantile loss** (`mean_wQuantileLoss`) over **9 quantile levels** $\{0.1, 0.2, \dots, 0.9\}$ estimated from **`100` sample forecast paths** per test window.
  * **No other forecasting error metric (such as NRMSE, MSE, MAE, or ND separately) is reported** — all empirical performance tables (Tables 1–4) report CRPS exclusively.
* **Synthetic Quality Metric — Linear Predictive Score (LPS, Section 4.3 & Appendix B.2):**
  * Defined as the test CRPS on the real GluonTS test set of a `scikit-learn` Ridge regression model (`alpha = 1.0`, default) trained on **`10,000` synthetic samples** (mapping past `Context Length` steps to future `Prediction Length` steps). For a point forecaster like Ridge regression, CRPS equals the `0.5`-quantile loss (Normalized Deviation).
  * For the `Real` `Linear` baseline (Appendix B.4, p. 21), the same Ridge model (`alpha = 1.0`) is fit on `10,000` randomly sampled real sequences of identical context/prediction length.
  * **Omission:** The number of synthetic samples and covariate/timestamp settings used to train downstream `DeepAR` and `Transformer` in Table 4 are **not specified**.
* **Replicates, Statistical Testing & Random Seeds:**
  * All empirical entries in Tables 1–4 report **mean ± standard deviation over `3` independent runs** (Section 4, p. 6).
  * **No random seeds** are reported anywhere in the paper; **no statistical significance tests** are conducted.
* **Baselines & Software Stack (Appendix B.4, pp. 20–22):**
  * 11 forecasting baselines: `Seasonal Naive`, `ARIMA` (R `forecast`), `ETS` (R `forecast`), `Linear` (`scikit-learn` Ridge, $\alpha=1$), `DeepAR`, `MQ-CNN`, `DeepState`, `Transformer`, `TFT` (all 5 from GluonTS with *"recommended hyperparameters"*), `CSDI` (official GitHub repo adapted to univariate), and `TSDiff-Cond`.
  * 2 generative baselines for TSTR: `TimeVAE` and `TimeGAN` (official GitHub repos with *"recommended hyperparameters"*).
* **Hardware & Runtime Reporting:**
  * Only one GPU specification is named anywhere in the paper: computing the representative step $\tau$ on 1,024 samples took `≈13 s` on a single **Tesla T4 GPU** (Appendix B.3, p. 19).
  * Table 8 (p. 19) compares inference times on `Exchange` (`162.97 s` vs. `201.08 s` vs. `201.67 s`) *"while controlling for aspects such as batch size, number of samples and GPU"*, without disclosing what GPU, batch size, or sample count were used. Training times for TSDiff and baselines are not reported.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **CRITICAL SIGN ERROR in Quantile Self-Guidance Score Equation (Eq. 14, Section 3.1 p. 5):**
   * Eq. (13) writes $p_\theta(\mathbf{y}_{\mathrm{obs}}|\mathbf{x}^t) = \frac{1}{Z} \exp\!\left(-\frac{1}{b}\max\{\kappa(\mathbf{y}_{\mathrm{obs}} - f_\theta), (\kappa-1)(\mathbf{y}_{\mathrm{obs}} - f_\theta)\}\right)$. Setting $b = 1$, $\log p_\theta(\mathbf{y}_{\mathrm{obs}}|\mathbf{x}^t) = -\log Z - \max\{\dots\}$. Yet **Eq. (14) drops the negative sign** and writes $\nabla_{\mathbf{x}^t} \log p_\theta(\mathbf{y}_{\mathrm{obs}}|\mathbf{x}^t) = \nabla_{\mathbf{x}^t} \max\{\kappa \cdot (\mathbf{y}_{\mathrm{obs}} - f_\theta(\mathbf{x}^t, t)), (\kappa - 1) \cdot (\mathbf{y}_{\mathrm{obs}} - f_\theta(\mathbf{x}^t, t))\}$. Plugging Eq. (14) verbatim into Eq. (10) (`+ s σ_t² ∇ log p`) would perform gradient **ascent** on the pinball loss rather than descent! Furthermore, Eqs. (11), (13), and (14) subtract $f_\theta(\mathbf{x}^t, t) \in \mathbb{R}^L$ directly from $\mathbf{y}_{\mathrm{obs}} \in \mathbb{R}^{|\mathrm{obs}|}$ without explicit restriction to indices $\mathrm{obs}$.
2. **CRITICAL SIGN ERROR in Energy-Based Refinement Algorithm (Algorithm 2, Appendix A.2 p. 16 vs. Eq. 16, p. 6):**
   * Eq. (15)–(16) define energy $E_\theta(\mathbf{y}; \tilde{\mathbf{y}}) = -\log p_\theta(\mathbf{y}) + \lambda \mathcal{R}(\mathbf{y}, \tilde{\mathbf{y}})$ and descend $E_\theta$ ($\mathbf{y}_{(i+1)} = \mathbf{y}_{(i)} - \eta \nabla E_\theta + \sqrt{2\eta\gamma}\xi_i$, i.e., **ascent** on $\log p_\theta$). Yet **Algorithm 2** writes $\mathbf{y}_{(i+1)} \gets \mathbf{y}_{(i)} \mathbf{-} \eta \nabla_{\mathbf{y}_{(i)}} \log p_\theta(\mathbf{y}_{(i)}|\tilde{\mathbf{y}}) + \sqrt{2\eta\gamma}\xi_i$ — a minus sign on $\nabla \log p_\theta$, which minimizes conditional log-likelihood instead of maximizing it!
3. **CRITICAL VARIANCE OMISSION in Algorithm 1 & $\sigma_t$ vs. $\sigma_t^2$ Inconsistency (Sec. 2.1 p. 3 & App. A.2 p. 15):**
   * **Algorithm 1** (p. 15) writes $\mathbf{x}^{t-1} \sim \mathcal{N}(\mu_\theta(\mathbf{x}^t, t), \mathbf{I}) + s\sigma_t^2 \nabla_{\mathbf{x}^t} \log p(\mathbf{y}_{\mathrm{obs}}|\mathbf{x}^t)$, substituting **unit covariance $\mathbf{I}$** instead of $\sigma_t^2 \mathbf{I}$ (contradicting Eq. 10 and Figure 1; adding $\mathcal{N}(0, \mathbf{I})$ at every step including $t=1$ would destroy denoised outputs).
   * In **Section 2.1 Eq. (3)** (p. 3), $\sigma_t$ is defined as a **variance** ($\sigma_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$) inside $\mathcal{N}(\mu_\theta, \sigma_t \mathbf{I})$, whereas Eqs. (7) and (10), Fig. 1, Fig. 2, and Alg. 1 square it as $\sigma_t^2$ (treating $\sigma_t$ as a standard deviation). Also **Eq. (1)** switches from superscript $\mathbf{x}^{t-1}$ to subscript $\mathbf{x}_{t-1}$.
4. **Contradictory Missing-Values Held-Out Length (Section 4.1 p. 7 vs. Appendix B.3 p. 18):**
   * Section 4.1 states a segment equal to the **`context window`** was removed from the end of training series, whereas Appendix B.3 states a window of length **`L (context length + prediction length)`** was excluded.
5. **Unexplained Collapse of Own Conditional Baseline `TSDiff-Cond` on `KDDCup` (Tables 1 & 2):**
   * In Table 1, `TSDiff-Cond` scores **`0.754 ± 0.007`** on `KDDCup` — **2.4× worse** than `TSDiff-Q` (`0.311 ± 0.026`), `CSDI` (`0.318 ± 0.002`), and `TSDiff-MS` (`0.325 ± 0.028`), and worse than `Seasonal Naive` (`0.561`) and `ETS` (`0.753`)! The same collapse recurs across all 3 missing-value regimes in Table 2 (`RM: 0.757`, `BM-B: 0.699`, `BM-E: 0.819` vs. `TSDiff-Q`: `0.397`, `0.441`, `0.344`). The paper **never mentions or investigates** this severe failure of its primary conditional ablation.
6. **Severe Reproducibility Hyperparameter Omissions in Paper Text:**
   * Missing completely from the paper: (a) exact lag indices and channel count $C$ per dataset; (b) which datasets receive the input-to-output skip connection; (c) refinement step size $\eta$ and LMC noise scale $\gamma$; (d) S4 internal hyperparameters (state size, dropout, bidirectionality); (e) validation split construction for tuning $s$ and skip connections; (f) number of synthetic samples and timestamp/covariate construction used to train downstream `DeepAR` and `Transformer` in Table 4; (g) parameter counts; (h) random seeds; and (i) GPU / batch size / sample count for Table 8.
7. **Unexplained Missing Baseline Cells (`-`) in Table 1 (p. 7):**
   * Five baseline entries are `-` (`ARIMA` on `Electricity`, `Traffic`, `Wikipedia`; `MQ-CNN` on `Traffic`; `DeepState` on `KDDCup`) with **zero explanation** anywhere in the paper (whether timeout, numerical error, or OOM).
8. **Massive Variance & Scale Anomaly in `Linear` on `Wikipedia` (Tables 1, 3, 4):**
   * `Linear` trained on `Real` `Wikipedia` data yields **`1.624 ± 1.114`** (huge CRPS and 69% relative SD, nearly 4× worse than `Seasonal Naive = 0.410`), whereas `Linear (LPS)` trained on synthetic samples from **every** generative model dramatically beats `Real` (`TSDiff = 0.392 ± 0.013`, `TimeGAN = 0.421 ± 0.023`, `TimeVAE = 0.643 ± 0.068`). This strongly suggests raw-scale heavy-tailed outlier sensitivity in unnormalized real `Linear` fitting versus mean-scaled synthetic windows — inflating the headline claim that synthetic samples *"even outperform models trained on real data"* (TSDiff beats Real in 11/24 cells of Table 4, including 5/8 for `Linear`).
9. **Mode-Collapse / Base-Erasure Pattern in MS Refinement & Overstated Table 3 Claim (Table 3, p. 8):**
   * Section 4.2 claims *"At least one refinement method reduces the CRPS of the base forecast on every dataset."* While true if taking the best across all 4 base models per dataset, on **2 of 32 `(base, dataset)` pairs** no refinement method strictly improves the base model (`DeepAR / Traffic`: `Base = 0.099` tied with `ML-Q = 0.099`; `Transformer / Exchange`: `Base = 0.010` tied with `LMC-Q` and `ML-Q`).
   * Notably, `LMC-MS` produces **identical CRPS (`0.059 ± 0.004` on `Electricity`; `0.040 ± 0.002` on `M4`)** regardless of whether initialized from `Seasonal Naive`, `Linear`, `DeepAR`, or `Transformer` (and near-identical values on `Exchange` `0.012–0.013` and `UberTLC` `0.184–0.187`), showing MS refinement pulls trajectories toward a base-independent diffusion mode and actually degrades strong probabilistic forecasters (`DeepAR`, `Transformer`).
10. **Visual Discrepancies in Figures 5, 8, and 9 (`figures_paper.md`):**
    * **Figure 5 (`Exchange`):** Contradicts the prose claim of *"close alignment"* on observed context — diffused `TSDiff-Q` visibly oversmooths historical fluctuations and maintains a wide `~±0.03–0.05` 90% uncertainty interval over observed context despite using the largest scale $s = 8$.
    * **Figure 8 (`Solar` refinement iterations):** Unlabeled refinement variant (values match `ML-Q`), and **both `DeepAR` (`1.0048`) and `Transformer` (`1.0029`) initially degrade (>1.00) at iteration 1** before improving by iteration 5 — omitted from prose.
    * **Figure 9 (`TSDiff-Cond`):** Output arrow is mislabeled $\epsilon_\theta(\mathbf{x}^t, t)$ instead of $\epsilon_\theta(\mathbf{x}^t, t, \mathbf{c})$.
11. **Unused Ablation Asset Left in LaTeX Source (`tex_src/neurips/graphs/CRPS.png`):**
    * An uncompiled 5×6 heatmap of CRPS vs. `Number of Samples ∈ {4..64}` and `Gradient Scale ∈ {1/32..6/32}` (showing instability at `6/32` with 4–8 samples: `0.8809`, `0.4546`) remains in `tex_src/neurips/graphs/` without being referenced in `main.tex`.
12. **Minor Editorial / LaTeX / Cross-Reference Errors:**
    * Section 4.1 (p. 7) references **Eq. (9)** for guidance scale $s$, which actually appears in **Eq. (10)** (`\ref{eq:guidance}` instead of `\ref{eq:self-guidance-main}`).
    * Section 5 (p. 10) misspells `CSDI` twice as **`CDSI`**.
    * Section 1 (p. 2) paper outline lists Sec. 5 before Sec. 4.
    * Appendix B.1 Table 5 carries duplicate labels (`\label{tab:dataset-details}` and `\label{tab:datasets}`); Table 8 declares 3 columns `{lcc}` for a 2-column table; Table 4 has a stray space before `±` in `DeepAR / TSDiff / Solar` (`0.478 ±0.007`); Appendix B.3 (p. 18) duplicates *"During inference ... during inference"*; Figure 1 denotes refinement iterations as $K$ while Algorithm 2 uses $N$.
13. **Frequency Label Precision (`Exchange` in Table 5 vs. Figure 5):**
    * Table 5 lists `Exchange` (`exchange_rate_nips`) frequency as `D` (daily), whereas Figure 5's X-axis spans ~16.5 calendar months (`Nov 2011–Apr 2013`) for 360 context steps, corresponding to **business-day / weekday (`B`)** frequency (~21.7 weekdays/month).
14. **Indexing Offset in Figure 7 (`0..99`) vs. Text (`1..100`):**
    * Section 2.1 and Table 6 index diffusion steps 1-based ($t \in \{1, \dots, 100\}$, $\beta_1, \beta_{100}$), whereas Figure 7 plots 100 bars at 0-based indices `t = 0..99`.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Licensing, Dependencies & AST Verification

The official repository was inspected locally (read-only) at commit `HEAD`:

| Field | Verified Repository Evidence |
| :--- | :--- |
| **GitHub URL** | `https://github.com/amazon-science/unconditional-time-series-diffusion` |
| **Branch & Commit SHA** | `main`, `3eafeffdffefd4d2f5344ac63e5627a746c331a3` (`2024-01-30`, `"Update README"`; note `README.md:41` also mentions a non-default `update` branch) |
| **License** | **Apache-2.0** (`LICENSE:1–175`, `NOTICE:1`, SPDX headers on all 25 `.py` files; `THIRD-PARTY-LICENSES.txt:1–187` attributes vendored `HazyResearch/state-spaces` v1.0 S4 code under Apache-2.0; note `README.md:4–5` badge alt-texts misprint `License: MIT` and `Venue:ICML 2023` while rendering Apache-2.0 and NeurIPS 2023 badges) |
| **Static AST Check** | **25 / 25 `.py` files pass `ast.parse` (`python3 -B`, Python 3.9.6), 0 syntax errors** |
| **Random Seeds** | **0 occurrences** of `seed`/`manual_seed`/`seed_everything` across all `src/`, `bin/`, and `configs/` files |

* **Complete Repository File Tree (25 `.py` files + 89 `.yaml` configs):**
  * **Entrypoints (`bin/`, 5 scripts):** `train_model.py`, `train_cond_model.py`, `guidance_experiment.py`, `refinement_experiment.py`, `tstr_experiment.py`.
  * **Core Package (`src/uncond_ts_diff/`, 20 `.py` files):**
    * `arch/`: `backbones.py`, `s4.py` (1,836-line standalone S4 module), `__init__.py`.
    * `model/diffusion/`: `_base.py`, `tsdiff.py`, `tsdiff_cond.py`; `model/linear/`: `_estimator.py`, `_scaler.py`; `model/callback.py`, `model/__init__.py`.
    * `sampler/`: `_base.py`, `observation_guidance.py`, `refiner.py`, `__init__.py`.
    * `metrics/`: `linear_pred_score.py`, `__init__.py`.
    * Top-level: `configs.py`, `dataset.py`, `predictor.py`, `utils.py`.
  * **YAML Configs (`configs/`, 89 files):** 5 top-level sample YAMLs + `train_tsdiff/` (14: 8 forecasting + 6 missing-values), `train_tsdiff-cond/` (26: 8 forecasting + 18 missing-values), `guidance/` (8 forecasting), `refinement/` (32: 8 datasets × 4 base models), `tstr/` (8 datasets).
* **Dependencies & Hardware / Build Risk (`pyproject.toml:6–24`, `src/uncond_ts_diff/arch/s4.py:44–195`):**
  * **Legacy Pinned Stack (`pyproject.toml:6–24`):** `requires-python = ">= 3.8"`, `torch~=1.13.1`, `pytorch-lightning~=1.9.4`, **`gluonts[mxnet,pro]~=0.12.3`** (pulls EOL **Apache MXNet**, required solely for legacy `gluonts.mx.DeepAREstimator` & `TransformerEstimator` in `bin/refinement_experiment.py:13` and `bin/tstr_experiment.py:14`), `opt_einsum~=3.3.0`, `einops`, `scipy`, `scikit-learn`, `numba`, and **`pykeops==2.1.1`**.
  * **S4 Custom CUDA / PyKeOps Hazard (`src/uncond_ts_diff/arch/s4.py:44–195, 922–927`):**
    1. First attempts `from extensions.cauchy.cauchy import cauchy_mult` (`line 45` — custom CUDA C++ extension not bundled in this repo).
    2. Next attempts `from pykeops.torch import Genred` (`line 55`) and **hardcodes `backend="GPU"`** in `cauchy_conj` (`line 89`), `log_vandermonde` (`line 111`), and `log_vandermonde_transpose` (`line 144`). Installing `pykeops` on a CPU-only / Apple Silicon host will therefore **crash at runtime**!
    3. When neither CUDA extension nor `pykeops` is installed (`lines 147–195`), `s4.py` cleanly falls back to **pure-PyTorch** `cauchy_naive` (`lines 154–163`) and `log_vandermonde` (`lines 170–194`) via `opt_einsum`, requiring zero compiled CUDA ops (fully tractable for $L \le 390$).
  * **Hardcoded CUDA Device Parsing (`bin/train_model.py:213–214`, `bin/train_cond_model.py:208–209`):** `devices=[int(config["device"].split(":")[-1])]` throws `ValueError` if `config["device"] = "cpu"` (expects `"cuda:<idx>"`).

---

### 2.2 Datasets, Scaling, Splits & Leakage Audit

* **GluonTS Loaders (`src/uncond_ts_diff/dataset.py:11–36`):**
  * 7 datasets (`solar_nips`, `electricity_nips`, `traffic_nips`, `exchange_rate_nips`, `m4_hourly`, `kdd_cup_2018_without_missing`, `uber_tlc_hourly`) load directly from `gluonts.dataset.repository.datasets.get_dataset(dataset_name)` (`line 36`).
  * `wiki2000_nips` downloads a pinned archive `https://github.com/awslabs/gluonts/raw/b89f203595183340651411a41eeb0ee60570a4d9/datasets/wiki2000_nips.tar.gz` (`line 12`) and loads via `load_datasets` (`lines 30–34`).
  * Rolling test multiplicity is computed dynamically via `num_rolling_evals = int(len(dataset.test) / len(dataset.train))` (`bin/train_model.py:145`, `bin/train_cond_model.py:123`), matching Table 5 (`7×` Solar/Electricity/Traffic, `5×` Exchange/Wikipedia, `1×` M4/KDDCup/UberTLC).
  * **Confirmed `Exchange` Frequency:** Every `exchange_rate_nips` YAML (`train_exchange.yaml`, `train_missing_exchange.yaml`, `guidance_exchange.yaml`, `train_tsdiff-cond/exchange_rate_nips.yaml`) sets **`freq: B`** (business day) — confirmed by `assert dataset.metadata.freq == freq` (`train_model.py:136`) — proving Stage 1 Anomaly #13 (`D` in Table 5 was imprecise). Meanwhile `utils.py:106–108` contains `# TODO: Fix lags for B` and still uses 30-day lags `[30, 60, ..., 360]`.
* **Exact Per-Dataset YAML Configurations (Recovering All Paper-Omitted Settings):**

| Dataset (`dataset`) | `freq` | `context_length` | `prediction_length` | `use_lags` | `lags_seq` (`C = 1 + len`) | `init_skip` | `TSDiff-Q` `scale` | Refinement `lr` / `step_size` | Missing (`50%`) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `solar_nips` | `H` | 336 | 24 | `True` | 10 lags: `24×[1..7,14,21,28]` (`C=11`) | **`False`** | `8` | `0.1` | `168` |
| `electricity_nips` | `H` | 336 | 24 | `True` | 10 lags (`C=11`, max `672`) | **`False`** | `4` | `0.1` | `168` |
| `traffic_nips` | `H` | 336 | 24 | `True` | 10 lags (`C=11`, max `672`) | **`True`** | `4` | `0.1` | `168` |
| `exchange_rate_nips` | **`B`** | 360 | 30 | `True` | 12 lags: `30×[1..12]` (`C=13`, max `360`) | **`True`** | `8` | **`0.01`** | `180` |
| `m4_hourly` | `H` | 312 | 48 | **`False`** | `[0]` (`C=1`) | **`False`** | `2` | `0.1` | *(excl.)* |
| `kdd_cup_2018_without_missing` | `H` | 312 | 48 | `True` | 10 lags (`C=11`, max `672`) | **`True`** | `1` | `0.1` | `156` |
| `uber_tlc_hourly` | `H` | 336 | 24 | `True` | 10 lags (`C=11`, max `672`) | **`False`** | `2` | `0.1` | `168` |
| `wiki2000_nips` | `1D` | 360 | 30 | **`False`** | `[0]` (`C=1`) | **`False`** | `2` | `0.1` | *(excl.)* |

* **MeanScaler Fit Scope (Zero Future-Horizon Leakage):**
  * In `TSDiff._extract_features` (`tsdiff.py:75–89`) and `TSDiffCond._extract_features` (`tsdiff_cond.py:75–87`), GluonTS `MeanScaler(dim=1, keepdim=True)` (`_base.py:69`) is fitted strictly on `(context, context_observed)` (the last `context_length` steps of `past_target`, excluding masked entries where `past_observed_values == 0`), and the resulting `scale` divides `prior` and `future_target`. Zero leakage from `future_target` or masked context entries into `MeanScaler`.
  * In `ScaleAndAddMeanFeature` (`utils.py:322–333`, used in TSTR evaluation), `scale = np.maximum(np.mean(np.abs(target[..., :-prediction_length])), 1e-7)` also fits strictly on context and divides the full `target`.
  * **CRITICAL BUG in `ScaleAndAddMinMaxFeature` (`utils.py:358–368`, intended for TimeGAN TSTR):** `line 359` slices `full_seq = data[self.target_field][..., :-self.prediction_length]`, and `line 364` computes `scaled_target = (full_seq - loc) / scale` and overwrites `data[self.target_field]` (`line 365`) — **permanently truncating away the real test forecast horizon `[-prediction_length:]`!** Downstream `make_evaluation_predictions_with_scaling` (`utils.py:471–472`) then splits the final `prediction_length` steps of the *context window* as the test target, silently corrupting any `--scaling_type min-max` TSTR run!
* **Resolution of Missing-Values Tail-Exclusion Contradiction (`bin/train_model.py:129, 141–143`; `bin/train_cond_model.py:107, 119–121`):**
  * Both scripts execute `missing_values_splitter = OffsetSplitter(offset=-total_length)` where `total_length = context_length + prediction_length` (`L`). This **confirms Appendix B.3 (`L`) and refutes Main Text Section 4.1 (`context_length`)**.
  * **Subtle `MaskInput` Prior-Lag Caveat (`utils.py:551–569`, `observation_guidance.py:136–149`):** `MaskInput` zeroes `past_target` and `past_observed_values` **only inside `[-context_length:]`**, leaving `prior = past_target[:, :-context_length]` (used for lag channels when `use_lags=True`) **unmasked** with `observation_mask == 1`! Thus under `BM-B` and `RM` on the 6 datasets with `use_lags=True`, lagged channels from `prior` still carry unmasked historical context into the masked early-context window.
* **CRITICAL VALIDATION-IN-TRAIN LEAKAGE (`bin/train_model.py:162–185`, `bin/train_cond_model.py:154–180`):**
  * All 14 `train_tsdiff/*.yaml` and all 26 `train_tsdiff-cond/*.yaml` configs set `use_validation_set: True`.
  * In **both** training scripts (`train_model.py:163–167`, `train_cond_model.py:155–159`):
    ```python
    transformed_data = transformation.apply(training_data, is_train=True)
    train_val_splitter = OffsetSplitter(offset=-config["prediction_length"] * num_rolling_evals)
    _, val_gen = train_val_splitter.split(training_data)
    ```
    The reduced training split returned as the first tuple element is **discarded (`_`)**, while `transformed_data` trains on the **ENTIRE `training_data`**! Consequently, `val_data` (the last `prediction_length * num_rolling_evals` steps of `training_data`) is **100% contained inside the training data**. `EvaluateCallback` (`callback.py:248–273`, run every `50` epochs with `num_samples=16`) selects `best_checkpoint.ckpt` by `val_CRPS` on these in-sample windows, and `train_cond_model.py:180, 197` monitors `valid_loss` on these in-sample windows! *(Crucial boundary check: `dataset.test` is stored as unused `self.test_dataset` in `EvaluateCallback` at `callback.py:191` and never evaluated during training — so **the external test set is NOT leaked**, only internal validation/checkpoint selection is contaminated.)*

---

### 2.3 Model Architecture, Self-Guidance, Refinement & `TSDiff-Cond` Forensic Audit

* **Backbone & Exact Parameter Counts (`backbones.py:28–171`, `s4.py:650–844, 1423–1805`, `configs.py:23–30, 77–81`):**
  * All paper configs use `diffusion_small_config`: `hidden_dim = 64`, `num_residual_blocks = 3`, `step_emb = 128`, `dropout = 0.0`, `timesteps = 100`, `linear_beta_schedule(0.0001, 0.1)`.
  * Each `S4Layer` (`backbones.py:35–61`) instantiates bidirectional `S4(d_model=64, d_state=128, bidirectional=True, mode="nplr", rank=1, n_ssm=64, postact=None)` (`45,248` S4 params: `SSKernelNPLR` `41,024` + `D` `64` + `output_linear` `4,160`) wrapped with pre-`LayerNorm(64)` (`128`) and an **internal residual connection** `x = z + x` (`line 60`, not drawn in Fig. 2) = `45,376` params/layer.
  * `BackboneModel` uses `nn.Linear` (equiv. to `Conv1x1`) for `input_init`, `time_init` (`SiLU`), and `out_linear`, plus `init_skip` (`out = out + input`, `lines 169–170`) enabled only on `Traffic`, `Exchange`, `KDDCup`.
  * **Exact Parameter Counts (derived analytically from `backbones.py`, `s4.py`, `tsdiff.py`, `tsdiff_cond.py`):**
    * `TSDiff` Hourly w/ lags (`Solar`, `Electricity`, `Traffic`, `KDDCup`, `UberTLC`, `C = 11`): **`191,627` active params** (`193,356` total in `state_dict` including `1,728` dead `feature_encoder` weights at `tsdiff.py:60–65` + `1` unused `FeatureEmbedder` param at `_base.py:74–77`).
    * `TSDiff` `Exchange` (`C = 13`): **`191,885` active params** (`193,422` total).
    * `TSDiff` `M4` / `Wikipedia` (`use_lags=False`, `C = 1`): **`190,337` active params** (`192,066` / `191,874` total).
    * `TSDiff-Cond`: **`192,833`** active (`Hourly w/ lags`, `nf=12`), **`193,217`** (`Exchange`, `nf=14`), **`190,913`** (`M4`/`Wikipedia`, `nf=2`).
  * **Optimizer (`_base.py:100–105`):** `Adam(lr=1e-3)` with dummy `ReduceLROnPlateau(patience=int(1e12))` (effective constant LR); gradient clipping `0.5` via Lightning Trainer (`train_model.py:220`); EMA is disabled (`self.ema_rate = []` at `tsdiff.py:68`).
* **Verification of Stage 1 Mathematical Anomalies in `DDPMGuidance` (`observation_guidance.py:47–231`):**
  1. **Eq. (14) Sign Error CONFIRMED (`observation_guidance.py:79–85`):** `score_func` computes `return -torch.autograd.grad(Ey, y)[0]` where `Ey` is the positive pinball loss summed over `[observation_mask == 1]` (`lines 72–75`). The code has the correct negative sign; Paper Eq. (14) dropped it.
  2. **Alg. 1 Variance Typo & $\sigma_t^2$ CONFIRMED (`_base.py:61–65, 179–184`, `observation_guidance.py:203–204`):** `p_sample` adds `torch.sqrt(posterior_variance_t) * noise` (for `t_index > 0`, zero noise at `t_index == 0`), and `scale_func` multiplies `base_scale` by `posterior_variance` ($\tilde{\beta}_t = \sigma_t^2$). Alg. 1's unit covariance $\mathbf{I}$ and Sec. 2.1 Eq. (3)'s unsquared $\sigma_t$ are confirmed paper typos.
  3. **Undisclosed Double-Backbone-Pass & Step-Shift Implementation (`observation_guidance.py:214–225`):** Inside `_reverse_diffusion`:
     ```python
     seq = self.model.p_sample(seq, t, i, features)
     scale = self.scale_func(seq, t, base_scale=base_scale)
     seq = seq + scale * self.score_func(seq, t, observation=observation, observation_mask=observation_mask, features=features)
     ```
     `score_func` runs **after** `p_sample` on the already-stepped $\mathbf{x}^{t-1}$ while still passing timestep **`t`** — executing **two separate forward passes of `backbone` per step (`200` forward + `100` backward passes per trajectory)** rather than reusing $\bm{\epsilon}_\theta(\mathbf{x}^t, t)$ as depicted in Figure 2!
  4. **Quantile Grid (`observation_guidance.py:54–56`):** `q = (torch.arange(num_samples) + 1) / (num_samples + 1)` — for `100` samples, $\kappa \in \{1/101, 2/101, \dots, 100/101\}$.
* **SMOKING GUN — Root Cause of `TSDiff-Cond` Collapse on `KDDCup` (`0.754` vs. `0.311`):**
  * In `TSDiffCond._extract_features` (`tsdiff_cond.py:123–133`), lags are placed inside the **unnoised conditioning tensor `features`**, computed as:
    ```python
    lags = lagged_sequence_values(self.lags_seq, scaled_prior, torch.cat([scaled_context, scaled_future], dim=1), dim=1)
    ```
  * **`kdd_cup_2018_without_missing` is the ONLY dataset with both `use_lags: true` and `prediction_length (48) > min(lags_seq) (24)`** (`m4_hourly` has `pred=48` but `use_lags: false`; all other hourly/business datasets have `pred == min(lags_seq)`).
  * Therefore, during `TSDiffCond` training on `KDDCup`, the `lag = 24` conditioning channel at forecast hours `24..47` **directly leaks the ground-truth `scaled_future[0:24]`**! At inference (`tsdiff_cond.py:244–246`), `future_target = torch.zeros(B, 48)` — so hours `24..47` suddenly receive **all zeros** in the `lag = 24` conditioning channel, catastrophically breaking day-2 predictions (`0.754` in Table 1; `0.699–0.819` in Table 2).
  * Unconditional `TSDiff-Q` avoids this bug because `observation_guidance.py:140–149` lags `observation_mask` identically, setting `observation_mask = 0` on future-horizon `lag=24` entries so they are jointly diffused rather than zero-clamped.
* **SMOKING GUN — Root Cause of `LMC-MS` / `ML-MS` Base-Erasure in Refinement (`refiner.py:66–77, 119–156, 228–356`, `sampler/_base.py:49–63`):**
  * **Alg. 2 Sign Error CONFIRMED (`sampler/_base.py:55, 60`):** `langevin_dynamics` sets `v = -torch.autograd.grad(Ez, z)[0]` and `z = z + step_size * v + sqrt(2*step_size) * noise_scale * randn` (also note `noise_scale = 0.1` is **outside** the square root, so effective $\gamma = \text{noise\_scale}^2 = 0.01$ in Eq. 16; `step_size = lr = 0.1` on 7 datasets and **`0.01` on `Exchange`** across all 32 `configs/refinement/*.yaml` files).
  * **Asymmetric `Refiner.prior` Masking (`refiner.py:66–77, 119–120`):**
    * `observation_mask` is `0` on `[:, length - prediction_length:, 0]` (the base forecast) and `1` everywhere else.
    * For **`MSE`** (`refiner.py:70–72`), `F.mse_loss(y_prediction, obs, reduction="none")[obs_mask == 1].sum()` **drops the entire base forecast horizon from the regularizer!** After iteration 0, `LMC-MS` and `ML-MS` receive **zero pull toward $g(\mathbf{y}_{\mathrm{obs}})$**, directly explaining Stage 1 Anomaly #9 (identical `0.059±0.004` on `Electricity` and `0.040±0.002` on `M4` across all 4 base models!).
    * For **`quantile`** (`refiner.py:75`), `self.quantile_loss(y_prediction, obs).sum()` omits `[obs_mask == 1]`, anchoring the full trajectory to the base forecaster's sorted quantile samples `init = np.sort(init_forecasts, axis=1)` (`line 142`).
  * **Additional `Refiner` Bugs:** (1) On `KDDCup`, `refiner.py:119–120` leaves `observation_mask == 1` on lag channels while `future_target = zeros` (`line 104`), anchoring day-2 `lag=24` to `0`; (2) `MCMCRefiner` (`line 317`) passes `**self.method_kwargs` instead of merged `**method_kwargs` (harmless because `langevin_dynamics` has identical defaults); (3) `bin/refinement_experiment.py:70` unpacks `x, features, scale = model._extract_features(batch)` in swapped order (harmless since neither is passed to `p_losses`).

---

### 2.4 Evaluation Scripts, TSTR Pipeline & Baseline Coverage Audit

* **Evaluation Metrics (`utils.py:47–48`, `bin/guidance_experiment.py:115–120`, `bin/refinement_experiment.py:228–230`, `bin/tstr_experiment.py:138–140`):**
  * All scripts invoke standard `gluonts.evaluation.Evaluator()` (`100` samples, 9 default deciles `{0.1..0.9}`) and save `{"ND", "NRMSE", "mean_wQuantileLoss"}` (Paper reports only `mean_wQuantileLoss` as CRPS; `ND` and `NRMSE` are computed by the repo but omitted from all paper tables).
* **TSTR Pipeline (`bin/tstr_experiment.py:66–294`, `metrics/linear_pred_score.py:20–109`, `model/linear/_estimator.py:112–276`):**
  * Generates `10,000` synthetic windows (`line 271`) or loads `10,000` pre-generated samples via `--samples_path` (`line 275`), wrapped in `GluonTSNumpyDataset(synth_samples)` (`line 168`) whose `start_date` is **hardcoded to `pd.Period("2023", "H")`** (`utils.py:515`) even for `Exchange` (`B`) and `Wikipedia` (`1D`).
  * Trains 3 downstream models on the scaled synthetic space (`scaling=False`, `time_features=[]`): `LinearEstimator` (`scikit-learn` `Ridge(alpha=1.0)`, `_estimator.py:271–272`), `gluonts.mx.DeepAREstimator`, and `gluonts.mx.TransformerEstimator` with `lags_seq = get_lags_for_frequency(freq, lag_ub=context_length)` (`tstr_experiment.py:172–199`).
  * `bin/tstr_experiment.py:261–266` samples and saves `10,000` `real_samples.npy`, verifies `len(synth_samples) == len(real_samples)` (`line 161`), and then **never runs downstream evaluation on `real_samples`** (`Real` rows in Table 4 come from `refinement_experiment.py` for `Linear`/`DeepAR`/`Transformer`).
  * **`Wikipedia` `Real` `Linear` (`1.624 ± 1.114`) Root Cause Confirmed (`_estimator.py:264–272`, `_scaler.py:38–56`):** `LinearEstimator` *does* apply `MeanScaler` (`scaling=True` default) on `Real` data, fitting `scale` on `train_X` (`context_length`) and computing `scaled_train_y = train_y / scale`. On sparse, heavy-tailed `wiki2000_nips`, contexts with near-zero mean followed by viral page-view spikes yield enormous `train_y / scale` target ratios (or fall back to the batch-wide `default_scale` at `_scaler.py:52` when `weighted_sum == 0`), destabilizing unclipped `Ridge(alpha=1.0)` weights; bounded synthetic samples from `TSDiff`/`TimeGAN`/`TimeVAE` suppress these extreme ratios.
* **Missing External Baseline Scripts:** Repo-wide grep confirms **0 scripts, configs, or wrappers** for `ARIMA`, `ETS`, `MQ-CNN`, `DeepState`, `TFT`, `CSDI`, `TimeVAE`, `TimeGAN`, or Table 8 inference timing.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2307.11494v3`) | Stage 2 (Verified Repo Reality, `3eafeffd`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Validation Split & Checkpoint Leakage** | App. B.3: guidance scales $s$ & skip connections chosen *"on the basis of the validation performance"* (split unspecified). | `bin/train_model.py:163–167`, `bin/train_cond_model.py:155–159`: `_, val_gen = train_val_splitter.split(training_data)` **discards reduced train split** and trains on full `training_data`; `EvaluateCallback` (`callback.py:265–273`) & `TSDiffCond` select best checkpoints on **in-sample training tail** (`dataset.test` is not leaked). | **HIGH (Internal Validation Leakage)** — Must fix `train_split, val_gen = ...` for clean checkpointing. |
| **Missing-Values Tail-Exclusion Length** | Sec. 4.1 (p. 7) says removed segment = **`context window`**; App. B.3 (p. 18) says **`L = context + prediction`**. | `bin/train_model.py:129, 142–143` & `bin/train_cond_model.py:107, 120–121`: `OffsetSplitter(offset=-total_length)` (`L`). Also `MaskInput` (`utils.py:551–569`) leaves `prior` lag history unmasked. | **MEDIUM** — Resolves Stage 1 contradiction in favor of App. B.3; prior-lag unmasking slightly softens `BM-B`/`RM` when `use_lags=True`. |
| **Undisclosed Per-Dataset Lags, `init_skip`, `freq` & Refinement Step Size** | Sec. 3 & App. B.3 omit `C`, lag offsets, which datasets use `init_skip`, refinement $\eta$/$\gamma$, and list `Exchange` as `Freq.=D`. | `utils.py:104–108` & 89 YAMLs: `M4` & `Wikipedia` set **`use_lags=False` (`C=1`)**; hourly lags `24×[1..7,14,21,28]` (`C=11`), daily/B lags `30×[1..12]` (`C=13`); `init_skip=True` only on `Traffic`/`Exchange`/`KDDCup`; `Exchange` uses **`freq: B`** and **10× smaller refinement `lr=step_size=0.01`** (vs. `0.1` elsewhere); LMC `noise_scale=0.1` outside sqrt ($\gamma=0.01$). | **HIGH** — Critical per-dataset hyperparameters completely absent from the published paper. |
| **Eq. (14), Alg. 1, Alg. 2 Math Typos & `DDPMGuidance` Double Forward Pass** | Eq. (14) drops minus sign; Alg. 1 uses $\mathcal{N}(\mu_\theta, \mathbf{I})$; Alg. 2 writes $-\eta\nabla\log p_\theta$; Fig. 2 shows 1 backbone pass per step (`100` fwd + `100` bwd). | `observation_guidance.py:85` (`-grad`), `_base.py:184` (`sqrt(posterior_variance)`), `sampler/_base.py:55` (`-grad(Ez)`) all have **correct signs/variance**. However `observation_guidance.py:216–224` calls `score_func` *after* `p_sample` (on $\mathbf{x}^{t-1}$ with index `t`), costing **`200` fwd + `100` bwd passes** per trajectory! | **HIGH (Paper Typos + 2× Forward NFE)** — Re-implementing from paper equations verbatim fails; official code executes 200 fwd passes/sample. |
| **`TSDiff-Cond` Collapse on `KDDCup` (`0.754`)** | Tables 1 & 2 report `0.754` / `0.699–0.819` with zero discussion. | `tsdiff_cond.py:123–128, 244–246`: puts `lags` into conditioning `features` using ground-truth `scaled_future` during training while zeroing `future_target` at test. On `KDDCup` (sole dataset with `use_lags=True` & `pred=48 > min_lag=24`), this leaks day-1 truth into day-2 training features and zeroes them at inference. | **CRITICAL (Baseline Bug)** — Invalidates Table 1 & Table 2 `TSDiff-Cond` comparison on `KDDCup` (unfairly advantages `TSDiff-Q`). |
| **`Refiner.prior` Asymmetric `MSE` vs. `quantile` Regularization** | Sec. 3.2 Eq. (15) writes $\mathcal{R}(\mathbf{y}, \tilde{\mathbf{y}})$ symmetrically for both MS and Q regularizers. | `refiner.py:66–77, 119–120`: `MSE` slices `[obs_mask == 1]` (zeroing base forecast horizon — causing total base-forecast erasure!), whereas `quantile` drops `obs_mask` and anchors to sorted base samples. Also anchors `KDDCup` future `lag=24` to `0`. | **HIGH (Methodological Asymmetry)** — Directly explains identical `LMC-MS` scores across all 4 base models in Table 3. |
| **TSTR `ScaleAndAddMinMaxFeature` Bug, `GluonTSNumpyDataset` Freq & Missing Baselines** | Sec. 4.3 & Tables 1, 4 report 8 external baselines (`ARIMA`, `ETS`, `MQ-CNN`, `DeepState`, `TFT`, `CSDI`, `TimeVAE`, `TimeGAN`) and Table 8 timing. | **0 scripts** exist for those 8 external baselines or Table 8. `utils.py:358–368` (`ScaleAndAddMinMaxFeature`, documented for `TimeGAN`) overwrites `target` with `target[:-pred_len]`, **dropping the real test horizon**! `utils.py:515` hardcodes `"H"` start date for `Exchange` (`B`) & `Wikipedia` (`1D`). | **CRITICAL (External Baselines & Min-Max Bug)** — Min-max TSTR evaluator is broken; external baseline rows cannot be reproduced from this repo. |
| **Legacy Dependencies & PyKeOps GPU Crash** | App. B.3 cites GluonTS & Tesla T4 GPU; no software versions stated. | `pyproject.toml:7–21` pins EOL `torch~=1.13.1`, `gluonts[mxnet]~=0.12.3`, `pykeops==2.1.1`; `s4.py:89,111,144` hardcodes `backend="GPU"` if `pykeops` is installed; `train_model.py:214` crashes on `device: cpu`. | **MEDIUM (Portability)** — Omit `pykeops` (pure-PyTorch `cauchy_naive` works cleanly) and swap `gluonts.mx` baselines to PyTorch. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Head-to-Head Fairness on `P04_electricity_forecast` (`Electricity 168 → 24`)

* **Exact Dataset Identity & Split Verification (`configs/train_tsdiff/train_electricity.yaml`, `dataset.py:36`, Table 5 p. 16, Figs. 3 & 5):**
  * TSDiff uses GluonTS **`electricity_nips`** (NOT the 321-series `electricity` dataset): **370** hourly customer time series (`freq = "H"`, median length `5,833` hours, training window `2014-01-01 00:00` – `2014-08-31 23:00`), evaluated on **`2,590` univariate rolling windows = `7` rolling 24-hour test days** (`2014-09-01` through `2014-09-07`, visually confirmed by `01 Sep – 02 Sep` in Figs. 3 & 5 and `num_rolling_evals = 2590 / 370 = 7` at `train_model.py:145`).
  * This is the **exact same underlying 370-customer `electricity_nips` chronological split** (`2014-09-01` – `2014-09-07`, 7 rolling 24h horizons) used by **CSDI / TimeGrad / `P04_electricity_forecast`**, making direct same-split comparison possible — **provided two major structural asymmetries are controlled**:
    1. **Univariate (TSDiff) vs. 370-dim Multivariate (CSDI / DISB on `P04_electricity_forecast`):**
       * TSDiff treats the 370 customers as **independent 1D univariate sequences** (`C = 1` target + `10` self-lags) with **zero cross-customer modeling**, and reports only marginal univariate GluonTS `mean_wQuantileLoss` (`CRPS`).
       * `P04_electricity_forecast` (matching CSDI / TimeGrad) models the joint **370-dimensional multivariate** trajectory $(W = 192, D = 370)$, enabling **both** marginal `CRPS` AND multivariate aggregate **`CRPS_sum`** (where independent univariate sampling across 370 meters systematically underestimates aggregate load variance by ignoring shared diurnal/weather/grid covariance!).
    2. **Effective Lookback Mismatch (`168 h` vs. `1,008 h`!):**
       * `P04_electricity_forecast` strictly conditions on **`168` hours (7 days)** to predict `24` hours (`168 → 24`).
       * TSDiff's published `0.049 ± 0.000` (Table 1) uses `context_length = 336` hours (14 days) **plus `max(lags_seq) = 672` hours (28 days) = `1,008` hours (42 days)** of historical context (`train_model.py:89, 156`)!
* **Adaptation Verdict:** **YES — include `TSDiff` (`TSDiff-Q` + `TSDiff-Cond`) as an audited, runnable, Apache-2.0 unconditional/conditional univariate diffusion baseline on `P04_electricity_forecast` (`electricity_nips`, `2014-09-01` – `2014-09-07`) under TWO matched reporting rows:**
  1. **Strict `P04` Fair Row (`168 → 24`, `use_lags=False`):** `context_length=168, prediction_length=24, use_lags=False` (`C = 1`, exact 168h lookback parity with CSDI and DISB; evaluated on both marginal `CRPS` and independent-sum `CRPS_sum`, plus `ND`, `NRMSE`, `LPS`).
  2. **Paper-Default Reference Row (`336 + lags → 24`):** `context_length=336, prediction_length=24, use_lags=True` (`C = 11`, 1,008h lookback, clean val-split fix) to quantify the exact gain from TSDiff's 42-day lag channels versus native 168h modeling.
  * **Never** copy Table 1's `0.049` directly into a `168 → 24` table without noting the 6× longer lookback (`1,008h` vs. `168h`), univariate-only scope, and validation-in-train checkpointing bug.

### 4.2 Q2: Mandatory Clean-Variant Fixes Before Running TSDiff on `P04_electricity_forecast`

1. **Fix Validation-in-Train Leakage (`bin/train_model.py:163–167`, `bin/train_cond_model.py:155–159`):** Replace `_, val_gen = train_val_splitter.split(training_data)` with `train_split, val_gen = train_val_splitter.split(training_data)` and fit strictly on `train_split` (leaving the final 7 training days `2014-08-25` – `2014-08-31` strictly disjoint for `EvaluateCallback` checkpointing).
2. **Fix Deterministic Seeding & Device Portability:** Add explicit `pl.seed_everything(seed, workers=True)` across `3` documented seeds; replace `devices=[int(config["device"].split(":")[-1])]` (`train_model.py:214`) with device-agnostic Lightning config; **do NOT install `pykeops`** on non-CUDA hosts so `s4.py:147–195` uses pure-PyTorch `cauchy_naive`; replace `gluonts.mx` downstream models with pure-PyTorch equivalents.
3. **Fix `TSDiff-Cond` Future-Lag Leakage (`tsdiff_cond.py:123–128`):** If running `TSDiff-Cond` on horizons `prediction_length > min(lags_seq)` (e.g., `KDDCup` 48h), filter `lags_seq` to `l >= prediction_length` or zero `scaled_future` inside `lagged_sequence_values` during training so training matches inference.
4. **Fix `ScaleAndAddMinMaxFeature` (`utils.py:364`) & `GluonTSNumpyDataset` Freq (`utils.py:515`):** Scale full `data[self.target_field]` (not `full_seq`) if min-max TSTR is ever evaluated, and pass actual dataset `freq` to `pd.Period("2023", freq=freq)`.
5. **Control `MaskInput` Prior-Lag Leakage (`utils.py:551–569`):** For clean missing-value benchmarks (`RM`, `BM-B`, `BM-E`) on `P04`, run with `use_lags=False` so masked context cannot be bypassed via unmasked `prior` lag channels.
6. **Log NFE Fairly:** Record both wall-clock time and exact backbone evaluations (`200` fwd + `100` bwd passes per sample path in `DDPMGuidance._reverse_diffusion` at `observation_guidance.py:216–224` × `100` sample paths = `20,000` fwd + `10,000` bwd backbone evaluations per customer-window!).

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (`P04_electricity_forecast` vs. TSDiff & CSDI)

| Regime | Dataset & Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Scaling, Codec & Blockwise Recoupling | Conditioning Mode (vs. `TSDiff-Q`, `TSDiff-Cond`, `CSDI`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P04a` Multivariate `P04_electricity_forecast` (Primary)** | `electricity_nips` (370 customers, `freq=H`, Train `2014-01-01`–`2014-08-24`, Val `2014-08-25`–`2014-08-31`, Test 7 rolling 24h windows `2014-09-01`–`2014-09-07`; `CHRONOLOGICAL_ROLLING_WINDOW`) | `W = 192` (`168` ctx + `24` hor); $m \equiv \mathbf{1}^{192}$ (regular hourly grid) | `p = 0`; `q = 370` continuous customer load channels; `D` = deterministic 192h calendar design `(sin/cos hour_of_day, sin/cos day_of_week)` | Per-window causal **context-only MeanScaler** per customer ($\max(\text{mean}(|y_{\text{ctx}}|), 10^{-7})$, matching GluonTS `MeanScaler` with zero future leakage) + continuous standardization (no quantization). Blockwise Recoupling: correlation-clustered customer load blocks across the 370 meters with axial `(time W=192, feature q=370)` attention. | **(1) Direct paired conditional DISB** (`y_ctx` fixed → `y_hor` in 1 bridge solve; directly matches `CSDI` & `TSDiff-Cond`). **(2) Unconditional DISB + Alg. 11 SMC observation guidance** on `W=192` windows (matches `TSDiff`'s single-model *Predict / Missing-Values / Synthesize* paradigm while capturing full 370-dim cross-customer covariance for both marginal `CRPS` and `CRPS_sum`!). |
| **`P04b` Univariate Companion Check (`electricity_nips`)** | Identical `electricity_nips` split (`370` train series, `2,590` univariate test windows) | `W = 192` (`168→24`, strict `P04` parity) and optional `W = 360` (`336→24`) | `p = 1` (optional `customer_id`, or `p = 0` for strict unconditional parity); `q = 1` continuous load; `D` = `(hour_of_day, day_of_week)` | Causal context-only MeanScaler (identical to TSDiff). Single temporal block (`q = 1`). | Unconditional DISB + Alg. 11 SMC guidance directly vs. univariate `TSDiff-Q` (`use_lags=False`), scored on marginal `CRPS`, `ND`, `NRMSE`, `LPS` (`10,000` synthetic windows, `Ridge(alpha=1.0)`), and missing-values (`RM`, `BM-B`, `BM-E`). |

---

## Stage 5: Reproducibility Verdict (Per Experiment & Component)

| Experiment / Component (`Model, Dataset, Task`) | Verdict | Strict Evidence & Exact `file:line` Blocker / Fix Summary |
| :--- | :--- | :--- |
| **`TSDiff` Forecasting (`Predict`: `TSDiff-Q` & `TSDiff-MS`, Table 1, all 8 GluonTS datasets)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Clean Apache-2.0 codebase (`25/25` `.py` files pass `ast.parse`); all 8 `configs/train_tsdiff/train_*.yaml` + 8 `configs/guidance/guidance_*.yaml` configs, GluonTS loaders (including pinned `wiki2000_nips.tar.gz` at `dataset.py:12`), and `Evaluator` (`mean_wQuantileLoss`) are present and verified. Cannot be rated `FULLY_REPRODUCIBLE` because: (1) **0 random seeds** anywhere in repo; (2) legacy deps (`torch~=1.13.1`, `gluonts[mxnet]~=0.12.3`, `pykeops==2.1.1` with hardcoded `backend="GPU"` at `s4.py:89,111,144`) + hardcoded CUDA device split (`train_model.py:214`); (3) validation-in-train checkpoint leakage (`train_model.py:163–167`, `callback.py:265–273`); (4) `TSDiff-MS` requires manual CLI/YAML override (`guidance: MSE, scale: 0.125`). |
| **`TSDiff` Missing-Values Forecasting (`Predict`: `TSDiff-Q` `RM`/`BM-B`/`BM-E`, Table 2, 6 datasets)** | **`ALMOST_SURELY_REPRODUCIBLE`** | All 6 `configs/train_tsdiff/train_missing_*.yaml` configs (`Solar`, `Electricity`, `Traffic`, `Exchange`, `KDDCup`, `UberTLC`), `OffsetSplitter(offset=-total_length)` (`train_model.py:142`), and `MaskInput` (`utils.py:529–570`) exist and are complete. Same caveats as Table 1 (no seeds, legacy deps, val-in-train checkpointing, plus unmasked `prior` lags in `MaskInput` at `utils.py:551–569`). |
| **`TSDiff-Cond` Forecasting & Missing Values (Tables 1 & 2, 7 datasets excl. `KDDCup`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | All 22 non-`KDDCup` YAMLs in `configs/train_tsdiff-cond/` and `bin/train_cond_model.py` are complete. Same caveats (no seeds, legacy deps, val-in-train leakage at `train_cond_model.py:155–159`). |
| **`TSDiff-Cond` on `KDDCup` (Tables 1 & 2, 48h horizon + `use_lags: true`)** | **`BLACK_BOX_AVOID`** *(as published — **BROKEN BASELINE**; fixable for clean runs)* | `tsdiff_cond.py:123–128` feeds ground-truth `scaled_future[0:24]` into conditioning `lag=24` during training while `tsdiff_cond.py:244–246` feeds `torch.zeros(B, 48)` at inference, directly causing the catastrophic `0.754` / `0.699–0.819` collapse. Published `KDDCup` `TSDiff-Cond` rows are corrupted by this train/test leakage bug and must never be cited as a valid conditional diffusion baseline without fixing `lags_seq` / future masking. |
| **`TSDiff` Prediction Refinement (`Refine`: `LMC-MS/Q`, `ML-MS/Q` on 4 base models, Table 3, all 8 datasets)** | **`ALMOST_SURELY_REPRODUCIBLE`** | All 32 `configs/refinement/*.yaml` configs and `bin/refinement_experiment.py` (including `get_best_diffusion_step`, `SeasonalNaivePredictor`, `LinearEstimator`, and `gluonts.mx` `DeepAR`/`Transformer`) are complete, revealing exact `lr=step_size=0.1` (`0.01` on `Exchange`) and `noise_scale=0.1`. Caveats: requires EOL `mxnet` for GluonTS `DeepAR`/`Transformer` (`refinement_experiment.py:13`), zero seeds, asymmetric `MSE` context-only regularizer erasing base forecasts (`refiner.py:70–72`), `KDDCup` zero-anchored future lags (`refiner.py:119–120`), and minor bugs (`refiner.py:317`, `refinement_experiment.py:70`). |
| **`TSDiff` Synthetic Generation TSTR (`Synthesize`: `TSDiff` rows of Table 4 — `Linear (LPS)`, `DeepAR`, `Transformer`, all 8 datasets)** | **`ALMOST_SURELY_REPRODUCIBLE`** | All 8 `configs/tstr/*.yaml` configs and `bin/tstr_experiment.py` (sampling `10,000` synthetic windows, `LinearEstimator(scaling=False)`, `gluonts.mx` `DeepAR`/`Transformer` with `scaling=False, time_features=[]`) are complete (`metrics/linear_pred_score.py` is pure `scikit-learn` + GluonTS). Caveats: requires EOL `mxnet` for `DeepAR`/`Transformer` (`tstr_experiment.py:14`), hardcodes `"H"` start period (`utils.py:515`) on `Exchange`/`Wikipedia`, zero seeds, and never evaluates `Real` inside `tstr_experiment.py`. |
| **External Baselines in Tables 1 & 4 (`ARIMA`, `ETS`, `MQ-CNN`, `DeepState`, `TFT`, `CSDI`, `TimeVAE`, `TimeGAN`) & Table 8 Timing** | **`BLACK_BOX_AVOID`** | **Zero scripts, configs, or generation wrappers** exist anywhere in `amazon-science/unconditional-time-series-diffusion` for any of these 8 external baselines or Table 8 inference timing. Worse, `ScaleAndAddMinMaxFeature` (`utils.py:358–368`, documented specifically for `TimeGAN` TSTR) overwrites `target` with `target[:-prediction_length]`, **silently dropping the true test horizon** and evaluating against the end of the context window. Never copy external baseline rows from Tables 1 or 4; re-run audited upstream implementations cleanly on `P04_electricity_forecast`. |
