# Figures Inventory — Paper #43: CDTD (`arXiv:2312.10431v7`, ICLR 2025)

**Source:** Local arXiv `2312.10431v7.pdf` (40 pages, `v7`, 26 Mar 2026, compiled header *"Published as a conference paper at ICLR 2025"*) and `src/figures/` (26 vector PDF assets total: 15 top-level + 11 in `correlation_matrices/`).  
**Epistemic boundary:** All captions, text claims, vector-text extractions, and visual inspections (`read_file` on rendered PNGs) were extracted strictly from local arXiv files (`arxiv_meta.xml`, `2312.10431v7.pdf`, `src/*.tex`, `src/figures/**/*.pdf`) during Stage 1 before any GitHub access.

---

## Summary Table of All 25 Compiled Figures (26 Unique PDF Assets; 0 Unused Assets)

| Compiled Figure | Source PDF File(s) (`src/figures/`) | PDF Page | LaTeX Label | Type |
| :--- | :--- | :---: | :--- | :--- |
| **Figure 1** | `framework_overview.pdf` | p. 3 | `fig:framework_overview` | Method schematic: CDTD training & ODE sampling pipeline |
| **Figure 2** | `curve_collection.pdf` + `timewarp_init.pdf` (2 subfigures) | p. 6 | `fig:timewarping` | Analytical pdf/cdf curves of domain-adapted Logistic timewarping & low-noise initialization prior |
| **Figure 3** | `train_sample_speeds.pdf` | p. 9 | `fig:train_sample_speed` | Empirical bar chart: average train time (min) & sample time (s / 1000) across 8 datasets |
| **Figure 4** | `cardinality_comparison.pdf` | p. 15 | `fig:cardinalities` | Empirical synthetic ablation: remaining signal vs noise $\sigma(t)$ across cardinalities $C_j \in \{2..8\}$ |
| **Figure 5** | `architecture_unconditional.pdf` | p. 22 | `fig:architecture` | Architecture diagram: TabDDPM-derived 5-layer MLP (`796` hidden, `256` proj, `16`-dim cat embeddings) |
| **Figure 6** | `learned_schedules_acsincome.pdf` | p. 28 | *(none)* | Empirical learned schedules $F^{-1}_{\mathrm{d.a.log},k}(t)$ & pdf $p(\sigma_t)$ on `acsincome` |
| **Figure 7** | `cdf_fit_acsincome.pdf` | p. 28 | *(none)* | Empirical goodness of fit of $F_k(\sigma_t)$ vs true diffusion loss on `acsincome` |
| **Figure 8** | `learned_schedules_churn.pdf` | p. 29 | *(none)* | Empirical learned schedules $F^{-1}_{\mathrm{d.a.log},k}(t)$ & pdf $p(\sigma_t)$ on `churn` |
| **Figure 9** | `cdf_fit_churn.pdf` | p. 29 | *(none)* | Empirical goodness of fit of $F_k(\sigma_t)$ vs true diffusion loss on `churn` |
| **Figure 10** | `adult_bivariate_pdf.pdf` | p. 30 | *(none)* | Qualitative 2D KDE contours: `(age, educational-num)` on `adult` (Real + 9 models) |
| **Figure 11** | `qualitative_compare.pdf` | p. 30 | *(none)* | Qualitative univariate densities & category counts on `adult`, `bank`, `churn`, `nmes` |
| **Figure 12** | `qualitative_compare2.pdf` | p. 30 | *(none)* | Qualitative univariate densities & category counts on `beijing`, `default`, `lending`, `news` |
| **Figure 13–23** | `correlation_matrices/corr_viz_<ds>.pdf` (11 files) | pp. 31–34 | `fig:visualization_<ds>` | Empirical heatmaps: element-wise $|\mathrm{Corr}_{\text{real,train}} - \mathrm{Corr}_{\text{syn}}|$ (scale `[0, ≥0.1]`) for all 11 datasets |
| **Figure 24** | `time_vs_metrics_1.pdf` | p. 40 | `fig:time_vs_metrics_1` | Empirical Pareto scatter: sampling time vs Detection, $L_2$ corr., JSD, WD (7 datasets) |
| **Figure 25** | `time_vs_metrics_2.pdf` | p. 40 | `fig:time_vs_metrics_2` | Empirical Pareto scatter: sampling time vs F1, AUC, RMSE, DCR (**RMSE panel anomalously uses all 5 regression datasets**) |

---

## Detailed Figure-by-Figure Extractions

### Figure 1: CDTD Framework Overview (`framework_overview.pdf`)
* **Location:** Section 1, p. 3 (`s1_introduction.tex` L33–38, `fig:framework_overview`).
* **Contents:** 4-column schematic (*Retrieve noise levels* $\to$ *Noisify real data* $\to$ *Train joint score model* $\to$ *Generate new data*) split horizontally into **Continuous features** (top) and **Categorical features** (bottom).
  * Samples $t \sim \mathcal{U}[0,1]$, maps via Adaptive Noise Schedules $h_{\text{cont},i}(t) \mapsto \sigma_{\text{cont},i}$ and $h_{\text{cat},j}(t) \mapsto \sigma_{\text{cat},j}$.
  * Adds $\epsilon_{\text{cont}}^{(i)} \sim \mathcal{N}(0, \sigma_{\text{cont},i}^2)$ to scalar $x_{\text{cont}}^{(i)}$ and $\boldsymbol{\epsilon}_{\text{cat}}^{(j)} \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{cat},j}^2 I)$ to $\text{CatEmb}(x_{\text{cat}}^{(j)})$.
  * Joint Score Model predicts $\hat{x}_{\text{cont}}^{(i)}$ ($\mathcal{L}_{\text{MSE}}$) and $P(x_{\text{cat}}^{(j)}=c)$ ($\mathcal{L}_{\text{CE}}$); dashed feedback arrows train the adaptive noise schedules on these losses.
  * Generation concatenates continuous Score Matching $\hat{s}_{\text{cont}}^{(i)}$ and categorical Score Interpolation $\hat{s}_{\text{cat}}^{(j)}$ plus $(\sigma_{\text{cont},i}, \sigma_{\text{cat},j})$ into an ODE solver.
* **Scientific Claim:** Unifies continuous and categorical tabular diffusion under a single Gaussian noise family with joint training and feature-/type-specific adaptive noise schedules.

### Figure 2: Domain-Adapted Logistic Timewarping Distribution & Initialization (`curve_collection.pdf`, `timewarp_init.pdf`)
* **Location:** Section 3.3, p. 6 (`s4_diffusion_for_mixedtype_tabular_data.tex` L72–89, `fig:timewarping`).
* **Axes & Curves:**
  * **Left (`curve_collection.pdf`):** 2 subplots showing pdf $f_{\mathrm{d.a.log},k}$ (`[0, ~9]`) and cdf $F_{\mathrm{d.a.log},k}$ (`[0, 1]`) vs scaled noise level $\sigma_k \in [0, 1]$ at fixed steepness $\nu_k = 3$ for $\mu_k \in \{0.1, 0.2, 0.3, 0.4, 0.5\}$. Peak pdf height reaches $\approx 9.0$ at $\mu_k=0.1$, $\approx 4.9$ at $\mu_k=0.2$, $\approx 3.7$ at $\mu_k=0.3$, $\approx 3.2$ at $\mu_k=0.4$, and $\approx 3.0$ at $\mu_k=0.5$.
  * **Right (`timewarp_init.pdf`):** 2 subplots comparing `uniform` ($\mu_k=0.5, \nu_k \approx 1 \implies f \equiv 1$, linear cdf) vs `overweight low noise levels (σ_k < 0.5) by a factor of three` ($\mu_k = 1/4, \nu_k \approx 1 \implies F(0.5) = 0.75$, pdf starts at $3.0$ at $\sigma_k=0$ and decays monotonically to $1/3$ at $\sigma_k=1$).
* **Scientific Claim:** The 3-parameter domain-adapted logistic parameterization yields exact closed-form cdf/pdf/quantile mappings and allows interpretable low-noise prior weighting ($\mu_k = 0.25$).

### Figure 3: Average Training and Sampling Wall-Clock Times (`train_sample_speeds.pdf`)
* **Location:** Section 4.2, p. 9 (`s5_experiments.tex` L95–102, `fig:train_sample_speed`).
* **Axes & Scope:** Two horizontal bar charts comparing 7 models (`ARF`, `CTGAN`, `TVAE`, `TabDDPM`, `CoDi`, `TabSyn`, `CDTD`), excluding `SMOTE` and datasets `acsincome`, `diabetes`, `lending` (leaving 8 datasets: `adult`, `bank`, `beijing`, `churn`, `covertype`, `default`, `news`, `nmes`).
  * Left X-axis: `train time in min.` (`0` to `40+`).
  * Right X-axis: `sample time in sec. per 1000 samples` (`0` to `3+`).
* **Exact Values (verified verbatim from Tables 28–29 8-dataset averages, matching plotted bars):**
  * `CDTD` *(uses `CDTD (per feature)` column from Tables 28–29)*: **18.60 min** train, **0.73 s / 1k** sample.
  * `ARF`: **23.50 min** train, **2.83 s / 1k** sample.
  * `TVAE`: **24.71 min** train, **0.27 s / 1k** sample.
  * `TabDDPM`: **34.88 min** train, **2.17 s / 1k** sample.
  * `TabSyn`: **36.02 min** train, **0.85 s / 1k** sample.
  * `CTGAN`: **39.14 min** train, **0.36 s / 1k** sample.
  * `CoDi`: **41.05 min** train, **3.24 s / 1k** sample.
  * *Text note (`s5_experiments.tex` L106):* SMOTE is excluded with stated average `1377 s / 1k` (matching exact 8-dataset mean `1377.74 s / 1k`; 11-dataset mean is `1442.47 s / 1k`).
* **Scientific Claim:** Embedding-based categorical diffusion makes CDTD fastest to train among all 7 plotted models and fastest to sample among all diffusion baselines (`CDTD < TabSyn < TabDDPM < CoDi`).

### Figure 4: Remaining Signal in Categorical Embeddings vs Cardinality (`cardinality_comparison.pdf`)
* **Location:** Appendix A, p. 15 (`s9_appendix.tex` L9–14, `fig:cardinalities`).
* **Axes & Curves:** X-axis `noise level σ(t)` (log scale `10^-1` to `10^2`); Y-axis `signal in embeddings` ($\max_c (1 - \mathrm{CE}_c(t))$, linear `0.0` to `1.0`). Seven curves for uniform single categorical features with $C_j \in \{2, 3, 4, 5, 6, 7, 8\}$ classes in $d=4$ embedding space.
* **Plot-Read Values:**
  * All curves start at `1.0` for $\sigma \le 0.3$ and decay to $\approx 0.01\text{–}0.03$ by $\sigma \approx 10\text{–}20$.
  * At $\sigma = 1.0$: `2 classes` retains $\approx 0.94$ signal, `3 classes` $\approx 0.82$, `4 classes` $\approx 0.78$, `5 classes` $\approx 0.73$, `6/7/8 classes` $\approx 0.58\text{–}0.64$.
  * Half-signal ($0.5$) occurs at $\sigma \approx 2.0$ (`2 classes`) vs $\sigma \approx 1.1\text{–}1.2$ (`6–8 classes`).
* **Scientific Claim:** Lower-cardinality categorical embeddings require higher noise $\sigma(t)$ to erase the same amount of signal, motivating feature-/type-specific noise schedules.

### Figure 5: CDTD Score Model Architecture (`architecture_unconditional.pdf`)
* **Location:** Appendix K, p. 22 (`s9_appendix.tex` L298–304, `fig:architecture`).
* **Contents:** Block diagram showing inputs $x_{\text{cont},t}$ (dim $K_{\text{cont}}$) and $\mathrm{Enc}(x_{\text{cat}})_t$ (dim $16 \cdot K_{\text{cat}}$) concatenated into `Linear(256)`, summed (`+`) with `TimeEmb(256)` (`Positional Embedding(256)` $\to$ `SiLU(Linear(256))` $\to$ `Linear(256)`) and an unlabeled secondary `+` junction (representing optional target-$y$ conditioning for classification tasks per caption), followed by `5 × ReLU(Linear(796))`, branching to $K_{\text{cont}}$ scalar `Linear(1)` heads ($\hat{x}_{\text{cont},0}$) and $K_{\text{cat}}$ categorical `Linear(|C|)` heads ($P(x_{\text{cat}}=c)\,\forall c\in C$).
* **Scientific Claim:** Matches the TabDDPM/TabSyn MLP backbone (`~3M` trainable parameters on `adult`) with categorical embeddings replacing one-hot inputs.

### Figures 6–9: Learned Noise Schedules & CDF Fits on `acsincome` and `churn`
* **Locations:** Appendix P, pp. 28–29 (`s9_appendix.tex` L533–558; no LaTeX `\label`s).
* **Figure 6 (`learned_schedules_acsincome.pdf`, p. 28) & Figure 8 (`learned_schedules_churn.pdf`, p. 29):**
  * 3×2 grids (`Single`, `Per Type`, `Per Feature` rows). Left column: scaled noise level $\sigma_t \in [0, 1]$ vs timestep $t \in [0, 1]$ ($F^{-1}_{\mathrm{d.a.log},k}$). Right column: pdf $p(\sigma_t)$ vs scaled $\sigma_t \in [0, 1]$ ($f_{\mathrm{d.a.log},k}$).
  * **Plot-Read Values (`acsincome`, Fig. 6):** Single peaks at $p(\sigma_t) \approx 26$ near $\sigma_t \approx 0.02$. Per Type separates continuous (sharper peak $\approx 47$ near $\sigma_t \approx 0.005$) from categorical (peak $\approx 25$ near $\sigma_t \approx 0.02$), with categorical $\sigma_t$ staying below continuous for $t > 0.75$ before rising steeply near $t=1$. Per Feature spans peaks up to $\approx 70$ near $\sigma_t \approx 0.005\text{–}0.05$, with one curve diverging to $\sigma_t \approx 0.4$ by $t=0.9$.
  * **Plot-Read Values (`churn`, Fig. 8):** Single peaks at $\approx 20$ near $\sigma_t \approx 0.02$. Per Type peaks at $\approx 30$ (continuous, $\sigma_t \approx 0.008$) vs $\approx 20$ (categorical, $\sigma_t \approx 0.04$). Per Feature shows extreme spread — one light-green feature jumps straight to $\sigma_t \approx 0.85$ at $t \approx 0.05$ with pdf mode near $\sigma_t \approx 0.95$ (height $\approx 13$), illustrating slower convergence / instability of per-feature schedules noted in Sec. 4.2.
* **Figure 7 (`cdf_fit_acsincome.pdf`, p. 28) & Figure 9 (`cdf_fit_churn.pdf`, p. 29):**
  * 1×3 grids (`Single`, `Per Type`, `Per Feature`) plotting `Loss` (`0.0`–`1.0`) vs log-scaled $\sigma_t \in [10^{-4}, 10^0]$ for `fitted function` (solid) vs `true diffusion loss` (dashed).
  * **Plot-Read Observations:** Single achieves near-exact overlap across the entire sigmoid. Per Type fits categorical tightly while continuous shows slight left-tail overestimate around $\sigma_t \in [10^{-3}, 10^{-2}]$. Per Feature shows noisier fits and incomplete convergence on individual features (notably on `churn`, Fig. 9 right, where one feature's loss stays flat near 0 until $\sigma_t \approx 0.9$).
* **Scientific Claim:** Continuous and categorical features exhibit distinct optimal noise profiles; per-type schedules capture this cleanly whereas per-feature schedules can under-converge within 30k steps.

### Figures 10–12: Qualitative Distribution Comparisons
* **Locations:** Appendix Q, p. 30 (`s9_appendix.tex` L568–585; no LaTeX `\label`s).
* **Figure 10 (`adult_bivariate_pdf.pdf`):** 2×5 KDE contour grid (`age` in `[0, 80]` vs `educational-num` in `[2.5, 16]`) comparing `Real Data`, `SMOTE`, `ARF`, `CTGAN`, `TVAE`, `TabDDPM`, `CoDi`, `TabSyn`, `CDTD (per type)`, `CDTD (per feature)`. `CTGAN` and `TVAE` distort secondary education modes (`educational-num` $\approx 9, 13$) and leave holes; `CDTD (per type/feature)` closely track the multi-modal contour ridges of `Real Data`.
* **Figure 11 (`qualitative_compare.pdf`):** 2×4 grid (top: continuous KDE `Density`; bottom: categorical `Count` bars) across 4 datasets (`Adult`: `educational-num` & `marital-status`; `Bank`: `emp.var.rate` & `education`; `Churn`: `Call Failure` & `Age Group`; `NMES`: `health` & `region`) for Real + 9 models. Shows `TVAE`/`CTGAN` distorting spikes (e.g., `Bank education` cat 6 spiked >13k for TVAE vs ~7.5k Real; `NMES health` mode 1 smoothed down by TabSyn to ~0.17 vs ~0.35–0.40 Real).
* **Figure 12 (`qualitative_compare2.pdf`):** 2×4 grid across 4 datasets (`Beijing`: `pm2.5` & `cbwd`; `Default`: `AGE` & `EDUCATION`; `Lending`: `account_never_delinq_percent` & `loan_purpose`; `News`: `avg_positive_polarity` & `weekday_is_monday`; `CoDi` omitted on `Lending`). Shows `TabDDPM` creating a spurious second mode near `20` on `Lending account_never_delinq_percent` and overshooting `loan_purpose` cat 8 (~2500 vs ~500 Real), while `CDTD` closely tracks real marginals.
* **Scientific Claim:** CDTD reproduces multi-modal, skewed, and imbalanced continuous and categorical marginals as well as bivariate dependencies better than GAN/VAE/latent-diffusion baselines.

### Figures 13–23: Element-Wise Correlation Matrix Error Heatmaps (`correlation_matrices/corr_viz_<ds>.pdf`)
* **Locations:** Appendix R, pp. 31–34 (`s9_appendix.tex` L596–682, `fig:visualization_<ds>`).
* **Format & Scale:** For each of the 11 datasets, a 2-row heatmap grid displaying element-wise $|\mathrm{Corr}(\mathcal{D}_{\text{train}}) - \mathrm{Corr}(\mathcal{D}_{\text{syn}})|$ partitioned into `Cat.` and `Cont.` axis blocks (Pearson for cont-cont, Theil's U for cat-cat, correlation ratio for mixed), shared colorbar `[0, 0.02, 0.04, 0.06, 0.08, ≥0.1]`, plus a **`Real Test Set`** reference panel in the bottom-right slot (sampling-noise floor).
* **Per-Dataset Panel Coverage (11 datasets):**
  * **All 11 panels** (`SMOTE`, `ARF`, `TVAE`, `CTGAN`, `TabDDPM`, `CoDi`, `TabSyn`, `CDTD (single)`, `CDTD (per type)`, `CDTD (per feature)`, `Real Test Set`): `adult` (Fig. 14, p. 31), `bank` (Fig. 15, p. 31), `beijing` (Fig. 16, p. 32), `churn` (Fig. 17, p. 32), `default` (Fig. 19, p. 33), `news` (Fig. 22, p. 34), `nmes` (Fig. 23, p. 34).
  * **Exclusions matching text/tables:** `acsincome` (Fig. 13, p. 31: excludes `SMOTE`, `TabDDPM`); `covertype` (Fig. 18, p. 32: excludes `SMOTE`); `diabetes` (Fig. 20, p. 33: excludes `TabDDPM`, `CoDi`); `lending` (Fig. 21, p. 33: excludes `CoDi`).
* **Visual Reading (verified on `adult`, Fig. 14):** `TVAE`, `CTGAN`, `CoDi`, and `TabSyn` exhibit widespread saturated errors ($\ge 0.1$, dark crimson cells) across Cat-Cat and Cat-Cont blocks, whereas `CDTD (per type)` and `CDTD (per feature)` nearly match the pale `Real Test Set` floor ($<0.02$ on almost all pairs).
* **Scientific Claim:** CDTD captures within-type and cross-type (Cat–Cont) correlations dramatically closer to the finite-sample test-set floor than all competing tabular generative models.

### Figure 24: Sample Quality vs Sampling Time (`time_vs_metrics_1.pdf`)
* **Location:** Appendix U, p. 40 (`s9_appendix.tex` L1144–1150, `fig:time_vs_metrics_1`).
* **Axes & Scope:** 2×2 scatter plots of `Sampling Time (sec / 1000 samples)` (`0` to `15.5`) vs `Detection Score` (`0.68–1.00`), `L2 Distance of Correlation Matrices` (`0.5–2.2`), `JSD` (`0.005–0.115`), and `WD` (`0.003–0.025`). Averages over the **7 complete datasets** (`adult`, `bank`, `beijing`, `churn`, `default`, `news`, `nmes`; excludes `acsincome`, `covertype`, `diabetes`, `lending`). Color coding: blue = non-diffusion (`SMOTE`, `ARF`, `CTGAN`, `TVAE`), orange = diffusion baselines (`TabDDPM`, `CoDi`, `TabSyn`), **red** = `CDTD` *(note: caption only mentions orange for diffusion models and omits red)*.
* **Exact Plotted Coordinates (verified verbatim against 7-dataset means of Tables 12–15 & Table 29; `CDTD` uses `CDTD (per type)` for metrics and `CDTD (per feature)` Table 29 for sampling time):**

| Model | Sample Time (s/1k) | Detection ($\downarrow$) | $L_2$ Corr ($\downarrow$) | JSD ($\downarrow$) | WD ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CDTD` *(red)* | `0.55` | `0.690` | `0.511` | `0.010` | `0.004` |
| `TVAE` *(blue)* | `0.27` | `0.968` | `1.818` | `0.109` | `0.023` |
| `CTGAN` *(blue)* | `0.37` | `0.990` | `2.090` | `0.090` | `0.021` |
| `TabSyn` *(orange)* | `0.85` | `0.831` | `1.310` | `0.037` | `0.013` |
| `ARF` *(blue)* | `1.84` | `0.952` | `1.205` | `0.006` | `0.012` |
| `TabDDPM` *(orange)* | `2.13` | `0.732` | `2.114` | `0.024` | `0.009` |
| `CoDi` *(orange)* | `3.08` | `0.956` | `1.324` | `0.036` | `0.024` |
| `SMOTE` *(blue)* | `15.51` | `0.840` | `0.589` | `0.041` | `0.004` |

* **Scientific Claim:** CDTD sits on or dominates the quality–speed Pareto frontier across all four fidelity metrics, avoiding SMOTE's poor scaling (`15.5 s/1k` even on the 7 smaller datasets).

### Figure 25: ML Efficiency & DCR vs Sampling Time (`time_vs_metrics_2.pdf`)
* **Location:** Appendix U, p. 40 (`s9_appendix.tex` L1153–1159, `fig:time_vs_metrics_2`).
* **Axes & Scope:** 2×2 scatter plots of `Sampling Time (sec / 1000 samples)` (`0` to `15.5`, 7-dataset mean) vs raw `F1` (`0.67–0.78`), raw `AUC` (`0.848–0.900`), raw `RMSE` (`0.58–1.60`), and raw `DCR` (`1.25–3.65`), with a vertical dotted line for `Real Data` / `Test Set`.
* **CRITICAL PAPER-INTERNAL ANOMALY (Discovered in Stage 1):**
  * Caption claims: *"Only datasets for which we could retrieve results from all models are included, this excludes `acsincome`, `covertype`, `diabetes`, `lending`."*
  * While `F1` (4 clf datasets: `adult`, `bank`, `churn`, `default`), `AUC` (same 4), `DCR` (7 datasets), and the Y-axis sampling times obey this exact 7-dataset filter, the **bottom-left `RMSE` panel anomalously plots the `nanmean` over ALL 5 regression datasets (`acsincome`, `beijing`, `lending`, `news`, `nmes`)** — i.e., `Real = 0.709` (dotted line), `CDTD = 0.700`, `TabSyn = 0.602`, `TabDDPM = 0.740` *(4 datasets, missing `acsincome`)*, `ARF = 0.741`, `SMOTE = 0.769` *(4 datasets, missing `acsincome`)*, `CoDi = 1.036` *(4 datasets, missing `lending`)*, `CTGAN = 1.343`, `TVAE = 1.576` — instead of the 3-dataset (`beijing`, `news`, `nmes`) mean (`Real = 0.904`, `CDTD = 0.876`, `TVAE = 2.140`)! Thus models in the RMSE panel are averaged over **unmatched dataset subsets**.
* **Exact Plotted Coordinates:**

| Model | Sample Time (s/1k, 7 ds) | F1 (4 clf ds; Real=`0.772`) | AUC (4 clf ds; Real=`0.899`) | RMSE (**All 5 reg ds `nanmean`**; Real=`0.709`) | DCR (7 ds; Test=`1.761`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CDTD` *(red)* | `0.55` | `0.773` | `0.894` | `0.700` *(5 ds)* | `1.400` |
| `TVAE` *(blue)* | `0.27` | `0.705` | `0.854` | `1.576` *(5 ds)* | `2.569` |
| `CTGAN` *(blue)* | `0.37` | `0.694` | `0.849` | `1.343` *(5 ds)* | `3.585` |
| `TabSyn` *(orange)* | `0.85` | `0.669` | `0.868` | `0.602` *(5 ds)* | `2.513` |
| `ARF` *(blue)* | `1.84` | `0.714` | `0.883` | `0.741` *(5 ds)* | `2.694` |
| `TabDDPM` *(orange)* | `2.13` | `0.767` | `0.893` | `0.740` *(4 ds, no `acsincome`)* | `1.651` |
| `CoDi` *(orange)* | `3.08` | `0.730` | `0.877` | `1.036` *(4 ds, no `lending`)* | `2.246` |
| `SMOTE` *(blue)* | `15.51` | `0.767` | `0.892` | `0.769` *(4 ds, no `acsincome`)* | `1.299` |

* **Scientific Claim:** CDTD achieves near-real downstream predictive performance (`F1`, `AUC`, `RMSE`) and balanced privacy (`DCR` near real test set) at sub-second sampling speed per 1,000 rows.
