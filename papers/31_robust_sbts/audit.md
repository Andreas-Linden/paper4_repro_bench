# Paper Audit: Robust SBTS (`31_robust_sbts`)

* **Paper ID:** `31_robust_sbts` (Category D, Roster #31)
* **Title:** *Robust time series generation via Schrödinger Bridge: a comprehensive evaluation*
* **arXiv Version Audited:** `arXiv:2503.02943v3` (`cs.LG`, `eess.SY`; v1: `2025-03-04`, v2: `2025-03-08`, v3: `2025-10-24`)
* **Venue:** 6th ACM International Conference on AI in Finance (**ICAIF '25**), November 15–18, 2025, Singapore, Singapore (DOI: `10.1145/3768292.3770391`).
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repo `https://github.com/alexouadi/SBTS` (`master`, commit `b42c0d7248cbec35ced25d9bdf184bbc1d742b84`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2503.02943.pdf`, `src/RobustTimeSeriesGeneration.tex`, `src/sample-base.bib`, `src/00README.json`, and `src/figures/*.PNG`). Stages 2–5 were audited exclusively against a clean clone of `alexouadi/SBTS` after Stage 1 was sealed and programmatically verified on disk.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `alouadi2025robustsbts`).
* **Authors:** Alexandre Alouadi, Baptiste Barreau, Laurent Carlier, Huyên Pham.
* **Emails:** `alexandre.alouadi@polytechnique.edu`, `baptiste.barreau@bnpparibas.com`, `laurent.carlier@bnpparibas.com`, `huyen.pham@polytechnique.edu`.
* **Affiliations:**
  * Alexandre Alouadi: École Polytechnique & BNP PARIBAS CIB, Global Markets, Paris, France.
  * Baptiste Barreau, Laurent Carlier: BNP PARIBAS CIB, Global Markets, Paris, France.
  * Huyên Pham: École Polytechnique, Paris, France.
* **Venue & Formatting Provenance:**
  * Compiled PDF (`2503.02943.pdf`, **8 pages**, two-column `acmart` `sigconf` layout) carries the official ACM ICAIF '25 camera-ready copyright block (`ICAIF '25, November 15–18, 2025, Singapore, Singapore`, `ACM ISBN 979-8-4007-2220-2/2025/11`, `DOI: 10.1145/3768292.3770391`) and arXiv margin stamp `arXiv:2503.02943v3 [cs.LG] 24 Oct 2025`.
  * `arxiv_meta.xml` lists categories `cs.LG` (primary) and `eess.SY`, `arxiv:doi` = `10.1145/3768292.3770391`, and `arxiv:comment` = **`9 pages`** (contradicting the compiled 8-page PDF and ACM Reference Format string `"8 pages"` on p. 1).
  * arXiv submission history: `v1` (`2025-03-04 19:01:30 UTC`), `v2` (`2025-03-08 15:12:00 UTC`), `v3` (`2025-10-24 12:49:52 UTC`).
  * The arXiv source tarball contains two identical copies of the LaTeX/figure tree: root `RobustTimeSeriesGeneration.tex` + `figures/` (compiled) and `SBTS_robustness_ICAIF/` (ignored via `00README.json`).
* **Paper-Claimed Code URL (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Code (Abstract, p. 1, `RobustTimeSeriesGeneration.tex` L125):** `https://github.com/alexouadi/SBTS` (no license stated in paper).
  * **No explicit URLs are given in the paper** for any baseline repository or dataset download; datasets and evaluator code are referenced only via bibliography citations (`Yoon et al. 2019` for TimeGAN/Stock/Sine/AR/GRU scores; `Candanedo et al. 2017` for UCI Energy; `De Vito et al. 2008` for UCI Air; `Tao et al. 2024` for Multi-Stocks/fBM/PCFGAN evaluator; `Hamdouche et al. 2023` for GARCH & core SBTS formulation).

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **SBTS (Schrödinger Bridge Time Series)** is a **training-free, nonparametric kernel-density-estimated continuous-time Schrödinger Bridge** for continuous multivariate time series $(X_{t_1}, \dots, X_{t_N}) \in (\mathbb{R}^d)^N$ over a discrete time grid $\mathrm{T} = \{t_1, \dots, t_N = T\}$, building directly on Hamdouche, Henry-Labordère & Pham (2023) (`#32` in roster).
  * **Stochastic Control / Entropic OT Formulation (Section 2.2, Eq. 2):** Solves
    $$\min_\alpha \mathbb{E}_{\mathbb{P}}\!\left[\int_0^T \|\alpha_t\|^2\,dt\right] \quad \text{s.t.}\quad dX_t = \alpha_t\,dt + dW_t^{\mathbb{P}},\quad X_0 = \mathbf{0},\quad (X_{t_1}, \dots, X_{t_N}) \overset{\mathbb{P}}{\sim} \mu,$$
    fixing unit diffusion volatility $\sigma = 1$ (constant isotropic Brownian reference measure $\mathbb{W}^1$).
  * **Closed-Form Optimal Drift (Theorem 2.1, Eq. 3):** On each interval $t \in [t_i, t_{i+1})$, the optimal drift $\alpha_t^* = a^*(t, X_t; \mathbf{X}_{\eta(t)})$ (with $\eta(t) = \max\{t_i : t_i \le t\}$) is a conditional expectation ratio weighted by the Brownian-bridge Radon–Nikodym kernel
    $$F_i(t, x_i, x, x_{i+1}) = \exp\!\left(-\frac{\|x_{i+1} - x\|^2}{2(t_{i+1} - t)} + \frac{\|x_{i+1} - x_i\|^2}{2(t_{i+1} - t_i)}\right).$$
  * **Nonparametric Kernel Estimator (Eq. 4):** Approximates $a^*$ directly from $M$ empirical trajectories $\{\mathbf{X}_{t_N}^{(m)}\}_{m=1}^M$ via Nadaraya–Watson weighting using a compactly supported **biweight (quartic) kernel** $K_h(x) = \frac{1}{h^d}(1 - \|x/h\|^2)^2 \mathbf{1}_{\|x\| < h}$ (or per-feature product kernel $K_h(x) = \prod_{k=1}^d \frac{1}{h_k}(1 - |x_k/h_k|^2)^2 \mathbf{1}_{|x_k| < h_k}$, Sec. 3 p. 3):
    $$\hat{a}(t, x; \mathbf{x}_i) = \frac{1}{t_{i+1} - t}\frac{\sum_{m=1}^M (X_{t_{i+1}}^{(m)} - x) F_i(t, X_{t_i}^{(m)}, x, X_{t_{i+1}}^{(m)}) \tilde{K}_i^m}{\sum_{m=1}^M F_i(t, X_{t_i}^{(m)}, x, X_{t_{i+1}}^{(m)}) \tilde{K}_i^m}, \qquad \tilde{K}_i^m = \prod_{j=1}^i K_h(x_j - X_{t_j}^{(m)}).$$
* **Three Algorithmic Additions by Alouadi et al. (Sections 3 & 6):**
  1. **Finite Markovian Order-$k$ Kernel Truncation (Section 3, p. 3):** Replaces the full history product $\tilde{K}_i^m = \prod_{j=1}^i K_h(\cdot)$ (which collapses to $0$ on long series due to the compact support indicator $\mathbf{1}_{\|x_j - X_{t_j}^{(m)}\| < h}$) with a sliding $k$-step product $\tilde{K}_{k,i}^m = \prod_{j=i-k+1}^i K_h(x_j - X_{t_j}^{(m)})$.
  2. **Predictive Holdout Bandwidth & Markov-Order Selection (Section 3, Eq. 5):** Given training paths $X$ ($M$ samples), validation/test paths $Y$ ($Q$ samples), and candidate grid $(h, k)$, simulates $L$ one-step-ahead realizations $\hat{Y}_{t_N}^{q,l}$ conditioned on $(Y_{t_1}^q, \dots, Y_{t_{N-1}}^q)$ and selects $(h^*, k^*)$ minimizing $MSE_h = \frac{1}{Q}\sum_{q=1}^Q \left|\frac{1}{L}\sum_{l=1}^L \hat{Y}_{t_N}^{q,l} - Y_{t_N}^q\right|^2$.
  3. **Variance-Matching Increment Scaling (Section 6, p. 6):** Because the unit-diffusion SDE has theoretical increment variance $\Delta t$, rescales stationary increments/log-returns via $\tilde{R}_{t_1:t_N} = R_{t_1:t_N} \times \frac{\sqrt{\Delta t}}{\sigma(R_{t_1:t_N})}$ prior to bridge simulation and multiplies generated increments by $\frac{\sigma(R_{t_1:t_N})}{\sqrt{\Delta t}}$ afterward.
* **Mixed-Type Handling:** **Continuous-only** ($\mathbb{R}^d$). No discrete, categorical, static metadata, or missing-mask mechanism exists.
* **Backbone, Training Objective & Parameter Count:**
  * **Zero neural network / zero learnable parameters (`0` trainable weights; no gradient training).** Generation is purely lazy nonparametric SDE simulation using all $M$ stored training trajectories (accelerated via **Numba** on CPU, App. C p. 8).
  * Only 2–3 scalar/vector hyperparameters: bandwidth $h > 0$ (or $h \in \mathbb{R}_+^d$), Markov order $k \in \{1, \dots, N\}$, time increment $\Delta t_i$, and Euler sub-steps $N^\pi$ per interval $[t_i, t_{i+1})$.
* **Conditioning Mechanism:** Unconditional path-space generation (though the sequential Markov kernel naturally supports prefix continuation from $(Y_{t_1}, \dots, Y_{t_{N-1}})$ as used in Eq. 5 for bandwidth tuning; no general imputation or external-metadata conditioning is evaluated).
* **NFE / Sampling Cost (Appendix B & C, pp. 4, 8):**
  * **Discretization:** Euler–Maruyama integration with **$N^\pi = 200$ sub-steps per time interval $[t_i, t_{i+1})$** (stated for OU & Heston in App. C; **omitted** for Tables 1–3!). For a length-$N$ series, total SDE steps = $(N-1) \times N^\pi$ (e.g., `251 × 200 = 50,200` Euler steps per OU trajectory; `99 × 200 = 19,800` per Heston trajectory; `23 × 200 = 4,600` if $N^\pi=200$ on `W=24`), with each step costing $O(M \cdot d)$ kernel/exponential evaluations.
  * **Wall-Clock Runtime (12-core Broadwell CPU @ 2.6 GHz + Numba):** `659 s` (`~11 min`) for `1,000` OU paths (`L=252, k=1, h=0.6, N^π=200`); `548 s` (`~9.1 min`) for `1,000` Heston paths (`L=100, k=1, h=0.4, N^π=200`); Section 4.3 says *"at most a couple of hours to generate all the samples"* for SOTA benchmarks.
* **Sequence Length & Extrapolation Contract:** Fixed discrete grid $\{t_1, \dots, t_N\}$ matched to training window length $N$ (`N=10` for Multi-Stocks/fBM; `N=24` for Stock/Energy/Air/Sine/AR; `N=100` for Heston & Fig. 1 GARCH; `N=252` for OU, Fig. 2 GARCH & Apple, Fig. 6 OU). No out-of-grid horizon extrapolation beyond $t_N$ is formulated (because Eq. 4 indexes empirical training snapshots $X_{t_i}^{(m)}, X_{t_{i+1}}^{(m)}$ directly at grid index $i$).

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (4 Numbered Tables Total: 3 Main Body + 1 Appendix)

All 4 numbered tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (**4 CSV files, 54 total data rows**):

| Table # | CSV File | PDF Location | LaTeX Label | Rows | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 4.3, p. 4 | `tab:real_data` | 24 | Real-world `W=24` benchmark: `Disc. Score` & `Pred. Score` × 12 methods (`TSGM-VP`, `TSGM-subVP`, `ImagenTime`, `T-Forcing`, `P-Forcing`, `TimeGAN`, `RCGAN`, `C-RNN-GAN`, `TimeVAE`, `WaveGAN`, `COT-GAN`, `SBTS`) × 3 datasets (`Stocks`, `Energy`, `Air`). Caption erroneously says *"highest scores are denoted in bold"* (actually lowest/best). `ImagenTime` `Air` = `N/A`. |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 4.3, p. 4 | `tab:toy_data` | 18 | Toy `W=24` benchmark: `Disc. Score` & `Pred. Score` × 9 methods (`T-Forcing`, `P-Forcing`, `ImagenTime`, `TimeGAN`, `RCGAN`, `C-RNN-GAN`, `WaveNet`, `WaveGAN`, `SBTS`) × 2 datasets (`Sine`, `AR`). `ImagenTime` `AR` = `N/A`. |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 4.3, p. 5 | `tab:additional_results` | 10 | Tao et al. (2024) `L=10` benchmark: 5 metrics (`Auto-C.`, `Cross-C.`, `Disc. score`, `Pred. score`, `ONND`) × 4 methods (`RCGAN`, `TimeGAN`, `PCFGAN`, `SBTS`) × 2 datasets (`fBM`, `Stock` [= `Multi-Stocks`]). `Stock Auto-C.` best cell (`SBTS .192±.008`) is unbolded. |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | App. C, p. 8 | `tab:params_combined_resized` | 2 | Parameter settings (`Range` and `Fixed`) for Ornstein–Uhlenbeck ($\theta, \mu, \sigma$) and Heston ($\kappa, \theta, \xi, \rho, r$) robustness experiments. |

* **Boldface (Best) Highlights Recorded:**
  * **Table 1 (`Disc. Score`):** `Stocks` = `SBTS` (`.010±.008`); `Energy` = `ImagenTime` (`.040±.004`, while `SBTS` is `.356±.020`, ranking 6th of 12); `Air` = `SBTS` (`.036±.016`).
  * **Table 1 (`Pred. Score`):** `Stocks` = `SBTS` (`.017±.000`); `Energy` = `SBTS` (`.072±.001`); `Air` = 3-way bold tie `TSGM-VP` (`.005±.000`), `TSGM-subVP` (`.005±.000`), `SBTS` (`.005±.001`). *(See Anomaly #1 below regarding physically impossible Predictive Score gains on Stocks and Energy!)*
  * **Table 2 (`Disc. Score` & `Pred. Score`):** `Sine` = `TimeGAN` bold on both (`.011±.008`, `.093±.019`; `SBTS` `.061±.010`, `.095±.002`); `AR` = `SBTS` bold on both (`.034±.003`, `.092±.007`).
  * **Table 3 (`fBM` & `Stock`/`Multi-Stocks`):** `SBTS` bold on all 5 `fBM` metrics and on `Stock` `Cross-C.` (`.032±.001`), `Disc. score` (`.012±.010`), `Pred. score` (`.008±.000`); `PCFGAN` bold on `Stock ONND` (`.016±.000` vs `SBTS .025±.000`); `Stock Auto-C.` has **no bold cell** despite `SBTS` (`.192±.008`) beating `PCFGAN` (`.198±.003`).

#### Compiled Figures (8 Numbered Figures Covering 9 PNGs + 4 Unused PNGs = 13 Unique PNG Assets)

Full per-figure audit (separating Caption/Text Claims vs direct `read_file` Plot-Read Observations on every high-res PNG) is documented in [`figures_paper.md`](figures_paper.md):
* **Main-Body Figures (Figures 1–6, pp. 3–6):** GARCH(2) bandwidth visual comparison (Fig. 1), empirical `MSE_h` bandwidth/Markov-order curves on GARCH & unlisted Apple dataset (Fig. 2), Stock base-one & AR trajectory comparisons (Fig. 3), random-parameter OU MLE parameter KDEs (Fig. 4 — reveals undisclosed $\sigma$ collapse!), random-parameter Heston MLE parameter KDEs (Fig. 5 — filename `heston_distrib_100.PNG` contradicts Sec. 5.2's length 252!), and low-volatility OU scaling demonstration (Fig. 6).
* **Appendix Figures (Figures 7–8, p. 8):** Fixed-parameter OU MLE KDEs (Fig. 7) and fixed-parameter Heston MLE KDEs (Fig. 8 — dashed `Real` line at $\theta \approx 0.02$ contradicts Table 4's $\theta = 0.5$!).
* **Unused Assets (`00README.json` `ignore`):** `h_plot.PNG`, `ou_252_plot.PNG`, `ou_cov_map_252.PNG`, `ou_var_quad_252.PNG` (directly corroborates OU $\sigma$-collapse via quadratic variation!).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (7 Listed Benchmark Datasets + 4 Additional Datasets in Sections 3, 5 & 6 = 11 Total)

| Dataset | Type | Dim ($d$) | Seq. Len ($N$) | Paper Description & Claimed Source | Tasks / Tables / Figures |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Stock** | Real | 6 | 24 *(Fig. 3 plots 25 pts `0..24`)* | Google daily historical OHLCV + Adj Close, 2004–2019 (Yoon et al. 2019) | Table 1, Fig. 3a |
| **Energy** | Real | 28 | 24 | UCI Appliances Energy Prediction (Candanedo et al. 2017) | Table 1 |
| **Air** | Real | 13 | 24 | UCI Air Quality Italian city hourly gas sensors (De Vito et al. 2008) | Table 1 |
| **Multi-Stocks** *(labeled `Stock` in Table 3)* | Real | 5 | 10 | Daily log returns of 5 US stocks, 2010–2020 (Tao et al. 2024) | Table 3 |
| **Sine** | Synthetic | 5 | 24 | Independent sinusoids $x_i(t) = \sin(2\pi\eta t + \theta)$, $\eta \sim \mathcal{U}[0,1]$, $\theta \sim \mathcal{U}[-\pi,\pi]$ (Yoon et al. 2019) | Table 2 |
| **AR** | Synthetic | 5 | 24 *(Fig. 3 plots 25 pts `0..24`)* | Multivariate Gaussian AR(1), $\phi=0.5, \sigma=0.8, x_0=0$ (Yoon et al. 2019) | Table 2, Fig. 3b |
| **fBM** | Synthetic | *Unstated* | 10 | Fractional Brownian Motion with Hurst $H = 1/4$ (Tao et al. 2024) | Table 3 |
| **GARCH(2)** | Synthetic | 1 | 100 (Fig. 1) / 252 (Fig. 2) | $X_{t_{i+1}} = \sigma_{t_{i+1}}\epsilon_{t_{i+1}}$, $\sigma_{t_{i+1}}^2 = 5 + 0.4 X_{t_i}^2 + 0.1 X_{t_{i-1}}^2$, $\epsilon \sim \mathcal{N}(0, 0.1)$ (Hamdouche et al. 2023) | Figs. 1 & 2 |
| **Apple** *(unlisted in Sec. 4.1/App. A)* | Real | 1 | 252 | "Apple close daily return" (Fig. 2) / "Apple close price" (unused `h_plot.PNG`); source & dates unstated | Fig. 2 |
| **Ornstein–Uhlenbeck (OU)** | Synthetic | 1 | 252 | $dX_t = \theta(\mu - X_t)dt + \sigma dW_t$, $\Delta t = 1/252$; `Range` & `Fixed` (Table 4) + low-vol $\sigma=0.001$ (Fig. 6) | Figs. 4, 6, 7; Table 4 |
| **Heston** | Synthetic | 2 | **252 (Sec. 5.2) vs 100 (App. C & Fig. 5)** | 2D stochastic-volatility SDE $(X_t, v_t)$, $\Delta t = 1/252$; `Range` & `Fixed` (Table 4) | Figs. 5, 8; Table 4 |

#### Data Preprocessing, Scaling & Stationarity Transforms (Section 4.3, Section 6, Appendix A & B.1)

* **Log-returns → Base-One Reconstruction (`Stocks`, `Air`):** Section 4.3 (p. 4) and Appendix A (p. 8) state SBTS requires stationary inputs, so `Stocks` and `Air` are first transformed into **log-returns** for simulation, then inverted back to a **base-one scale** (every window starts at $1.0$, visible in Fig. 3a).
  * *Critical omission:* Does not state how negative or zero values (`-200` missing-value sentinels in UCI Air Quality!) are handled before taking $\log$, nor how `Energy` (`standard normalization`, App. A) or `Sine`/`AR`/`Multi-Stocks`/`fBM` are scaled.
* **Variance-Matching Rescaling (Section 6, p. 6):** $\tilde{R}_{t_1:t_N} = R_{t_1:t_N} \times \frac{\sqrt{\Delta t}}{\sigma(R_{t_1:t_N})}$, where $\sigma(R_{t_1:t_N}) \in \mathbb{R}^d$ is the empirical standard deviation. Exact scope of $\sigma$ (global vs train-only, per-channel vs global) and which datasets received Section 6 scaling are **not explicitly tabulated**.
* **Asymmetric Metric Scaling (Appendix B.1, p. 8):**
  * **Discriminative Score:** Computed on the inverted data in **base-one scale** (for Stocks/Air; unstated for Energy/Sine/AR) — NOT TimeGAN's global `[0, 1]` MinMax-scaled raw series!
  * **Predictive Score:** Computed *"on these data after applying min-max scaling to ensure consistency with SOTA methods"* — unclear whether MinMax is fit on the base-one windows (whose range is tiny around `1.0` compared to 2004–2019 Google prices!) or on real+synthetic jointly or separately.
* **Windowing / Stride / Row Counts:** **Completely omitted** for `Stock`, `Energy`, `Air`, `Multi-Stocks`, and `Apple`. Exact raw CSV row counts, sliding window stride, chronological ordering, and train/test sizes ($M, Q, L$) for bandwidth tuning are **never stated**.
* **Hyperparameters $(h, k, \Delta t, N^\pi)$:**
  * Explicitly reported ONLY for: `Multi-Stocks` (`h=0.2, Δt=1/252, 1000 samples`), `fBM` (`h=0.2, Δt=1/10, 10000 samples`), `OU` (`h=0.6, k=1, Δt=1/252, N^π=200, 1000 samples`), `Heston` (`h=0.4, k=1, Δt=1/252, N^π=200, 1000 samples`), and Fig. 6 low-vol `OU` (`h=0.2, k=1, Δt=1/252`).
  * **COMPLETELY OMITTED** for ALL FIVE Table 1 & Table 2 datasets (`Stocks`, `Energy`, `Air`, `Sine`, `AR`): no $h$ (scalar vs per-feature vector), no $k$, no $\Delta t$, and no $N^\pi$ are reported anywhere in the paper!

#### Split Topology & Authors' Exact Motivation

The paper uses **three distinct experimental regimes**, none of which defines a formal held-out generator test set for final scoring:

1. **Unconditional `W=24` SOTA Benchmark (Tables 1 & 2; `Stocks`, `Energy`, `Air`, `Sine`, `AR`):**
   * *Split Topology:* **`NO_HOLDOUT_POPULATION`** (inherited from TimeGAN, Yoon et al. 2019), with an unspecified train/validation split ($X$ of size $M$, $Y$ of size $Q$) described conceptually in Section 3 only for $(h, k)$ bandwidth selection.
   * *Authors' Exact Motivation:* Section 1 & Section 4.1 state the paper aims to *"establish a benchmark of our method by comparing it with SOTA, using their own metrics"* and *"used time series of length 24, in line with SOTA methods."* Baseline numbers in Tables 1 & 2 are copied directly from existing papers (`TSGM`, `ImagenTime`, `TimeGAN`).
   * *Sampling & Eval Split:* Appendix B.1 states the post-hoc GRU is trained on **`3,000` synthetic samples and `3,000` randomly selected real samples** (without clarifying whether real samples are held out from the $M$ empirical kernel paths stored inside SBTS!).
2. **Short-Horizon Financial & Rough-Path Benchmark (`L=10`, Table 3; `Multi-Stocks`, `fBM`):**
   * *Split Topology:* **`NO_HOLDOUT_POPULATION`** (following Tao et al. 2024 / PCF-GAN; `1,000` generated samples for Multi-Stocks, `10,000` for fBM).
   * *Authors' Exact Motivation:* Appendix A states *"sample length was set to 10 to maintain consistency with the values reported in the referenced papers"* (`Tao et al., 2024`), adding Auto-Correlation, Cross-Correlation, and ONND metrics alongside Discriminative/Predictive scores.
3. **Parametric "Distribution-of-Distributions" MLE Robustness Tests (Section 5, Table 4, Figs. 4, 5, 7, 8; `OU` `L=252` & `Heston` `L=100/252`):**
   * *Split Topology:* **`NO_HOLDOUT_POPULATION` (Simulated Reference Population, $M = 1,000$ synthetic vs $1,000$ real simulated paths)**.
   * *Authors' Exact Motivation:* Section 5.1 states *"The primary objective of this assessment is to determine whether the model can effectively capture a 'distribution of distributions'"* by sampling SDE parameters uniformly over wide intervals (`Range`) vs single point (`Fixed`) and comparing per-path MLE parameter distributions of real vs SBTS trajectories.

#### Evaluation Protocol (Section 4.2, Section 5.1, Appendix B)

* **Discriminative Score (Tables 1 & 2, Appendix B.1):**
  * Unidirectional GRU binary classifier; **hidden dim = `4`**, **`2` layers**, `2,000` epochs (unclear if iterations or full epochs!), batch size `128`, trained on `3,000` synthetic + `3,000` randomly selected real samples; computed on **base-one** inverted data; averaged over **`10` runs** (`mean ± SD`).
  * *Mismatch with TimeGAN (`Yoon et al., 2019`):* Paper claims *"we employed the exact same code ... as detailed in [32]"*, yet TimeGAN's official code uses a **1-layer** GRU with `hidden_dim = int(dim / 2)` (NOT 2-layer with fixed hidden dim 4!), trains on ALL windows (not `3,000`), and evaluates in `[0, 1]` MinMax space (not base-one)!
* **Predictive Score (Tables 1 & 2, Appendix B.1):**
  * Unidirectional **1-layer** GRU with `hidden_dim = max(d/2, 1)`, predicting the $d$-th (last) feature at steps $t_2 \dots t_N$ from the first $d-1$ features at $t_1 \dots t_{N-1}$; trained on `3,000` synthetic samples (`2,000` epochs, batch size `128`), tested on `3,000` real samples after MinMax scaling; averaged over **`10` runs** (`mean ± SD`). *(Note: TimeGAN uses `5,000` iterations, not `2,000`.)*
* **Table 3 Metrics (`Auto-C.`, `Cross-C.`, `Disc. score`, `Pred. score`, `ONND`):**
  * Reuses Tao et al. (2024) code with **`5` runs** per test; exact formulas for Auto-C., Cross-C., and ONND (Leznik et al. 2022) are not written in the paper.
* **Section 5 MLE Parameter Recovery:**
  * Exact Gaussian transition MLE for OU (Sec. 5.1, p. 5) and Euler bivariate-Gaussian approximate MLE for Heston (Sec. 5.1, p. 5); trims plots to `1st–99th` percentiles; reports qualitative KDE plots only (**zero quantitative divergence metrics** such as Wasserstein-1 or KS distance between `Data` and `SBTS` parameter distributions!).
* **Hardware & Seeds:**
  * CPU: 12-core Intel Broadwell @ 2.6 GHz + Numba (for SBTS simulation); GPU: 1× NVIDIA A100 SXM4 40 GB (for GRU Discriminative & Predictive scores).
  * **Zero random seeds** are reported anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **CRITICAL — Physically Impossible / Oracle-Beating Predictive Scores on `Stocks` and `Energy` (Table 1 vs Known Real-Data Lower Bounds):**
   * On **`Energy`**, every single SOTA baseline in Table 1 (`ImagenTime .250`, `TSGM-subVP .252`, `TSGM-VP .257`, `COT-GAN .260`, `TimeVAE .268`, `TimeGAN .273`) hits or exceeds **`0.250`** — the exact mathematical Bayes-optimal MAE lower bound $\mathbb{E}[|U(0,1) - 0.5|] = 0.2500$ for predicting UCI Energy's last column (`rv2`, i.i.d. uniform white noise in `[0, 1]`). Yet `SBTS` reports **`0.072 ± 0.001`** (**3.5× below the theoretical minimum!**).
   * On **`Stocks`**, every SOTA baseline in Table 1 reports `0.036 – 0.044` (matching TimeGAN/Diffusion-TS's real-data oracle `0.036 ± 0.001`), yet `SBTS` reports **`0.017 ± 0.000`** (**more than 2× better than the real-data oracle!**).
   * Combined with Appendix B.1 admitting that SOTA rows are copied from prior papers while `SBTS` converts data to base-one / standard-normalized windows and evaluates with a different sample size (`3,000`), iteration count (`2,000`), and scaling pipeline, **Table 1's `SBTS` row is demonstrably not evaluated on the same data/scaling/column contract as the copied SOTA baselines!** *(Stage 2 must identify the exact root cause in code.)*
2. **CRITICAL — Direct Text-vs-Figure Contradiction on Ornstein–Uhlenbeck Volatility Collapse (Section 5.2 p. 5 vs Figure 4 p. 6 & Unused `ou_var_quad_252.PNG`):**
   * Section 5.2 prose claims *"For the Ornstein-Uhlenbeck data, our results presented in Figure 4 show that the estimated parameters are **remarkably consistent** between the real and synthetic data"*.
   * Direct inspection of Figure 4 (`ou_distrib_252.PNG`, right panel `Distribution of params σ`) proves the exact opposite: `Real` and `Data` are uniform on `[0.1, 0.5]` (density `~2.5`), whereas **`SBTS` collapses sharply into a narrow Gaussian peak at `σ ≈ 0.275` (density `~7.1`)**! Unused `ou_var_quad_252.PNG` confirms the same collapse in quadratic variation (`~0.08`). Tellingly, Section 5.2's *Heston* paragraph (p. 6) slips and writes *"an averaged value for **$\sigma$**"* (an OU parameter absent from Heston!).
3. **CRITICAL — Heston Sequence Length Contradiction (`252` vs `100`, Section 5.2 vs Appendix C & Figure 5 Filename):**
   * Section 5.2 (p. 5) states *"we generated 1000 time series of length **252** for **both** the Ornstein-Uhlenbeck and Heston processes"*, whereas Appendix C (p. 8) states *"Heston time series of length **100**"* and the compiled asset is literally named `heston_distrib_100.PNG`.
4. **CRITICAL — Table 4 vs Figure 8 Heston Fixed Parameter Contradiction (`θ = 0.5` vs `θ ≈ 0.02`):**
   * Table 4 (p. 8) reports Heston `Fixed` **`θ = 0.5`**, yet in Figure 8 (`heston_params_fix.PNG`, top-right panel), the black dashed `Real` line and both `Data`/`SBTS` peaks sit unmistakably at **`θ ≈ 0.02`**.
5. **CRITICAL — Complete Omission of Hyperparameters $(h, k, \Delta t, N^\pi)$ for All Core SOTA Benchmarks (Tables 1 & 2):**
   * Despite claiming bandwidth $h$ is "critical" (Sec. 3), the paper never reports the chosen $h$, $k$, $\Delta t$, or $N^\pi$ (nor whether scalar or per-feature vector $h_k$ was used) for `Stocks`, `Energy`, `Air`, `Sine`, or `AR`!
6. **HIGH — Apples-to-Oranges Evaluator & Scaling Discrepancy vs Copied Baselines (Tables 1–2, Appendix B.1):**
   * Appendix B.1 admits baseline numbers are copied from prior literature (which use TimeGAN's 1-layer GRU `hidden_dim = int(d/2)`, `5,000` predictive iterations, full dataset windows, and global `[0, 1]` MinMax scaling), whereas `SBTS` is scored with a 2-layer `hidden_dim = 4` Discriminative GRU on **base-one** windows, `2,000` epochs/iterations, `3,000` samples, and unspecified MinMax fit scope for Predictive Score. Also, `Diffusion-TS` (ICLR 2024) and `KoVAE` (ICLR 2024) are omitted from Tables 1–2 despite `ImagenTime` (NeurIPS 2024) being included.
7. **HIGH — Potential Overfitting / In-Sample Kernel Memorization Unchecked on Real Datasets:**
   * Nonparametric KDE SBTS uses empirical trajectories $\mathbf{X}^{(m)}$ directly in Eq. (4). On sliding-window continuous series (`Stock`, `Energy`, `Air`), if all overlapping windows enter $\mathbf{X}^{(m)}$ and the same windows form the real set in Discriminative/Predictive tests (and no holdout split is used), small $h$ can nearly copy empirical segments; ONND in Table 3 actually shows `SBTS` (`0.025`) has *higher* (worse) distance than `PCFGAN`/`TimeGAN`/`RCGAN` (`0.016–0.017`) on `Multi-Stocks` (unmentioned in text!), while `fBM` has lower ONND (`0.471` vs `0.622`).
8. **MEDIUM — GARCH(2) Variance & Apple Scale Discrepancies (Appendix A vs Figs. 1 & 2):**
   * Appendix A's GARCH(2) ($\alpha_0=5, \alpha_1=0.4, \alpha_2=0.1, \epsilon \sim \mathcal{N}(0, 0.1)$) has stationary variance `0.526`, conflicting with Figure 2 left's `MSE_h ∈ [4.65, 10.4]` (which matches $\epsilon \sim \mathcal{N}(0, 1)$, variance `10.0`!). Figure 2 right labels the dataset `"Apple close daily return"` (unlisted in Sec. 4.1/App. A, no dates), yet `MSE_h ≈ 0.029–0.066` matches unused draft `h_plot.PNG` titled `"Apple close price"`.
9. **MEDIUM — Mathematical Typos & Heston Feller-Condition Violation:**
   * Sec. 2.1 (p. 2, L233): Static SB KL integral drops `d\pi` (`\iint \log(\frac{d\pi}{d\mathbb{Q}_{0,T}}(x,y))(dx, dy)`).
   * Sec. 2.1 (p. 2, L247): KL decomposition drops factor `\frac{1}{2}` before `\mathbb{E}_{\mathbb{P}}[\int_0^T |\alpha_t/\sigma|^2 dt]`.
   * Sec. 5.1 (p. 5): Heston Euler variance update $v_{t+\Delta t} = v_t + \mu_t^v + \xi\sqrt{v_t\Delta t} Z_2$ has no positivity reflection/truncation even though Table 4's `Range` violates the Feller condition ($2\kappa\theta = 0.5 < \xi^2 = 0.81$ at $\kappa=0.5, \theta=0.5, \xi=0.9$).
   * App. C (p. 8, L819): Mislabels kernel bandwidth $h=0.6, h=0.4$ as *"the time step size"*.
10. **LOW — Count, Labeling, Caption & Source Packaging Errors:**
    * Sec. 4.1 (p. 3): Says *"three real-world and two toy datasets"* then lists **7** (`4` real + `3` synthetic), omitting `fBM` dimension and omitting `Apple`/`GARCH`/`OU`/`Heston`.
    * Table 1 caption (p. 4): Says *"highest scores are denoted in bold"* (actually lowest/best).
    * Table 3 (p. 5): Labels `Multi-Stocks` simply as `Stock` (colliding with Table 1's Google `Stocks`), leaves best `Stock Auto-C.` (`SBTS .192±.008`) unbolded, and uses `ONND` vs Sec. 4.2's `ONDD`.
    * Fig. 3 (p. 5): Plots 25 time points (`t = 0..24`) while claiming length 24.
    * `arxiv:comment` says `9 pages` vs compiled 8-page PDF; 7 of 9 `\includegraphics` calls have lowercase `.png` mismatching uppercase `.PNG` files on disk; Sec. 5.2 prints `"1th percentile"`.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, License, File Tree, AST Check & Dependencies

| Attribute | Verified Value (`alexouadi/SBTS`) |
| :--- | :--- |
| **GitHub URL** | `https://github.com/alexouadi/SBTS` (`git remote -v`; matches Paper Abstract p. 1) |
| **Branch** | `master` (`origin/master`) |
| **Verified Commit SHA (`HEAD`)** | `b42c0d7248cbec35ced25d9bdf184bbc1d742b84` (`2026-08-26`, `"Merge pull request #4 from tessella/fix/markov-truncation-indexing"`) |
| **License** | **`UNSPECIFIED` (zero `LICENSE` or `COPYING` file anywhere in repository → All Rights Reserved by default)** |
| **Static AST Check (`python3 -B`)** | **32 / 32 `.py` files pass `ast.parse`, 0 syntax errors** |
| **Custom C++/CUDA Extensions** | **None** (`0` `.c`/`.cpp`/`.cu`/`.pyx`/`setup.py`/`pyproject.toml` files; pure Python + NumPy + Numba JIT + PyTorch) |

* **Complete Repository File Tree (32 `.py`, 2 `.yaml`, 1 `.ipynb`, 5 committed dataset files):**
  * **Root:** `README.md` (cites ICAIF '25 pages `906–914`, erroneously tells user to run non-existent `demo_notebook.ipynb` at `README.md:39`), `requirements.txt`, `.gitignore`, `experiments_demo.ipynb` (24 cells, 809 KB with executed outputs & embedded plots).
  * **`data/` (3 committed real datasets):**
    * `data/stock_data.csv` (`3,685` rows × `6` cols, SHA-256 `134b8a00eb4eefa3242dd7ae85144082da80dedf75a1a656d5d08f97cd95277a`)
    * `data/energy_data.csv` (`19,735` rows × `28` cols, SHA-256 `0869e426fd33995b4028e092e0ae75c38756172c652b287639d4415985901f2`)
    * `data/AirQuality.xlsx` (`9,471` data rows × `15` cols incl. `Date, Time`, SHA-256 `c92d102bb35cd4c0b42c0b6a1336c4065ccdca7069f80a6890ee1b7e3124bd5d`)
  * **`models/` (6 modules + `__init__.py`):** `sbts_uni.py`, `sbts_uni_markovian.py`, `sbts_multi.py`, `sbts_multi_markovian.py`, `hyperparams_selection/{markovian_optimal_uni,markovian_optimal_multi}.py`.
  * **`utils/` (3 modules + `__init__.py`):** `data_loading.py`, `data_preprocessing.py`, `data_generation.py`.
  * **`metrics/`:** `discriminative_score.py`, `predictive_score.py`, `eval_functions.py`, `get_params.py`, plus vendored Tao et al. (2024) evaluator under `metrics/fbm_stock_metrics/` (`configs/{config.py, evaluation_config_Stock.yaml, evaluation_config_fBM.yaml}`, `data/{X_fBM.pt, X_stock.pt}`, `src/{base.py, train_regressor.py, utils.py, evaluations/*.py}`). *(Note: vendored PCF-GAN/TimeGAN/RCGAN baseline training code from `High_Rank_PCF_GAN_main` was deleted in commit `2202a7c`.)*
* **Dependencies & Build Risk (`requirements.txt:1–8` vs Static Import Audit across all 32 `.py` files):**
  * Pinned versions: `torch==2.2.2`, `matplotlib==3.7.0`, `numpy==1.23.5`, `pandas==1.5.3`, `scikit_learn==1.2.2`, `scipy==1.12.0`, `numba==0.56.4`, `seaborn==0.12.2`.
  * **Critical Install & Runtime Hazards:**
    1. **Python 3.11 / Numba conflict:** `README.md:31` mandates `python 3.11`, yet `requirements.txt:7` pins **`numba==0.56.4`**, which **does not support Python 3.11** (Numba added Python 3.11 support only in `numba>=0.57.0`, while `numba==0.56.4` also caps `numpy<1.24`).
    2. **Missing required dependencies from `requirements.txt`:** `PyYAML` (`yaml`, required by `experiments_demo.ipynb` Cell 1 & `metrics/fbm_stock_metrics/src/utils.py:5`), `tqdm` (required by `metrics/fbm_stock_metrics/src/evaluations/summary.py:10`), `openpyxl` (required to read committed `data/AirQuality.xlsx`), and `ml_collections` (imported in `metrics/fbm_stock_metrics/src/evaluations/hypothesis_test.py`).
    3. **Deprecated Seaborn API:** `metrics/get_params.py:89–114, 248–251` passes `shade=True` to `sns.kdeplot` (removed in `seaborn>=0.14`).
    4. **Broken package-relative imports:** `metrics/eval_functions.py:6–7` uses bare local imports `from discriminative_score import *` and `from predictive_score import *`, failing with `ModuleNotFoundError` unless `metrics/` is manually appended to `sys.path` (`experiments_demo.ipynb` Cell 1).
    5. **Hardcoded GPU #2 `DataParallel` crash:** `metrics/discriminative_score.py:85, 118` defaults to `device_ids=[2]` inside `torch.nn.DataParallel(discriminator, device_ids=device_ids)`. This silently no-ops on CPU-only systems (`torch.cuda.is_available() == False`), but **crashes on any 1-GPU or 2-GPU CUDA host** unless explicitly overridden.

---

### 2.2 Data Acquisition, Row Counts, Chronological Reversal `[::-1]` & Scaler Leakage Audit

* **CRITICAL FINDING #1 — Blind TimeGAN `[::-1]` Chronological Reversal Confirmed (`utils/data_loading.py:62–76`):**
  * `real_data_loading(ori_data, seq_len)` executes:
    * `line 64`: **`ori_data = ori_data[::-1]`** (`# Flip the data to make chronological data`).
    * `line 66`: **`ori_data, max_, min_ = MinMaxScaler(ori_data)`** — fits global `MinMaxScaler` on **100% of raw rows BEFORE windowing** (global scaler leakage for any downstream split).
    * `lines 69–72`: `for i in range(0, len(ori_data) - seq_len):` — creates `L - seq_len` windows instead of `L - seq_len + 1` (silently dropping the final window).
    * `line 75`: `idx = np.random.permutation(len(temp_data))` — **unseeded** random shuffle.
  * **Direct inspection of committed datasets proves BOTH `stock_data.csv` and `energy_data.csv` are ALREADY strictly ascending chronological:**
    1. **`data/stock_data.csv`:** Exact canonical TimeGAN Google GOOG file (`3,685` rows × `6` cols: `Open, High, Low, Close, Adj_Close, Volume`; Row 0 `Open = 49.68` [Aug 2004 IPO] → Row 3684 `Open = 1196.00` [Apr 2019]; exact duplicate **`Close == Adj_Close`** with `max_abs_diff = 0.0`). Calling `real_data_loading` reverses the entire 15-year price series backwards in time!
    2. **`data/energy_data.csv`:** Exact canonical UCI Appliances Energy file (`19,735` rows × `28` cols: `Appliances, lights, T1..Tdewpoint, rv1, rv2`; Row 0 `T1 = 19.89, Tdewpoint = 5.3` [Jan 2016] → Row 19734 `T1 = 25.5, Tdewpoint = 13.2` [May 2016]; exact duplicate i.i.d. uniform white noise **`rv1 == rv2`** with `max_abs_diff = 0.0`). Calling `real_data_loading` reverses it backwards in time!
    3. **`data/AirQuality.xlsx`:** `9,471` data rows × `15` columns (`Date`, `Time`, plus 13 gas/meteorological sensors starting Excel date `38056` = `2004-03-10 18:00`, ascending, with trailing blank rows). **`8,530` of `9,471` rows (`90.1%`) contain `-200` missing-value sentinels!** Yet **zero cleaning/imputation/loading script exists anywhere in the repo** to show how `-200` sentinels or negative sensor readings were handled before taking log-returns!
* **CRITICAL FINDING #2 — Zero Runner Scripts for Tables 1–2 Real/Sine Datasets, `fBM`, `GARCH`, `Apple`, or Section 6 Scaling:**
  * Repository-wide `grep` proves `stock_data.csv`, `energy_data.csv`, `AirQuality.xlsx`, `X_fBM.pt`, `real_data_loading`, `normalize_data`, `generate_sine`, `generate_GARCH`, `get_optimal_order`, and `get_optimal_order_multi` are **NEVER invoked anywhere** in `experiments_demo.ipynb` or any `.py` script.
  * `Apple` daily data (Figure 2 right) is **completely absent** from `data/`.
  * Section 6's variance-matching scaling formula $\tilde{R} = R \cdot \sqrt{\Delta t}/\sigma(R)$ is **completely absent** from `utils/data_preprocessing.py` and `experiments_demo.ipynb` (only `StandardScaler` in `normalize_data`, `utils/data_preprocessing.py:12–31`, and `min_max_data`, `lines 44–49`, exist).
* **Committed `.pt` Datasets (`metrics/fbm_stock_metrics/data/`):**
  * `X_stock.pt`: `torch.float64`, shape **`(1002, 10, 5)`**, `min = -0.1955`, `max = 0.1721`, `mean = 0.0007`, `std = 0.0131` (5 US stocks daily log-returns, `L = 10`).
  * `X_fBM.pt`: `torch.float32`, shape **`(20000, 11, 3)`**, `min = -4.1627`, `max = 4.7984`, `mean = 0.0004`, `std = 0.8039` (**`d = 3`**, **`L = 11`** incl. $t_0=0$, contradicting Paper App. A's claim of `L = 10` and unstated dimension!).
* **Synthetic Generators (`utils/data_generation.py:4–207`):**
  * `generate_GARCH` (`lines 16–54`): uses 50-step burn-in and `np.random.normal(scale=s)` with default `s = 0.1` (**standard deviation `0.1`**, i.e., **variance `0.01`**, NOT $\mathcal{N}(0, 0.1)$ as Paper App. A writes!). Returns shape `(M, N+1)` with `x0=0` prepended.
  * `generate_sine` (`lines 145–175`): draws `freq ~ U(0, 0.1)`, `phase ~ U(0, 0.1)`, computes `np.sin(freq * j + phase)` for `j in range(N)` (matching TimeGAN code, **contradicting Paper App. A's `sin(2π η t + θ)` with `η ~ U[0,1], θ ~ U[-π,π]`**!), and rescales **the entire array including index 0** via `data[i] = (data[i] + 1) * 0.5` (`line 173`), shifting `x0 = 0` to **`0.5`**!
  * `generate_Heston` (`lines 90–143`): initializes `S0=1, v0=1` and applies **undisclosed reflection** `v_t = np.abs(...)` (`line 126`) so variance never goes negative despite Feller violations.
  * `generate_OU` (`lines 56–88`) & `generate_AR_multi` (`lines 177–207`): exact discrete-time transitions matching Sec. 5.1 & App. A (`x0=1` for OU, `x0=0` for AR); **zero random seeds** anywhere in `data_generation.py`.

---

### 2.3 SBTS Algorithm Implementation, Math Bugs & Post-Paper PR #4 Forensic Audit

* **CRITICAL BUG #1 — Catastrophic Operator-Precedence Bug in Univariate Markovian SBTS (`models/sbts_uni_markovian.py:96–98`):**
  * Computes:
    ```python
    weights_tilde[:] = weights[:] * np.exp(
        (X[:, i + 1] - X_) ** 2 / 2 * deltati
    )
    ```
  * **`/ 2 * deltati` evaluates as `((X - X_)**2 / 2) * deltati`, NOT `/ (2 * deltati)`!** Compare with `sbts_uni.py:74`, `sbts_multi.py:79`, and `sbts_multi_markovian.py:101` (all correctly parenthesize `/ (2 * deltati)`). For `deltati = 1/252` (as in `experiments_demo.ipynb` Cell 4 OU demo!), the exponent is attenuated by **`deltati^2 = 1/63,504`**, completely breaking the `F_i` bridge likelihood ratio!
* **CRITICAL BUG #2 — Theorem 2.1 Reference-State Mismatch Across ALL FOUR SBTS Simulators (`sbts_multi.py:78–79`, `sbts_multi_markovian.py:100–101`, `sbts_uni.py:73–75`, `sbts_uni_markovian.py:96–98`):**
  * Paper Theorem 2.1 & Eq. (4) define the positive term inside $F_i(t, X_{t_i}^{(m)}, x, X_{t_{i+1}}^{(m)})$ as $+\frac{\|X_{t_{i+1}}^{(m)} - X_{t_i}^{(m)}\|^2}{2(t_{i+1} - t_i)}$ (using empirical trajectory state $X_{t_i}^{(m)}$ = `X[:, i]`).
  * All four simulators instead compute `diff = X[:, i + 1] - X_` using the **simulated particle position `X_`** ($x_i$) rather than `X[:, i]` ($X_{t_i}^{(m)}$)! As a consequence, at $k=0$ (`timeprev = 0`), the two exponentials cancel identically ($F_i \equiv 1$, matching `if k == 0: expec_den = np.sum(weights)`), deviating from Eq. (4) for any finite bandwidth $h > 0$.
* **HIGH BUG #3 — Paper-Era Markov-Truncation Indexing Bugs Fixed ONLY Post-Publication:**
  * Git history proves two rounds of severe indexing bugs in the Markovian sliding-window queue:
    * Commit `57b35e5` (`2025-04-10`, after `v1`/`v2` submission) fixed `sbts_uni_markovian.py` & `sbts_multi_markovian.py` where `kernel_oldest` erroneously evaluated `X[:, i] - X_oldest` instead of `X[:, i - K] - X_oldest` and `ind_ref = i - K + 1` instead of `i - K`.
    * **External PR #4 (`e817e0b`, `2026-08-25` — 10 months AFTER `v3`/ICAIF camera-ready!)** discovered the **exact same two bugs were still unfixed** in BOTH hyperparameter selectors (`models/hyperparams_selection/markovian_optimal_{uni,multi}.py`), PLUS in `markovian_optimal_multi.py` `X_ = x_past[-1]` mutated `x_past[-1]` in place across Monte Carlo replicates `itt = 0..itter-1` (missing `.copy()`), and `Brownian = np.random.normal(0, 1, num_brownian)` drew **1D** scalar noise broadcast across all $d$ channels instead of `(num_brownian, d)`!
* **Additional Model-vs-Paper Discrepancies:**
  * **No per-feature vector bandwidth $h_k$:** Despite Section 3 (p. 3) introducing product kernel $K_h(x) = \prod_{k=1}^d \frac{1}{h_k}(1 - |x_k/h_k|^2)^2 \mathbf{1}_{|x_k| < h_k}$, **all 6 files in `models/` implement only a single scalar isotropic `h: float`** (`x_norm = np.sqrt(np.sum(x ** 2, axis=1))`, `sbts_multi.py:23–24`).
  * **Hardcoded single-point initialization:** `X_ = X[0, 0].copy()` (`sbts_multi.py:62`, `sbts_multi_markovian.py:64`, `sbts_uni.py:59`, `sbts_uni_markovian.py:61`) initializes **every** generated path from the first training sample's $t=0$ state rather than sampling from the empirical initial marginal $\mu_{t_0}$ (works only when all series share an identical synthetic anchor $x_0$).
  * **100× MSE scaling in hyperparameter selectors (`markovian_optimal_multi.py:160`, `markovian_optimal_uni.py:154`):** Stores **`mse * 100`** in `mse_res[i]`! This **100% solves Stage 1 Anomaly #8**: for `generate_GARCH` with `s = 0.1` ($\mathrm{Var} \approx 0.0503$), `mse * 100 ≈ 5.03` (matching Figure 2 left's `4.65–10.4`!), and for Apple daily returns ($\mathrm{Var} \approx 0.00029$), `mse * 100 ≈ 0.029` (matching Figure 2 right's `0.028–0.066`!).
  * **Zero random seeds** anywhere in `models/` (Numba's internal `np.random.normal` is never seeded).

---

### 2.4 Evaluation Code Forensic Audit & Root-Cause Resolution of All Stage 1 Anomalies

* **1. Table 1–2 Evaluator (`metrics/discriminative_score.py`, `metrics/predictive_score.py`, `metrics/eval_functions.py`):**
  * **Discriminative GRU (`metrics/discriminative_score.py:70–157`):**
    * **`2`-layer PyTorch `nn.GRU`** (`line 115`: `num_layers = 2`), NOT TimeGAN's 1-layer TF1 GRU.
    * **`hidden_dim = int(dim / 2)`** (`line 113`, changed from `hidden_dim = 4` in commit `6edaea7` on `2025-07-25`!) — contradicts Paper App. B.1's *"hidden dimension was set to 4"* (which reflected the pre-July-2025 code!).
    * **Training budget (`line 127`):** `for itt in range(iterations):` runs `2,000` **mini-batch gradient iterations** (`batch_size = 128`), NOT `2,000` full epochs as Paper App. B.1 states!
    * **Unseeded 80/20 split (`lines 8–43`):** `train_test_divide` uses unseeded `np.random.permutation`.
  * **Predictive GRU (`metrics/predictive_score.py:8–95`):**
    * **1-layer PyTorch `nn.GRU`** (`hidden_dim = max(int(dim/2), 1)`, `batch_size = 128`, `L1Loss`, **NO `sigmoid` head** unlike TimeGAN's `sigmoid`!), running `itt = 2000` mini-batch iterations (vs TimeGAN's `5,000` iterations).
    * **Crashes if `col_pred == 0` on `dim > 1` (`lines 20, 65–71`):** `PosthocRNN` sets `input_size = dim - 1` while the `else:` branch feeds all `dim` columns!
  * **CRITICAL EVALUATOR LEAKAGE / SCALING DISTORTION (`metrics/eval_functions.py:149–189`):**
    * **Independent Real vs Synthetic MinMax Scaling (`line 150`):**
      ```python
      if min_max:
          X_data_scaled, X_sbts_scaled = min_max_data(X_data), min_max_data(X_sbts)
      ```
      Scales `X_data` and `X_sbts` by **their own separate `(min, max)`** (`num / den`, with **no `+ 1e-7` guard** against division by zero, `lines 23–26`)!
    * **100% Solves Stage 1 Anomaly #1 (`AR 0.092`, `Stocks 0.017`, `Energy 0.072`):**
      * **`AR` (`0.092` vs TimeGAN `0.412`):** `experiments_demo.ipynb` Cell 15 passes `min_max=True` on raw Gaussian `AR(1)` trajectories spanning `~[-4.7, +4.7]` (`span ≈ 9.43`), dividing the exact Bayes-optimal raw MAE (`0.8329`) by `9.43` to **`0.0883`** (notebook Cell 15 prints **`0.090 ± 0.002`**, `Disc 0.035 ± 0.022` — directly matching Table 2's `0.092 ± 0.007` and `0.034 ± 0.003`!). Comparing this MinMax-compressed MAE against TimeGAN's unscaled `0.412` is purely a scaling artifact.
      * **`Stocks` (`0.017` vs real-data oracle `0.036`):** Converting `stock_data.csv` to log-returns → base-one windows (`Volume_t / Volume_0`) produces extreme relative volume spikes (up to `864×` across all windows), so `min_max_data` crushes the normalized `Volume` std from `0.0989` (TimeGAN global MinMax) down to **`0.0116`** (`8.5×` smaller!), deflating Predictive MAE well below TimeGAN's real-data oracle (`0.036`).
      * **`Energy` (`0.072` vs Bayes-optimal `0.250` floor):** On committed `data/energy_data.csv` (`rv2` at col 27), exact `MAD-from-0.5` in `[0, 1]` MinMax space is **`0.2512`** (and any affine `StandardScaler` followed by `min_max_data` preserves `Uniform[0, 1]`, keeping the mathematical lower bound at `0.2500`). Achieving `0.072` is mathematically impossible on `rv2` and proves the missing `Energy` script either predicted a different column via `col_pred` (e.g., `Appliances` col 0 has `MAD = 0.0466`) or altered/dropped columns or applied nonlinear scaling incompatible with all 11 copied Table 1 baselines!
    * **Single Generated Bank × 10 Repeats (`lines 162–187`):** Loops `n_temp = 10` over **one single generated bank `X_sbts`** using `ddof=0` (`std()`), NOT 10 independent SBTS generations.
* **2. Table 3 Evaluator (`metrics/fbm_stock_metrics/src/evaluations/{summary,scores,eval_helper}.py` — Vendored Tao et al. 2024):**
  * **Executed Demo Matches Table 3 `Stock` Row (`experiments_demo.ipynb` Cells 17–23):** With `M=1002, N=10, d=5, N_pi=100, h=0.2, deltati=1/252, M_simu=1000`, notebook Cell 23 prints `acf_loss = 0.1926±0.0087`, `cross_corr = 0.0323±0.0015`, `disc = 0.0120±0.0113`, `pred = 0.0086±0.0002`, `onnd = 0.0250±0.0002` (matching Paper Table 3's `.192±.008`, `.032±.001`, `.012±.010`, `.008±.000`, `.025±.000` within truncation/seed variance).
  * **Three Severe Upstream Leakage / Reproducibility Bugs in `metrics/fbm_stock_metrics/`:**
    1. **With-replacement train/test overlap (`summary.py:96, 101, 106–115`):** Draws `torch.randint(N, (N * n,))` **WITH replacement** and slices `[:-test_size]` as train and `[-test_size:]` as test, so **`~63%` of `real_test` (and `sbts_test`) samples are verbatim duplicates of training samples!**
    2. **Oracle test-set checkpoint selection (`eval_helper.py:311, 333`):** Passes **`validate_dl = test_dl`** into `train_model` for both the 2-layer GRU Discriminator (`scores.py:10, 26`) and the 2-layer LSTM Predictor (`scores.py:43, 59`; predicts all $d$ dims at final step `T_cutoff = int(T/10)`), selecting the epoch with best `test_dl` accuracy/loss (even containing `# Question: why validate using test_dl?` at `eval_helper.py:311`!).
    3. **Disabled random seeding (`summary.py:83`):** `# set_seed(self.config.seed)` is commented out, silently ignoring `config.seed = 987` in Cell 22. Also, `evaluation_config_{Stock,fBM}.yaml` enable `sigw1`, `hist_loss`, `cexp_loss`, which are silently skipped because `summary.py:84–89` omits those metric groups.
* **3. Section 5 MLE Parameter Recovery (`metrics/get_params.py:8–264` & `experiments_demo.ipynb` Cells 3–11):**
  * **100% Solves Stage 1 Anomaly #4 (`Table 4 θ = 0.5` vs `Fig. 8 θ ≈ 0.02`):** `metrics/get_params.py:233` hardcodes **`lines = [3., 0.02, .7, .7, .02]`**, confirming the actual fixed Heston experiment used **`θ = 0.02`**, NOT `0.5`!
  * **Percentile-filtering mismatch (`get_params.py:77–85, 89, 100, 111, 235–243`):** Filters at the **`3rd` and `97th`** percentiles (NOT `1st` and `99th` as Sec. 5.2 claims), and in `plot_params_distrib_OU` applies filtering **only to $\mu$** (`line 100`), leaving $\theta$ and $\sigma$ unfiltered (`lines 89, 111`).
  * **Notebook vs Paper OU/Heston config mismatches (`experiments_demo.ipynb` Cells 3–11):** Notebook simulates **log-returns of OU** (`while X_ou.min() <= 0:` rejection loop!) with `M=500, K=2, h=0.1, N_pi=100` (calling buggy `simusbts_mark` with `/ 2 * deltati`!) vs Paper App. C's `M=1000, K=1, h=0.6, N_pi=200`; and simulates **log-returns of Heston `[price, vol]`** with **`N=252, M=500, h=0.2, N_pi=100`** vs Paper App. C's `N=100, M=1000, h=0.4, N_pi=200`. Direct `read_file` inspection of notebook output `cell_6_out_0.png` **reconfirms the exact same OU $\sigma$-collapse** (`SBTS` narrow peak at `σ ≈ 0.28`, density `~6.6`, contradicting Paper Sec. 5.2 prose!).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2503.02943v3`) | Stage 2 (Verified Repo Reality, `b42c0d72`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Chronological Ordering (`[::-1]`), Row Counts & Missing Cleaning** | Sec. 4.1: Google `Stock` (2004–2019, 6 features), UCI `Energy` (28 features), UCI `Air` (13 features), `Multi-Stocks` (5 stocks, `L=10`), `fBM` (`L=10`, dim unstated), plus unlisted `Apple` (Fig. 2). | `data/stock_data.csv` (`3,685×6`, `Close==Adj_Close`, ascending) & `data/energy_data.csv` (`19,735×28`, `rv1==rv2`, ascending) are committed, but **`utils/data_loading.py:64` blindly flips `ori_data = ori_data[::-1]`** (reversing both backwards in time!) and drops the final window (`line 71`). `data/AirQuality.xlsx` (`9,471` rows) has **`8,530` rows (`90.1%`) with `-200` sentinels** and **zero cleaning code**. `X_fBM.pt` is **`(20000, 11, 3)`** (`L=11`, `d=3`). `Apple` data is **absent**. | **CRITICAL** — Blind time reversal & absent cleaning/runner scripts invalidate direct reuse of `data_loading.py` and Table 1 results. |
| **Scaler Fit Scope, Separate MinMax & Impossible Table 1/2 Pred Scores** | Sec. 4.3 & App. A/B.1: log-returns → base-one for `Stocks`/`Air`, standard norm for `Energy`; Sec. 6 rescaling $\tilde{R} = R\sqrt{\Delta t}/\sigma(R)$; `Pred. Score` after MinMax matching SOTA (`Stocks .017`, `Energy .072`, `AR .092`). | `utils/data_loading.py:66` fits global `MinMaxScaler` on 100% of rows; **Sec. 6 $\sqrt{\Delta t}/\sigma(R)$ rescaling is unimplemented anywhere in repo**. `metrics/eval_functions.py:150` scales `X_data` and `X_sbts` **independently** (`min_max_data(X_data), min_max_data(X_sbts)`). Proves: (i) `AR .092` vs TimeGAN `.412` is purely MinMax compression (`0.833 / 9.43 = 0.088`); (ii) `Stocks .017` (< oracle `.036`) results from extreme base-1 `Volume_t/Volume_0` spikes (up to `864×`) crushing MinMax std `8.5×`; (iii) `Energy .072` is **mathematically impossible** on `rv2` (`≥ 0.2500` Bayes floor), proving undocumented column/scaling mismatch vs copied SOTA rows. | **CRITICAL (Invalid Comparison)** — Table 1 & Table 2 `SBTS` Predictive Scores cannot be compared to copied SOTA rows. |
| **Missing Runner Scripts & Hyperparameters** | Sec. 3 stresses bandwidth $h$ is critical; App. C gives $(h, k, N^\pi)$ only for OU/Heston, App. B.2 for Multi-Stocks/fBM; Tables 1–2 omit all $(h, k, \Delta t, N^\pi)$. | **Zero scripts/cells** run `Stocks`, `Energy`, `Air`, `Sine`, `fBM`, `GARCH`, `Apple`, or Fig. 6 scaling (`grep` confirms `stock_data.csv`, `energy_data.csv`, `AirQuality.xlsx`, `X_fBM.pt`, `real_data_loading`, `normalize_data`, `generate_sine`, `generate_GARCH`, `get_optimal_order*` are **never called**). `experiments_demo.ipynb` runs only OU (`M=500, K=2, h=0.1, N_pi=100`), Heston (`M=500, N=252, K=1, h=0.2, N_pi=100`), AR (`M=1000, K=1, h=0.5, N_pi=100`), and `X_stock.pt` (`M=1002, h=0.2, N_pi=100`). `README.md:39` names non-existent `demo_notebook.ipynb`. | **CRITICAL** — Published Tables 1 & 2 (except AR) and Figs. 1, 2, 6 cannot be reproduced from repo scripts without re-tuning. |
| **Core SBTS Math & Implementation Bugs** | Thm. 2.1 Eq. (4) uses $+\|X_{t_{i+1}}^{(m)} - X_{t_i}^{(m)}\|^2 / (2\Delta t)$; Sec. 3 defines per-feature product kernel $h_k$ and `MSE_h` (Eq. 5); App. A defines `Sine` $\sin(2\pi\eta t + \theta)$ and `GARCH` $\epsilon \sim \mathcal{N}(0, 0.1)$. | (1) **`models/sbts_uni_markovian.py:97`** has operator-precedence bug **`/ 2 * deltati`** (off by $\Delta t^2 = 1/63504$ at $\Delta t = 1/252$!); (2) **All 4 simulators** (`sbts_{uni,multi}[_markovian].py`) compute `+ (X[:, i+1] - X_)^2` using simulated `X_` instead of `X[:, i]` ($X_{t_i}^{(m)}$); (3) **No per-feature $h_k$** implemented (scalar isotropic `h` only); (4) **`X_ = X[0, 0].copy()`** anchors all paths to sample 0; (5) `markovian_optimal_{uni,multi}.py` had broken Markov indexing (`X[:, i]` vs `X[:, i-K]`, `ind_ref`, uncopied `x_past[-1]`, 1D Brownian noise) until post-paper PR #4 (`2026-08-25`) and scale `mse * 100` (`line 160/154`, solving Fig. 2's scale!); (6) `generate_sine` (`data_generation.py:168–173`) uses TimeGAN `U(0, 0.1)` and shifts `x0` to `0.5`; `generate_GARCH` (`line 47`) uses `scale=0.1` ($\sigma^2 = 0.01$). | **CRITICAL (Code Bugs)** — `sbts_uni_markovian.py:97` is mathematically broken for $\Delta t \ne 1$; all 4 simulators deviate from Eq. (4) at finite $h$. |
| **Evaluator Architecture, Leakage & Uncertainty** | App. B.1: "exact same code as TimeGAN [32]", Disc. `2`-layer GRU `hidden_dim = 4`, Pred. `1`-layer GRU `max(d/2, 1)`, `2,000` epochs, `3,000` samples, 10 runs; App. B.2: Tao et al. 5 runs. | `discriminative_score.py:85, 113–118, 127`: **`hidden_dim = int(dim/2)`** (changed from `4` in commit `6edaea7`), `2`-layer PyTorch GRU (vs TimeGAN 1-layer TF1), `2,000` **iterations** (not epochs), hardcoded **`DataParallel(device_ids=[2])`** (crashes on 1–2 GPU hosts), unseeded split. `predictive_score.py:20–26, 65–71`: no `sigmoid`, crashes if `col_pred==0` on `d>1`. `eval_functions.py:162–187`: 10 repeats on 1 generator bank (`ddof=0`). Table 3 `summary.py:83, 96, 101` & `eval_helper.py:311, 333`: `# set_seed` commented out, **`torch.randint` with-replacement split (~63% train-test duplication!)**, and **oracle `validate_dl = test_dl` early stopping**! | **CRITICAL (Leakage & Portability)** — Both bundled evaluators (`eval_functions.py` and `fbm_stock_metrics`) are methodologically compromised; never copy paper numbers. |
| **Section 5 OU/Heston Parameters, Trimming & Prose** | Sec. 5.2: `N=252` for both OU & Heston, `1st–99th` percentile trimming, OU params "remarkably consistent"; Table 4: Heston Fixed **`θ = 0.5`**; App. C: Heston `N=100`. | `get_params.py:233` hardcodes Fixed Heston **`lines = [3., 0.02, .7, .7, .02]`** (**`θ = 0.02`**, solving Fig. 8 mismatch!); `get_params.py:77–85, 235–243` trims at **`3rd–97th`** percentiles (and only filters $\mu$ in OU!); `generate_Heston` (`data_generation.py:126`) uses undisclosed `np.abs(...)` variance reflection; notebook `cell_6_out_0.png` reconfirms severe OU $\sigma$-collapse contradicting Sec. 5.2. | **HIGH** — Explains every Stage 1 Section 5/Table 4/Fig. 4 & 8 contradiction. |
| **License & Dependency Pinning** | No license stated in paper; `README.md:31` requires Python 3.11 + `pip install -r requirements.txt`. | **Zero `LICENSE` file** in repo (All Rights Reserved). `requirements.txt:7` pins **`numba==0.56.4`** (incompatible with Python 3.11!) and omits required **`PyYAML`, `tqdm`, `openpyxl`, `ml_collections`**; `get_params.py` uses deprecated `sns.kdeplot(..., shade=True)`. | **HIGH (Legal & Build Risk)** — Requires `numba>=0.57` + 3 missing packages + license clearance before vendoring. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Head-to-Head Fairness & Shared Pipeline Overlap (`P01_uncond_ts_w24`)

* **YES — `Robust SBTS` maps directly onto Paper 4's existing Shared Pipeline `P01_uncond_ts_w24` (`Stocks`, `Energy`, `Sines`, plus `ETTh1`, `MuJoCo`, `fMRI` at `W = 24` unconditional), and NO new shared pipeline is warranted.**
  * **Exact overlap proof:** The committed `data/stock_data.csv` (`3,685 × 6`, `Close == Adj_Close`) and `data/energy_data.csv` (`19,735 × 28`, `rv1 == rv2`) are **byte-identical in schema, row count, and origin** to `P01_uncond_ts_w24`, and `generate_sine` (`utils/data_generation.py:145–175`) matches `P01`'s `Sines` (`U(0, 0.1)`). By wrapping the standalone `Robust SBTS` nonparametric bridge core (`models/sbts_multi_markovian.py` / `models/sbts_multi.py`) into `P01_uncond_ts_w24`'s canonical dual tracks (`legacy_p01` and `clean_chronological`), a **single DISB run per dataset** compares head-to-head simultaneously against **Robust SBTS** and all 9+ Category C/D `P01` baselines (`Diffusion-TS`, `FlowTS`, `PaD-TS`, `ImagenTime`, `Irregular_ImagenTime`, `TimeGAN`, `TimeVAE`, `KoVAE`, `TimeAutoDiff_core`, `TimeBridge`).
  * **Why NO new pipeline is created for `Multi-Stocks`/`fBM` (Table 3), `Air`, or `OU`/`Heston`:**
    * `Multi-Stocks` (`L=10`) & `fBM` (`L=11`) share zero overlap with other audited Category A–D models (baseline code deleted in commit `2202a7c`) and their bundled `fbm_stock_metrics` evaluator has severe ~63% train-test overlap + `validate_dl=test_dl` leakage.
    * `AirQuality.xlsx` has `90.1%` (`8,530/9,471`) `-200` corrupted rows with zero cleaning protocol in the repo (same defect that led to excluding `Air` in `29_timevae_kovae`).
    * `OU`/`Heston` (Section 5) are 1D/2D synthetic diagnostic SDEs without competing baselines; however, their empirical finding (**nonparametric constant-diffusion SBTS collapses heterogeneous volatility $\sigma, \xi, \rho$ across mixtures, Fig. 4 & Fig. 5**) provides strong scientific motivation for Paper 4's learned neural Schrödinger Bridge (**DISB**)!

### 4.2 Q2: Upstream Flaws Requiring Paired `P01_clean` (and Mandatory SBTS Core Fixes)

Running `Robust SBTS` under `P01_uncond_ts_w24` (`legacy_p01` + `clean_chronological`) requires fixing **six verified Stage 2 defects** — and **strictly prohibiting** copying any published Table 1–3 number into Paper 4:

1. **Disable Blind `[::-1]` Reversal (`utils/data_loading.py:64`) & Window Drop (`line 71`):** Feed `P01/prepare_data.py`'s strictly ascending chronological windows directly into SBTS (never invoke `utils/data_loading.py`).
2. **Eliminate Global Scaler Leakage & Independent Real/Synthetic MinMax Distortion (`utils/data_loading.py:66`, `eval_functions.py:150`):** Fit Section 6's variance-matching scaling $\tilde{R} = R \cdot \sqrt{\Delta t} / \sigma_{\text{train}}(R)$ (and `P01` MinMax/affine codec) **strictly on the training partition**, invert generated increments back to raw physical units (and canonical `P01` `[0, 1]` bank using the **train-fitted** scaler — NEVER separate `min_max_data(X_data)` vs `min_max_data(X_sbts)`!).
3. **Eliminate Zero-Holdout Kernel Memorization & Test Leakage:** Because SBTS is a lazy kernel smoother over stored paths $\mathbf{X}^{(m)}$, evaluating it solely on `NO_HOLDOUT_POPULATION` cannot distinguish genuine generalization from near-copying of overlapping sliding windows. Paired **`P01_clean` (`clean_chronological`, contiguous 80/20 holdout with zero boundary overlap, deduplicated `Stocks` 5D & `Energy` 26D dropping `rv1, rv2`)** forces SBTS to store only training trajectories while being scored on disjoint future test windows, and also fixes the `rv2` `0.250` floor trap (`Energy`) and `Close == Adj_Close` duplication (`Stocks`).
4. **Fix Core Mathematical & Initialization Bugs in SBTS Simulators:**
   * Fix operator-precedence bug `/ 2 * deltati` → `/ (2 * deltati)` in `models/sbts_uni_markovian.py:97`.
   * Correct/ablate the `F_i` bridge reference state (`X[:, i]` per Theorem 2.1 Eq. 4 vs shipped `X_`) across `sbts_{multi,uni}[_markovian].py`.
   * Sample initial states $X_{t_0}$ from the empirical training marginal rather than hardcoding `X[0, 0]`, and seed Numba/NumPy RNGs explicitly across ≥3 generator seeds.
   * Tune $(h, k)$ strictly on a **train-internal chronological validation split** using PR #4-repaired `markovian_optimal_multi.py` (never peeking at the held-out test block).
5. **Replace Compromised Evaluators (`eval_functions.py`, `fbm_stock_metrics`):** Use `P01_uncond_ts_w24/evaluate.py` exclusively (eliminating `DataParallel(device_ids=[2])`, single-bank 10-repeat `ddof=0`, last-column-only `rv2` / base-1 distortion, `torch.randint` ~63% overlap, and `validate_dl=test_dl` oracle selection).
6. **Curse-of-Dimensionality & License Transparency:** Log explicit wall-clock/NFE cost and kernel-degeneracy fraction (`expec_den == 0` fallback rate) on high-$d$ `Energy` ($d=26/28$) and `fMRI` ($d=50$). Because `alexouadi/SBTS` has **no `LICENSE` file**, re-implement Eq. (4) cleanly from the published paper or isolate external execution with explicit provenance notice rather than vendoring unlicensed source files.

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (Head-to-Head vs. Robust SBTS)

*(A **single DISB training run** per dataset on `P01_uncond_ts_w24` benchmarks directly against **Robust SBTS** plus all 9+ `P01` baselines; a paired run on `P01_clean` evaluates leak-free out-of-sample generalization and tests whether neural DISB avoids SBTS's curse-of-dimensionality breakdown on `Energy`/`fMRI` and volatility-mixture collapse.)*

| Pipeline & Dataset | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Continuous Codec & Blockwise Recoupling Grouping | Conditioning Mode (vs. Robust SBTS) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P01_uncond_ts_w24` (`legacy_p01` Matched): `Stocks`, `Energy`, `Sines`, `ETTh1`, `MuJoCo`, `fMRI`** | `NO_HOLDOUT_POPULATION` (full stride-1 ascending windows; `[::-1]` disabled; `3,685` Stocks, `19,735` Energy, `10,000` Sines/MuJoCo) | `W = 24`; $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = d` continuous (`6, 28, 5, 7, 14, 50`); `D` = normalized step position $\tau \in [0, 1]$ | Canonical `P01` invertible MinMax/affine codec mapping to physical `[0, 1]` bank scored by `P01/evaluate.py` (Robust SBTS maps its generated log-returns/standardized draws back into the **identical** physical bank). Groups: `{OHLC} \| {Volume}` (`Stocks`); `{appliances/lights} \| {indoor T/RH} \| {outdoor} \| {rv1, rv2}` (`Energy`); single block (`Sines`, `ETTh1`); `{qpos} \| {qvel}` (`MuJoCo`); ROI clusters (`fMRI`). | **Unconditional** joint `WindowAxial` Schrödinger Bridge (direct neural counterpart to training-free KDE SBTS; 1 DISB run compares against Robust SBTS + all `P01` models). |
| **`P01_clean` (`clean_chronological` Paired): `Stocks`, `Energy`, `ETTh1`, `Sines`, `MuJoCo`, `fMRI`** | Contiguous **80/20 chronological block holdout** (zero seam overlap) on `Stocks`/`Energy`/`ETTh1`; **80/20 disjoint episodes** on `Sines`/`MuJoCo`; **40/10 disjoint subjects** (within-subject windows, `0` seams) on `fMRI` | `W = 24`; $m \equiv \mathbf{1}^{24}$ | `p = 0`; deduplicated `q`: `Stocks` `5` (drop `Adj_Close`), `Energy` `26` (drop `rv1, rv2`), `Sines` `5`, `ETTh1` `7`, `MuJoCo` `14`, `fMRI` `50`; `D` = step $\tau \in [0, 1]$ (+ calendar harmonics where available) | Strictly **train-only** invertible continuous codec; inverse-mapped to raw physical units for all-channel predictive MAE, distributional $W_1$, unbiased off-diagonal correlation MAE, and ≥3-seed `mean ± SD`. Same physical subsystem blocks without degenerate/duplicate channels. | **Unconditional** joint `WindowAxial` bridge (tests genuine out-of-sample generalization against train-only nonparametric SBTS without kernel-memorization leakage). |
| *(Optional Diagnostic Only — Not a Shared Pipeline)* **Heterogeneous-Volatility SDE Mixture (`OU` `L=252` / `Heston` `L=100`, Sec. 5)** | Simulated disjoint `1,000` train / `1,000` test mixture paths (`Range` from Table 4, fixed `θ=0.02` vs `0.5` clearly separated) | `W = 252` (`OU`) / `W = 100` (`Heston`); $m \equiv \mathbf{1}^W$ | `p = 0`; `q = 1` (`OU`) / `q = 2` (`Heston: log-price, variance`); `D` = normalized time $t_i / T$ | Train-only standardized log-increment / state codec with positivity transform (`softplus`/`log`) on Heston variance $v_t$; single joint block (`q = 1, 2`). | **Unconditional** `WindowAxial` bridge — directly tests whether learned DISB recovers the full uniform volatility/correlation mixtures ($\sigma, \xi, \rho$) where constant-diffusion SBTS collapses (Figs. 4–5). |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Robust SBTS, Dataset, Task`) | Verdict | Strict Evidence (`file:line`) & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **`(Robust SBTS, Standalone Multivariate Core on P01_uncond_ts_w24: Stocks / Energy / Sines / ETTh1 / MuJoCo / fMRI, W=24 Unconditional)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(with missing-LICENSE caveat & 5 documented fixes)* | Pure Python + NumPy + Numba JIT core (`models/sbts_multi.py`, `models/sbts_multi_markovian.py`, `models/hyperparams_selection/markovian_optimal_multi.py` — `32/32` AST pass, `0` C++/CUDA extensions, PR #4 `e817e0b` fixed selector Markov indexing) + canonical `data/stock_data.csv` (`3,685×6`) & `data/energy_data.csv` (`19,735×28`) committed. Requires 5 documented fixes to run cleanly on `P01_uncond_ts_w24`: (1) bypass `utils/data_loading.py:64` (`[::-1]` flip & global scaler) via `P01/prepare_data.py`; (2) upgrade `numba>=0.57` for Python 3.11 (`requirements.txt:7` pins incompatible `0.56.4`); (3) add train-only Sec. 6 scaling $\sqrt{\Delta t}/\sigma_{\text{train}}(R)$, empirical $X_{t_0}$ init, explicit RNG seeding, and ablate Eq. (4) `X[:, i]` vs shipped `X_` (`sbts_multi.py:78`); (4) evaluate strictly via `P01/evaluate.py` (never `eval_functions.py:150` separate MinMax); (5) account for **missing `LICENSE` file** (re-implement Eq. 4 from paper or keep external). |
| **`(Robust SBTS, Table 1 Published Benchmark: Stocks / Energy / Air W=24)`** | **`BLACK_BOX_AVOID`** *(Missing Scripts, Missing Hyperparams & Invalid Metric Scaling)* | **Zero runner scripts** and **zero $(h, k, \Delta t, N^\pi)$ values** exist anywhere in the repo for `Stocks`, `Energy`, or `Air`; `AirQuality.xlsx` has `8,530/9,471` (`90.1%`) `-200` missing sentinels with zero cleaning code; `utils/data_loading.py:64` reverses chronological order; `eval_functions.py:150` applies independent MinMax scaling on base-1 windows; and published `SBTS` Pred. Scores (`Stocks 0.017 < 0.036` oracle; `Energy 0.072 < 0.250` theoretical `rv2` Bayes floor) are irreconcilable with the copied SOTA baseline protocol. Never copy Table 1 numbers. |
| **`(Robust SBTS, Table 2 AR W=24 — Demo Cells 13–15)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(Do Not Compare `min_max=True` Pred MAE to TimeGAN)* | Fully scripted and executed in `experiments_demo.ipynb` Cells 13–15 (`M=1000, N=24, d=5, K=1, N_pi=100, h=0.5, dt=1`; output `Disc 0.035±0.022`, `Pred 0.090±0.002` matching Table 2's `.034±.003`, `.092±.007`). Requires: `numba>=0.57`, removing hardcoded `DataParallel(device_ids=[2])` (`discriminative_score.py:85, 118`), seeding, and **evaluating on unscaled or shared-scaler space** rather than comparing `eval_functions.py:150`'s `9.43×`-compressed `0.092` against TimeGAN's `0.412`. |
| **`(Robust SBTS, Table 2 Published Sine W=24)`** | **`BLACK_BOX_AVOID`** *(for published Table 2; use P01 standalone core instead)* | Zero runner script and zero $(h, k, \Delta t, N^\pi)$ values in repo; `utils/data_generation.py:168–173` contradicts Paper App. A's formula (`U(0, 0.1)` vs `2π U[0,1]`) and shifts `x0=0` to `0.5`; copied baselines use incompatible 1-layer TF1 GRU (`5,000` iters) vs 2-layer PyTorch GRU (`2,000` iters). |
| **`(Robust SBTS, Table 3 Multi-Stocks `L=10` & fBM `L=11` — Demo Cells 17–23)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(Severe Upstream Evaluator Leakage — Avoid Published Numbers)* | Committed `X_stock.pt` (`1002×10×5`) & `X_fBM.pt` (`20000×11×3`) + `metrics/fbm_stock_metrics/` reproduce Table 3 `Stock` in Cells 17–23 (`acf=0.1926, cc=0.0323, disc=0.0120, pred=0.0086, onnd=0.0250`). Requires: installing omitted `PyYAML` & `tqdm`, adding an `fBM` driver (`h=0.2, dt=1/10, 10000` draws), and **repairing 3 critical evaluator bugs** (`summary.py:83` commented `set_seed`, `summary.py:96, 101` `torch.randint` with-replacement ~63% train-test duplication, and `eval_helper.py:311, 333` oracle `validate_dl = test_dl` selection). |
| **`(Robust SBTS, Section 5 OU `L=252` & Heston `L=100/252` MLE Robustness Tests — Figs. 4, 5, 7, 8 & Table 4)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(Requires Bug Fixes & Config Harmonization)* | Implemented in `experiments_demo.ipynb` Cells 3–11 + `metrics/get_params.py` + `utils/data_generation.py`. Requires 5 documented fixes: (1) **fix catastrophic `/ 2 * deltati` → `/ (2 * deltati)` bug** in `models/sbts_uni_markovian.py:97`; (2) harmonize notebook configs (`M=500, N_pi=100, OU K=2/h=0.1, Heston N=252/h=0.2`) vs Paper App. C (`M=1000, N_pi=200, OU K=1/h=0.6, Heston N=100/h=0.4`); (3) fix Table 4 Heston Fixed `θ=0.5` vs `get_params.py:233` `0.02`; (4) replace `shade=True` for `seaborn>=0.14` and align `3rd–97th` vs `1st–99th` filtering (`get_params.py:77, 235`); (5) note OU $\sigma$-collapse disproves Sec. 5.2 prose. |
| **`(Robust SBTS, Section 3 GARCH(2) & Apple Bandwidth Selection Figs. 1–2 & Section 6 Low-Vol OU Scaling Fig. 6)`** | **`BLACK_BOX_AVOID`** | `Apple` dataset is **completely absent** from repo; zero scripts reproduce Figs. 1, 2, or 6; Section 6 scaling $\sqrt{\Delta t}/\sigma(R)$ is **not implemented anywhere**; and pre-PR-#4 `markovian_optimal_{uni,multi}.py` contained broken Markov indexing until `2026-08-25` (10 months post-camera-ready). |
| **`(External Baselines in Tables 1–3: TSGM, ImagenTime, TimeGAN, RCGAN, PCFGAN, TimeVAE, COT-GAN, WaveGAN, etc.)`** | **`BLACK_BOX_AVOID`** *(via `alexouadi/SBTS` repo)* | Zero baseline training/sampling code exists in HEAD (`High_Rank_PCF_GAN_main` was deleted in commit `2202a7c`), and all baseline rows in Tables 1–3 were copied from prior papers under non-comparable protocols. Run open baselines from their own audited repos on `P01_uncond_ts_w24`. |
