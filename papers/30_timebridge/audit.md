# Paper Audit: TimeBridge (`30_timebridge`)

* **Paper ID:** `30_timebridge` (Category D, Roster #30)
* **Title:** *TimeBridge: Better Diffusion Prior Design with Bridge Models for Time Series Generation*
* **arXiv Version Audited:** `arXiv:2408.06672v3` (`cs.LG`, `cs.AI`; v1: `2024-08-13`, v3: `2025-12-24`)
* **Venue & Publication Status:** Accepted / Camera-ready at **KDD '26** (*Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1*, August 09–13, 2026, Jeju Island, Republic of Korea; DOI `10.1145/3770854.3780195`, ISBN `979-8-4007-2258-5/2026/08`, CC BY 4.0 paper license).
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repo `https://github.com/JinseongP/TimeBridge` (`main`, commit `023a0aa9f6dbd24f66bd84eb8983bb78affd4e27`, MIT License).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2408.06672.pdf`, `tex/main.tex`, `tex/bib.bib`, `tex/00README.json`, and `tex/figures/*`). Stages 2–5 were conducted strictly after Stage 1 was sealed on disk, inspecting the cloned official repository at `023a0aa9f6dbd24f66bd84eb8983bb78affd4e27`.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `park2026timebridge`).
* **Authors:** Jinseong Park`*`, Seungyun Lee`*`, Woojin Jeong, Yujin Choi, Jaewook Lee`†` (`*` Equal contribution; `†` Corresponding author).
* **Emails:** `jinseong@kias.re.kr`, `rats96@snu.ac.kr`, `jwj7955@snu.ac.kr`, `uznhigh@snu.ac.kr`, `jaewook@snu.ac.kr`.
* **Affiliations:**
  * Jinseong Park: Korea Institute for Advanced Study (KIAS), Seoul, Republic of Korea.
  * Seungyun Lee, Woojin Jeong, Yujin Choi, Jaewook Lee: Seoul National University (SNU), Seoul, Republic of Korea.
* **Venue & Formatting Provenance:**
  * Compiled PDF (`2408.06672.pdf`, 12 pages, `\documentclass[sigconf]{acmart}`) carries the official KDD '26 running header (`KDD '26, August 09–13, 2026, Jeju Island, Republic of Korea`), CC BY 4.0 copyright notice (`© 2026 Copyright held by the owner/author(s)`), ACM DOI `10.1145/3770854.3780195`, and arXiv margin stamp `arXiv:2408.06672v3 [cs.LG] 24 Dec 2025`.
  * `arxiv_meta.xml` lists categories `cs.LG` (primary) and `cs.AI`, `arxiv:comment` = `KDD 2026`, `published` = `2024-08-13T06:47:59Z`, `updated` = `2025-12-24T06:12:56Z`; `<summary>` matches the compiled PDF abstract verbatim.
* **Paper-Claimed Code, Baseline & Dataset URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Code (Section 1, p. 2, `main.tex` L251–252):** `https://github.com/JinseongP/TimeBridge` (no code license stated in paper).
  * **Upstream Bridge Sampler Reference (Appendix A.2, p. 11, `main.tex` L1157):** `https://github.com/alexzhou907/DDBM` (Zhou et al., 2024, modified for TimeBridge sampler).
  * **Reimplemented Baseline Repositories (Appendix B.1, p. 11, `main.tex` L1206–1207):**
    * `Diffusion-TS`: `https://github.com/Y-debug-sys/Diffusion-TS`
    * `SSSD`: `https://github.com/SSSD/sssd` *(note: canonical SSSD repo is `AI4HealthUOL/SSSD`, not `SSSD/sssd`!)*
    * *(Note: All other unconditional baselines in Table 2—`TimeVAE`, `TimeGAN`, `Cot-GAN`, `Diffwave`, `DiffTime`—and MuJoCo imputation baselines in Table 5—`RNN GRU-D`, `ODE-RNN`, `Neural CDE`, `Latent-ODE`, `NAOMI`, `NRTSI`, `CSDI`, `SSSD`, `Diffusion-TS`—are copied verbatim from Yuan & Qiao 2024 and Lopez Alcaraz & Strodthoff 2023.)*
  * **Utility Package Mentioned (Section 6.6 Footnote 1, p. 9, `main.tex` L977):** Numba (`https://github.com/numba/numba`) for JIT-accelerated linear spline prior construction.
  * **Dataset Links (Appendix B.3 Table 15, p. 12, `main.tex` L1244–1249 — plain text strings, not clickable `\href`):**
    * `Sines`: `https://github.com/jsyoon0823/TimeGAN`
    * `Stocks`: `https://finance.yahoo.com/quote/GOOG`
    * `ETTh`: `https://github.com/zhouhaoyi/ETDataset`
    * `MuJoCo`: `https://github.com/google-deepmind/dm_control`
    * `Energy`: `https://archive.ics.uci.edu/dataset`
    * `fMRI`: `https://www.fmrib.ox.ac.uk/datasets`

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **TimeBridge** is a **non-iterative, score-based Denoising Diffusion Bridge Model (DDBM)** (Zhou et al., 2024) adapted to **continuous multivariate time series** $\mathbf{x} \in \mathbb{R}^{d \times \tau}$ (Section 2 p. 2 writes $\mathbb{R}^{d \times \tau}$, while Section 4.1–4.2 writes $\tau \times d$, e.g. `(24 × 7)` for ETTh).
  * Instead of transporting data $\mathbf{x}_0$ to an isotropic standard Gaussian $\mathcal{N}(\mathbf{0}, \mathbf{I})$ (standard DDPM/EDM) or solving Schrödinger bridges via expensive Iterative Proportional Fitting (IPF), TimeBridge applies **Doob's $h$-transform** (Eqs. 5–7) to construct a tractable bridge between data $\mathbf{x}_0$ and any chosen endpoint prior $\mathbf{x}_T = \mathbf{y}$.
  * **Forward Bridge Process (VP Schedule, Section 3.2 Eqs. 8–10, Appendix A.2 Table 13, Appendix B.3 Eqs. 29–30):**
    * Uses the **Variance-Preserving (VP)** diffusion bridge (preferred over Variance-Exploding [VE] per Table 7 ablation):
      $$q(\mathbf{x}_t \mid \mathbf{x}_0, \mathbf{x}_T) = \mathcal{N}\!\left(\hat{\boldsymbol{\mu}}_t, \hat{\sigma}_t^2 \mathbf{I}\right), \quad \hat{\boldsymbol{\mu}}_t = \frac{\mathrm{SNR}_T}{\mathrm{SNR}_t}\frac{\alpha_t}{\alpha_T}\mathbf{x}_T + \alpha_t \mathbf{x}_0\!\left(1 - \frac{\mathrm{SNR}_T}{\mathrm{SNR}_t}\right), \quad \hat{\sigma}_t^2 = \sigma_t^2\!\left(1 - \frac{\mathrm{SNR}_T}{\mathrm{SNR}_t}\right),$$
      with $\mathrm{SNR}_t = \alpha_t^2 / \sigma_t^2$, parameterized via EDM hyperparameters $(\beta_{\min}, \beta_d, \sigma_{\text{data}})$ (see Anomaly #2 for a missing square root in Appendix B.3 Eq. 30).
  * **Direct Denoiser ($D_\theta$) Prediction vs F-Matching:** Directly predicts clean data $D_\theta(\mathbf{x}_t, t, \mathbf{x}_T) \approx \mathbf{x}_0$ rather than EDM's $c_{\text{skip}}/c_{\text{out}}$ $F$-matching reparameterization (motivated by time-series stochasticity; Table 7 compares `D`-matching vs `F`-matching).
* **Mixed-Type / Categorical / Static Covariate Handling:**
  * **None — strictly continuous multivariate time series only.** The framework provides no categorical codecs, discrete diffusion transitions, static entity embeddings, or mixed-type relational table support.
* **Backbone Architecture (Section 3.2 Eqs. 12–16, Appendix B.3 Table 14):**
  * Directly inherits the **Diffusion-TS** (Yuan & Qiao, 2024) encoder–decoder Transformer with **seasonal–trend decomposition**:
    * Trend synthesis: polynomial basis regressor $V_{\text{tr}}^t = \sum_{i=1}^K (C \cdot \mathrm{Linear}(w_{\text{tr}}^{i,t}) + X_{\text{tr}}^{i,t})$ (Eq. 12).
    * Seasonal synthesis: Top-$K$ discrete Fourier transform amplitude/phase cosine synthesis $S_{i,t}$ (Eqs. 13–15).
    * Additive reconstruction: $D_\theta = V_t^{\text{tr}}(\theta, \mathbf{x}_t, t, \mathbf{x}_T) + \sum_{i=1}^K S_{i,t}(\theta, \mathbf{x}_t, t, \mathbf{x}_T) + R(\theta, \mathbf{x}_t, t, \mathbf{x}_T)$ (Eq. 16).
  * **Width & Depth (Table 14, inherited from Diffusion-TS):** `4` attention heads across all 6 datasets; head dim `16` (`d_model = 64`) on Sines, MuJoCo, ETTh, Stocks and `24` (`d_model = 96`) on Energy, fMRI; Encoder/Decoder layers `(1/2)` Sines, `(3/2)` MuJoCo & ETTh, `(2/2)` Stocks, `(4/3)` Energy, `(4/4)` fMRI.
  * **Under-specified $\mathbf{x}_T$ conditioning interface:** Equation (16) writes $D_\theta(\mathbf{x}_t, t, \mathbf{x}_T)$ as explicitly conditioned on prior $\mathbf{x}_T$, and Section 6.3 (p. 7) states *"we feed the trend into a conditional embedding and concatenate it with the original embedding"*, but the paper never specifies whether unconditional TimeBridge / TimeBridge-GP also passes $\mathbf{x}_T$ into the network (or via concatenation/cross-attention/AdaLN) or what architecture the conditional embedding layer uses.
* **Training Objective (Section 3.2 Eq. 17):**
  * Combines time-domain and frequency-domain L2 losses weighted by $w_t$ and Fourier weight $\lambda$:
    $$\mathcal{L}_\theta = \mathbb{E}_{t, \mathbf{x}_0}\!\left[w_t \left(\|\mathbf{x}_0 - D_\theta(\mathbf{x}_t, t, \mathbf{x}_T)\|^2 + \lambda \|\mathrm{FFT}(\mathbf{x}_0) - \mathrm{FFT}(D_\theta(\mathbf{x}_t, t, \mathbf{x}_T))\|^2\right)\right].$$
  * **Major omission:** Exact formulas/values for loss weight schedule $w_t$, Fourier weight $\lambda$, time-sampling distribution $p(t)$, optimizer $\beta_1/\beta_2$, LR scheduler, warmup iterations, EMA decay, gradient accumulation, and dropout are **never stated** in the paper (deferred to *"follow the base setups of Yuan and Qiao [54]"* plus Table 14's `Warmup Learning rate = 0.008` — a 10× typo vs Diffusion-TS's `0.0008`!).
* **Four Task-Tailored Prior Designs & Conditioning Mechanisms (Section 4, Algorithm 1):**
  1. **Unconditional Data-Dependent Prior (`TimeBridge`, Section 4.1 Eq. 18):** $\mathbf{x}_T \sim \mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(\boldsymbol{\sigma}^2))$, where $\boldsymbol{\mu}, \boldsymbol{\sigma}^2 \in \mathbb{R}^{\tau \times d}$ are the empirical elementwise mean and variance computed independently per `(timestamp, feature)` over training samples.
  2. **Unconditional Time-Dependent GP Prior (`TimeBridge-GP`, Section 4.1 Eq. 19 & Appendix B.3 Eq. 28):** Adds a temporal RBF kernel across timestamps $i, j \in \{1, \dots, \tau\}$ to the empirical diagonal covariance:
     $$\mathbf{x}_T \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma}), \quad \boldsymbol{\Sigma}_{i,j} = \mathrm{diag}(\boldsymbol{\sigma}^2)_{i,j} + \eta \exp(-|i - j|^2),$$
     with tuned kernel scale $\eta \in \{0.1, 0.3, 0.5, 1\}$ (Table 14). *(Note: Section 4.1 writes $\eta\exp(-\gamma|i-j|^2)$, whereas Appendix B.3 Eq. 28 silently drops $\gamma$, fixing $\gamma = 1$; also unstated whether GP covariance is independent per feature channel $d$.)*
  3. **Soft Trend-Conditioned Prior (Section 4.2 & Section 6.3):** Sets paired endpoint prior $\mathbf{x}_T = \mathbf{y}$ (where $\mathbf{y}$ is a linear, degree-3 polynomial, or Butterworth-filtered trend of $\mathbf{x}_0$) **in addition to** passing $\mathbf{y}$ into the conditional embedding, eliminating test-time penalty/guidance functions.
  4. **Hard Fixed-Point / Imputation Prior + Point-Preserving Sampler (Section 4.2 Eq. 20 & Algorithm 1):** Constructs $\mathbf{x}_T$ via feature-wise **linear spline interpolation** between observed timestamps (clamped constant before first observation $k < k_0$ and after last observation $k \ge k_{|K|-1}$; accelerated with Numba JIT; quadratic interpolation ablated in Table 11), then runs **Algorithm 1 (Point-Preserving Sampler)**, which multiplies the reverse bridge drift and stochastic churn noise by the mask so observed entries remain fixed at their exact values throughout reverse integration. *(See Anomaly #3 for three mathematical/sign bugs in Algorithm 1's printed pseudocode!)*
* **Parameter Counts:**
  * **Not reported anywhere in the paper.** Because TimeBridge reuses Diffusion-TS's exact encoder–decoder dimensions (Table 14), parameter counts should match Diffusion-TS (`~232K–1.38M` across the 6 datasets) plus any conditional $\mathbf{x}_T$ projection layers (to be verified in Stage 2).
* **NFE & Sampling Cost (Table 1 p. 2, Table 12 p. 9, Appendix B.3 p. 12):**
  * **Sampler:** Second-order **Heun hybrid stochastic–deterministic DDBM sampler** with **40 discretization steps** and churn ratio **`s = 0.33`**, yielding **`119` NFE** (`40 × 3 - 1 = 119`: 1 Euler-Maruyama churn evaluation + 2 Heun ODE predictor–corrector evaluations per step, omitting the corrector on the final step `i = 1`).
  * **Runtime (Table 12, p. 9; ETTh `18,000` steps on RTX 4090):** Prior construction `0.09s` (uncond) / `2.90s` (imput); training `0.086s/iter` (`1548s` total = `1.06×` Diffusion-TS's `1458s`); sampling `25.05s` (`0.28×` Diffusion-TS's `90.14s`; Figure 2 & commented `tab:comp`: `1.426 ms/example` vs Diffusion-TS `5.008 ms/example` at BS=512).
* **Sequence Length & Extrapolation Contract:**
  * Fixed training window length $\tau \in \{24, 48, 64, 100, 192, 360\}$ (because $\boldsymbol{\mu}, \boldsymbol{\sigma}^2 \in \mathbb{R}^{\tau \times d}$, GP matrix $\boldsymbol{\Sigma} \in \mathbb{R}^{\tau \times \tau}$, and Diffusion-TS polynomial basis $C$ are fixed to $\tau$). No variable-length padding mask or out-of-window horizon extrapolation is supported.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (16 Numbered Tables Total: 12 Main Body + 4 Appendix; Plus 2 Commented-Out Tables & 1 Algorithm)

All 16 compiled tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (**16 CSV files, 102 data rows, 805 data cells; 100% of 554 numeric cells programmatically verified against `tex/main.tex` with 0 mismatches**):

| Table # | CSV File | PDF Location | LaTeX Label | Rows | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 1, p. 2 | `tab:compar` | 4 | Qualitative capability comparison (`SSSD`, `DiffTime`, `Diffusion-TS`, `TimeBridge`: Sampler, Steps, 5 capability flags). |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 6.2, p. 6 | `tab:main` | 24 | Main unconditional `W=24` benchmark: **3 metrics** (`Context-FID`, `Correlational`, `Discriminative` — **omits Predictive Score!**) × 8 models (`5` copied `†` from Diffusion-TS + reimplemented `Diffusion-TS` + `TimeBridge` + `TimeBridge-GP`) × 6 datasets + `Average (rank)`. Copies verbatim typo `0.111±020` (`TimeVAE†` ETTh Correlational). |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 6.2, p. 6 | `tab:long` | 10 | Long-horizon unconditional `W=64`: `ETTh`, `Stocks`, `Energy`, `fMRI` + `Average` × 2 models (`Diffusion-TS` vs `TimeBridge-GP`) × 3 metrics (`C.-FID`, `Corr.`, `Disc.`; Predictive rows commented out in `main.tex` L613–614). |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | Sec. 6.3, p. 7 | `tab:main-trend` | 12 | Trend-conditioned synthesis on `ETTh` & `Energy` × 3 trend types (`Linear`, `Polynomial`, `Butterworth`) × 3 metrics × 4 methods (`Trend Baseline`, `SSSD`, `Diffusion-TS`, `TimeBridge`) + `Average (rank)`. |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | Sec. 6.4, p. 7 | `tab:main-mujoco` | 3 | MuJoCo (`W=100`) random-mask imputation MSE (`1e-3` scale) at `70%, 80%, 90%` × 10 methods (9 baselines adopted from SSSD & Diffusion-TS + `TimeBridge`). |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | Sec. 6.4, p. 7 | `tab:main-imputation` | 6 | ETTh & Energy (`W=48`) geometric-mask imputation **MSE & MAE** at `25%, 50%, 75%` × 4 methods (`SSSD`, `Diffusion-TS`, `TimeBridge`, `TimeBridge-75%`). Scale unstated (Energy MSE `12.03–199.38` implies unnormalized raw scale, contradicting Fig. 6's `[0, 1]` scale). |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | Sec. 6.5, p. 8 | `tab:ablation` | 8 | Training/sampling ablation on `ETTh` & `Energy` (`Context-FID` & `Discriminative`): `TimeBridge-GP` vs `VE scheduler`, `F-matching`, `w/o Fourier` (`w/o Decomposition` commented out in `main.tex` L871, L874). |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | Sec. 6.5, p. 8 | `tab:wasserstein` | 2 | Empirical Wasserstein distance between data and prior (`N(0,I)` vs `N(μ,Σ)` uncond; `N(0,I)` vs `Linear Spline` imput) on `ETTh` & `Energy`. |
| **Table 9** | [`tables_paper/table_9.csv`](tables_paper/table_9.csv) | Sec. 6.5, p. 8 | `tab:extreme` | 4 | Extreme-value tail ablation (top `20%` & `50%` variance samples) on `ETTh`, `Energy`, `Stock` (`C.-FID` & `Corr.`): `Diffusion-TS` vs `Ours` (all 12/12 bold for `Ours`, contradicting text claim "10 out of 12"!). |
| **Table 10** | [`tables_paper/table_10.csv`](tables_paper/table_10.csv) | Sec. 6.5, p. 8 | `tab:seq_len_comparison` | 4 | Longer-sequence unconditional comparison (`Stocks`, `ETTh` at `W = 192, 360`) across `Context-FID`, `Cross-Correlation`, `Discriminative`: `Diffusion-TS` vs `Ours` (point estimates only, no uncertainty intervals). |
| **Table 11** | [`tables_paper/table_11.csv`](tables_paper/table_11.csv) | Sec. 6.5, p. 9 | `tab:interp` | 2 | Linear vs Quadratic interpolation prior MSE at `25%, 50%, 75%` on `ETTh` & `Energy`. **Contains critical reversed-column error on ETTh (`0.66, 0.20, 0.15` decreasing with missingness!).** |
| **Table 12** | [`tables_paper/table_12.csv`](tables_paper/table_12.csv) | Sec. 6.6, p. 9 | `tab:compute_timebridge` | 2 | Compute efficiency breakdown (Prior Init/Uncond/Imput, Training iter/step & total, Sampling time) for `Diffusion-TS` vs `Ours` (ETTh 18K steps, dataset unstated in caption). |
| **Table 13** | [`tables_paper/table_13.csv`](tables_paper/table_13.csv) | App. A.2, p. 11 | `tab:noise_sch` | 2 | Mathematical formulas for `VP` and `VE` diffusion bridge settings in DDBM. |
| **Table 14** | [`tables_paper/table_14.csv`](tables_paper/table_14.csv) | App. B, p. 12 | `tab:uncond-setting` | 10 | Unconditional hyperparameters across all 6 datasets (Base setup + `β_min`, `β_d`, `σ_data`, GP `η`). Contains verbatim 10× typo `Warmup Learning rate = 0.008` (vs Diffusion-TS `0.0008`). |
| **Table 15** | [`tables_paper/table_15.csv`](tables_paper/table_15.csv) | App. B.3, p. 12 | `tab:data-setting` | 6 | Dataset summary (`Sample size`, `# of features`, `Datatset link` [verbatim typo]) copied from Diffusion-TS Table 11. |
| **Table 16** | [`tables_paper/table_16.csv`](tables_paper/table_16.csv) | App. B.3, p. 12 | `tab:cond-setting` | 3 | Conditional (Trend & Imputation) hyperparameters (`β_min`, `β_d`, `σ_data`) on `Mujoco`, `ETTh`, `Energy` (`0.05†`, footnote `0.025` for Energy Butterworth trend). |
| *(Commented)* | *(not compiled)* | `main.tex` L598–619 | `tab:long` (old) | — | Earlier layout of Table 3 including commented-out `Predictive score` rows (`Diffusion-TS` vs `TimeBridge-GP`: ETTh `0.115` vs `0.114`, Stocks `0.038` vs `0.038`, Energy `0.249` vs `0.250`, fMRI `0.103` vs `0.100`). |
| *(Commented)* | *(not compiled)* | `main.tex` L1022–1037 | `tab:comp` | — | NFE & sampling latency (ms/sample at BS=512) on ETTh & Stocks: Diffusion-TS `500 NFE` (`5.008 / 4.670 ms`) & `119 NFE` (`1.038 / 1.104 ms`; C-FID degrades to `0.244 / 0.252`) vs TimeBridge `119 NFE` (`1.426 / 1.429 ms`). Source of Figure 2's Time bars! |
| **Algorithm 1** | *(pseudocode)* | Sec. 4.2, p. 5 | `alg:hybrid_sampler` | — | *Point-preserving Sampler for TimeBridge* (hybrid churn + Heun ODE bridge sampler with masked updates). |

* **Boldface (Best) & Underline (Second-Best) Highlights Recorded:**
  * **Table 2:** `TimeBridge-GP` ranks #1 on all three `Average` columns (`C.-FID 0.051`, `Corr. 0.329`, `Disc. 0.059`), `TimeBridge` ranks #2 (`0.059`, `0.371`, `0.061`), `Diffusion-TS` ranks #3 (`0.086`, `0.383`, `0.072`). Per-dataset exceptions where baselines win: `MuJoCo C.-FID` (`Diffusion-TS` bold `0.012` vs `TimeBridge-GP` underlined `0.016`), `Sines C.-FID` (tie bold `DiffTime†` & `TimeBridge-GP` `0.006±.001`), `Sines Corr.` (tie bold `DiffTime†` `0.017±.004` & `Diffusion-TS` `0.017±.006`), `Stocks Corr.` (`DiffTime†` bold `0.006±.002`), `Energy Corr.` (`Diffusion-TS` bold `0.874±.163`), `Energy Disc.` (`Diffusion-TS` bold `0.126±.007`). `TimeBridge` beats `TimeBridge-GP` on `fMRI Disc.` (`0.077` vs `0.082`) and ties on `ETTh Disc.` (`0.052`).
  * **Table 3 (`W=64`):** `TimeBridge-GP` is bold on `ETTh`, `Stocks` (tied `0.005` on `Corr.`, only `TimeBridge-GP` bolded), `fMRI`, and `Average`; **`Diffusion-TS` is bold on ALL THREE `Energy` metrics** (`0.067`, `0.442`, `0.065` vs `0.072`, `0.548`, `0.149`).
  * **Table 4 (Trend):** `TimeBridge` is bold on all 6 `C.-FID` cells, 5/6 `Corr.` cells (`Diffusion-TS` bold on `Energy Butterworth` `0.4816` vs `0.4833`, tied bold on `ETTh Polynomial` `0.0238`), and 5/6 `Disc.` cells (`Diffusion-TS` bold on `Energy Linear` `0.0031` vs `0.0054`).
  * **Table 5 (MuJoCo Imputation):** `TimeBridge` bold across all three (`0.19±.00`, `0.26±.02`, `0.60±.02`); 2nd-best underlined is `CSDI` at `70%` (`0.24±.03`) and `Diffusion-TS` at `80%`/`90%` (`0.43±.03`, `0.73±.12`).
  * **Table 6 (ETTh & Energy Imputation):** `TimeBridge-75%` is bold on 11/12 cells (tied bold with `TimeBridge` on `ETTh 25% MAE 0.220` and identical on all `75%` cells); **`SSSD` is bold on `ETTh 75% MSE` (`0.588±0.012` vs `TimeBridge` underlined `0.661±0.031`)**. Note `ETTh 50%` `TimeBridge` (`0.226`, `0.248`) is accidentally left un-underlined despite being 2nd best.
  * **Table 7 (Ablation):** `TimeBridge-GP` bold on all 4 cells (tied bold with `F-matching` on `ETTh Disc. 0.052`).
  * **Table 8 (Wasserstein):** `Ours` bold on all 4 cells (`2.387` vs `14.285`; `0.485` vs `8.000`; `6.376` vs `28.128`; `1.494` vs `16.113`).
  * **Table 9 (Extreme):** `Ours` bold on **all 12/12 cells** (contradicting text's "10 out of 12").
  * **Table 10 (W=192, 360):** `Ours` bold on 11/12 cells; **`Diffusion-TS` bold on `ETTh (192) Context-FID`** (`1.021` vs `1.535`).
  * **Table 11 (Interp):** No bolding or underlining applied.

#### Compiled Figures (6 Figures Covering 19 / 19 Disk Image Assets)

Full per-figure audit (separating Caption/Text Claims vs direct `read_file` Plot-Read Observations, plus exact vector calibration of Figure 2's 12 bars) is documented in [`figures_paper.md`](figures_paper.md):
* **Figure 1 (p. 1):** Framework schematic (`figure1_final.pdf`).
* **Figure 2 (p. 2):** Multi-axis empirical accuracy & latency bar chart (`plot_acc_time.pdf`, all 12 bars vector-calibrated and traced back to Tables 2, 4, 5, and commented-out `tab:comp`).
* **Figure 3 (p. 4):** 5-scenario conceptual grid (`toy_*.pdf`).
* **Figure 4 (p. 7):** 6-dataset t-SNE scatter grid (`*_tsne.png`, revealing pure-blue wing artifacts on `Energy` matching Table 2's Discriminative gap).
* **Figure 5 (p. 9):** Reverse-bridge trajectories on `ETTh` for linear/polynomial trend priors and point-preserving imputation (`path_*.pdf`).
* **Figure 6 (p. 9):** Qualitative `W = 48` imputation comparisons on `ETTh` and `Energy` plotted in `[0, 1]` scale (`{etth,energy}_imputation.pdf`).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (Exact 6 Core Datasets of Diffusion-TS / `P01_uncond_ts_w24` — Zero CMAPSS or Mixed-Type Datasets)

| Dataset | Type | Sample Size (Table 15) | `# of features` ($d$) | Paper Description & Claimed Source | Tasks Evaluated in Paper |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Sines** | Synthetic | 10,000 | 5 | Independent sine waves with varying frequencies and phases (`jsyoon0823/TimeGAN`) | Uncond. `W=24` (Table 2, Fig. 4a) |
| **MuJoCo** | Simulated | 10,000 | 14 | Multivariate physics simulation (`google-deepmind/dm_control`) | Uncond. `W=24` (Table 2, Fig. 4b); Random-mask Imputation `W=100` (`70/80/90%`, Table 5) |
| **ETTh** | Real | 17,420 | 7 | Electricity Transformer Temperature (`zhouhaoyi/ETDataset`) | Uncond. `W=24, 64, 192, 360` (Tables 2, 3, 10, Fig. 4c); Trend `W=24?` (Table 4, Fig. 5a); Geom. Imputation `W=48` (`25/50/75%`, Tables 6, 11, Figs. 5b, 6a); Ablation, Wasserstein, Extreme, Compute (Tables 7, 8, 9, 12) |
| **Stocks** | Real | 3,773 | 6 | Daily Google (`GOOG`) stock prices and volumes (Yahoo Finance) | Uncond. `W=24, 64, 192, 360` (Tables 2, 3, 10, Fig. 4d); Extreme top-`k%` (Table 9) |
| **Energy** | Real | 19,711 | 28 | UCI Appliances Energy Prediction in a low-energy building | Uncond. `W=24, 64` (Tables 2, 3, Fig. 4e); Trend (Table 4); Geom. Imputation `W=48` (`25/50/75%`, Tables 6, 11, Fig. 6b); Ablation, Wasserstein, Extreme (Tables 7, 8, 9) |
| **fMRI** | Simulated | 10,000 | 50 | BOLD functional MR imaging, 50 selected features (FMRIB NetSim) | Uncond. `W=24, 64` (Tables 2, 3, Fig. 4f) |

* **Overlap with `P03_reference_cohorts` (CMAPSS / PTB-XL / Citi Bike / Walmart):** **Zero overlap in the published paper.** Neither CMAPSS nor any mixed-type sequential tabular dataset is mentioned or evaluated anywhere in `arXiv:2408.06672v3`. Exact dataset overlap in the paper is **100% concentrated on `P01_uncond_ts_w24`** (all 6 core datasets) plus `ETTh`/`Energy` `W=48` and `MuJoCo` `W=100` conditional tasks inherited directly from Diffusion-TS.

#### Data Preprocessing, Normalization & Masking

* **Normalization / Scaling:**
  * Section 6.1 (p. 6) states *"we assess three metrics for unconditional time series generation on a normalized (0-1) scale."*
  * **Undocumented details:** Exact scaling transform (MinMax `[0, 1]` vs `[-1, 1]` inside bridge training), scaler fit scope (global vs train-only), sliding-window stride, and **evaluation scale for Imputation (Tables 5, 6, 11) and Wasserstein (Table 8)** are **never documented**. Notably, Table 6 `Energy` MSE (`12.03–199.38`) and `ETTh` MSE (`0.146–0.774`) cannot lie on `[0, 1]` (implies raw physical unnormalized scale), yet Figure 6 plots ETTh & Energy imputation on `[0, 1]`.
* **Trend Extraction (Section 6.3, p. 7):** Uses three trends per window: `Linear`, `Polynomial (degree 3)`, and `Butterworth filter`. Exact fitting method (OLS per channel? per window?), Butterworth filter order, and cutoff frequency are **unstated**. Also the sequence length (`W=24` vs `W=48`) for Table 4 is only implied via *"reimplement the experiments in Table 2"* (`W=24`).
* **Imputation Masking (Section 6.4, p. 8):**
  * `MuJoCo` (`W=100`): random masks at `{70%, 80%, 90%}` missingness.
  * `ETTh` & `Energy` (`W=48`): geometric masks from Zerveas et al. (2021) at `{25%, 50%, 75%}` missingness (exact mean missing-segment length $l_m$ unstated; notably **drops Diffusion-TS's broken `90%` level**, stopping at `75%`!).
  * `TimeBridge-75%`: trains a single imputation bridge using 75% missingness (unspecified whether 75% masks are resampled dynamically per epoch or fixed) and evaluates zero-shot across `25%, 50%, 75%`.

#### Split Topology & Authors' Exact Motivation

The paper evaluates **five main experimental regimes**, yet **ZERO train/test split ratios, chronological vs random split policies, or sample counts are stated anywhere in the paper** (unlike Diffusion-TS Appendix C.6's 90/10 note):

1. **Short-Term Unconditional Generation (`W = 24`, Table 2; Fig. 4):**
   * *Claimed protocol:* Follows Diffusion-TS / TimeGAN setup on all 6 datasets (`Sines`, `MuJoCo`, `ETTh`, `Stocks`, `Energy`, `fMRI`). Section 6.2 states *"the prior mean and variance are derived from the training datasets"* (and Section 6.6 mentions *"18K training samples"* for ETTh, which has `17,420` total rows — strongly implying `proportion = 1.0` / `NO_HOLDOUT_POPULATION`!).
   * *Motivation:* Standard legacy benchmark comparability against TimeVAE, TimeGAN, Cot-GAN, Diffwave, DiffTime, and Diffusion-TS while isolating the effect of replacing $\mathcal{N}(\mathbf{0}, \mathbf{I})$ with data-dependent ($\mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(\boldsymbol{\sigma}^2))$) and time-dependent GP priors on the identical Diffusion-TS backbone.
2. **Long-Horizon Unconditional Generation (`W = 64` Table 3; `W = 192, 360` Table 10):**
   * *Datasets:* `ETTh`, `Stocks`, `Energy`, `fMRI` at `W = 64`; `Stocks` & `ETTh` at `W = 192, 360`.
   * *Motivation:* Test whether data/time-dependent priors preserve distributional and correlation structure over cyclic/annual horizons where standard Gaussian priors degrade (controlling only $\sigma_{\text{data}}$ at `W = 192, 360`).
   * *Split/config ambiguity:* Number of generated samples, window stride, train/test split, and exact $\sigma_{\text{data}}$ values for `W = 64, 192, 360` are all unstated.
3. **Trend-Conditioned Soft-Constraint Generation (Table 4; Fig. 5a):**
   * *Datasets:* `ETTh` & `Energy` with `Linear`, `Polynomial (deg 3)`, and `Butterworth` trends.
   * *Motivation:* Answer **RQ3**—show that setting the bridge endpoint prior directly to the trend $\mathbf{x}_T = \mathbf{y}$ preserves data scale and improves Context-FID/Discriminative quality over conditional-embedding-only `SSSD` and `Diffusion-TS`.
   * *Split ambiguity:* Train/test split (and whether test trends come from held-out real series or the full dataset!) is completely unstated.
4. **Hard-Constraint Fixed-Mask Imputation (`MuJoCo W = 100` Table 5; `ETTh` & `Energy W = 48` Tables 6 & 11; Figs. 5b, 6):**
   * *Motivation:* Answer **RQ4**—show that piecewise linear spline endpoint priors + point-preserving reverse sampling outperform task-specific imputation models (`CSDI`, `SSSD`) and zero-retraining Langevin guidance (`Diffusion-TS`), and generalize across missingness levels via a single `TimeBridge-75%` model.
   * *Split ambiguity:* Train/test split ratios (`80/20` NRTSI for MuJoCo? `90/10` chronological for ETTh/Energy?) are never stated.
5. **Diagnostic & Sensitivity Studies (Tables 7, 8, 9, 12):**
   * Ablation (`VE` vs `VP`, `F-matching` vs `D`-matching, `w/o Fourier`), Wasserstein distance between prior and data, extreme top-`20%/50%`-variance subsets (Section 6.5 extracts top-$k\%$ high-variance windows separately from real and synthetic sets — leaving unspecified whether variance is computed across time, channels, or both!), and runtime profiling (Table 12).

#### Evaluation Protocol (Section 6.1 & Appendix B.2)

* **Unconditional & Trend-Conditioned Metrics (Normalized `(0-1)` Scale):**
  * **Context-FID (C.-FID):** Fréchet distance on embeddings from a *"pre-trained TS2Vec model"* (exact TS2Vec training data/protocol unstated, inherited from Diffusion-TS).
  * **Correlational Score (Corr.):** Entrywise absolute error between feature correlation matrices divided by hardcoded `10` (Appendix B.2 Eqs. 26–27; fixes Diffusion-TS's `X_i X_i` and square-root typos, still unnormalized by $d$).
  * **Discriminative Score (Disc.):** $|\text{accuracy} - 0.5|$ of a post-hoc classifier (exact classifier architecture, hidden size, iterations, and split omitted in paper).
  * **Predictive Score Omitted:** Completely excluded from all compiled tables (only traces remain commented out in `main.tex` L613–614 and L968).
* **Imputation Metrics:** **MSE** (`1e-3` scale on MuJoCo Table 5; unstated scale on ETTh/Energy Tables 6 & 11) and **MAE** (Table 6).
* **Hardware, Replicates & Seeds:**
  * **Hardware (Section 6.1, p. 6):** Four **NVIDIA GeForce RTX 4090 GPUs** running PyTorch.
  * **Replicates:** *"We report the mean and its interval of five runs"* (Section 6.1, p. 6) — does **not** define whether `"interval"` is ±1 SD, ±1 SE, or 95% Student-t CI (as in Diffusion-TS's `display_scores`!), nor whether 5 runs are independent model trainings or 5 evaluator repeats on 1 generator. Tables 8, 9, 10, 11 report point estimates with no uncertainty intervals.
  * **Random Seeds:** **Zero random seeds** are reported anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **Table 11 (`tab:interp`, p. 9) Reversed-Column Error on ETTh vs Table 6 (`tab:main-imputation`, p. 7):**
   * Table 11 reports `ETTh` Linear MSE as **`25% = 0.66`, `50% = 0.20`, `75% = 0.15`** (and Quadratic **`0.63, 0.20, 0.12`**) — decreasing monotonically as missingness *triples* from 25% to 75%! Comparing directly with Table 6 `TimeBridge-75%` ETTh MSE (`25% = 0.146 ≈ 0.15`, `50% = 0.199 ≈ 0.20`, `75% = 0.661 ≈ 0.66`) proves the **three ETTh columns in Table 11 were pasted in reverse order (`75%, 50%, 25%` into `25%, 50%, 75%`)**! Additionally, `Energy` Linear `25% = 12.97` in Table 11 disagrees slightly with Table 6 `TimeBridge-75%` `12.03±0.40` (while `50% = 23.07` and `75% = 63.84` match Table 6 verbatim).
2. **Mathematical Errors in Score Formula (Eq. 11) and EDM VP Schedule (Eq. 30):**
   * **Eq. (11) (p. 3, `main.tex` L388) Missing Minus Sign:** Right above Eq. (11) the paper correctly writes $\nabla_x \log p(x;\sigma) = (D(x;\sigma) - x)/\sigma^2$, yet Eq. (11) flips the numerator to $\mathbf{x}_t - \hat{\boldsymbol{\mu}}_t(D_\theta)$ instead of $-(\mathbf{x}_t - \hat{\boldsymbol{\mu}}_t(D_\theta)) / \hat{\sigma}_t^2$.
   * **Eq. (30) (p. 12, `main.tex` L1295) Missing Square Root & EDM/VP Confusion:** Writes $\alpha_t = e^{-\frac{1}{4}\beta_d t^2 - \frac{1}{2}\beta_{\min} t}$ alongside $\sigma_t = e^{\frac{1}{2}\beta_d t^2 + \beta_{\min} t} - 1$, omitting the square root $\sqrt{\cdot}$ from EDM's $\sigma_{\text{EDM}}(t) = \sqrt{e^{\frac{1}{2}\beta_d t^2 + \beta_{\min} t} - 1}$ AND conflating EDM's scaled noise $\sigma_{\text{EDM}}(t) = \sqrt{1 - \alpha_t^2}/\alpha_t$ with VP's $\sigma_t^{\text{VP}} = \sqrt{1 - \alpha_t^2}$!
3. **Three Bugs in Algorithm 1 (`alg:hybrid_sampler`, p. 5, `main.tex` L534–556):**
   * **Inverted mask (`m` vs `1 - m`):** Line 506 defines `m` as **`0` for missing and `1` for observed** ($\mathbf{c} = \mathbf{y} \odot \mathbf{m}$), yet Algorithm 1 lines 6, 8, and 11 multiply the update drift and churn noise by `⊙ m`, which would update **only observed entries** and leave missing entries frozen at linear interpolation!
   * **Imaginary square root (`sqrt(t̃_i - t_i)`):** Line 543 defines $\tilde{t}_i \leftarrow t_i + s(t_{i-1} - t_i)$. Since $0 = t_0 < \dots < t_\Gamma = T$, $t_{i-1} < t_i$, so $\tilde{t}_i - t_i < 0$ — making $\sqrt{\tilde{t}_i - t_i}$ on line 546 imaginary! (In DDBM/EDM stochastic churn, churn steps *upward* to a higher noise level $\tilde{t}_i > t_i$ or uses $\sqrt{|\tilde{t}_i - t_i|}$.)
   * **Negated reverse drift sign:** Comparing Eq. (6) ($d\mathbf{x}_t = [\mathbf{f} - g^2(\mathbf{s} - \mathbf{h})]dt$) with Algorithm 1 lines 545, 547, 550 ($\mathbf{d} = -\mathbf{f} + g^2(\mathbf{s} - \mathbf{h})$) multiplied by negative $(t_{i-1} - \tilde{t}_i) < 0$ reverses the sign of the reverse-time integration step.
4. **Table 14 (`tab:uncond-setting`, p. 12) 10× Warmup Learning Rate Typo:**
   * Lists `Warmup Learning rate = 0.008` across all 6 datasets under `Base setup [54]`, whereas Diffusion-TS (Yuan & Qiao, 2024, Table 8) uses **`0.0008`** (`8e-4`) — a 10× decimal typo.
5. **Table 9 (`tab:extreme`, p. 8) Prose-vs-Table Win-Count Contradiction:**
   * Section 6.5 prose (`main.tex` L916) claims *"Our method outperformed **10 out of 12** metrics"*, yet in Table 9 `Ours` is bold and strictly better in **all 12 out of 12** cells (likely leftover text from a prior revision).
6. **Table 6 vs Figure 6 Undocumented Scale Contradiction:**
   * Section 6.1 specifies `(0-1)` normalization for unconditional metrics, and Figure 6 plots ETTh & Energy imputation trajectories in `[0, 1]` scale, yet Table 6 reports `Energy` MSE of `12.03–199.38` and `ETTh` MSE of `0.146–0.774` (unnormalized raw physical scale) without ever stating the scale or unit in Table 6 or Section 6.4.
7. **Verbatim Inheritance of Diffusion-TS Typos & Flaws:**
   * Table 2 (`tab:main`, p. 6) copies Diffusion-TS Table 1's exact typo **`0.111±020`** (`TimeVAE†` ETTh Correlational, missing decimal point).
   * Section 3.2 (p. 4, `main.tex` L409) copies Diffusion-TS's swapped definition *"$A_{i,t}^{(k)}$ and $\Phi_{i,t}^{(k)}$ are the phase and amplitude ... respectively"* (and overloads $K$ for both decoder block count and Top-$K$ frequencies in Eqs. 12–16).
   * Table 15 (`tab:data-setting`, p. 12) copies Diffusion-TS Table 11's raw-row vs window-count mix (`Stocks 3773`, `Energy 19711`) and introduces header typo **`Datatset link`**.
8. **Silent Omission of Predictive Score & Selective Discussion of Unfavorable Results:**
   * **Predictive Score** (standard 4th metric in TimeGAN/Diffusion-TS) is completely dropped from Table 2 and commented out in `tab:long` (`main.tex` L613–614) and prose (`main.tex` L968).
   * On **`Energy`**, `Diffusion-TS` beats both `TimeBridge` and `TimeBridge-GP` on `W=24` Correlational & Discriminative scores (Table 2: `0.874` vs `0.902/1.064`, `0.126` vs `0.165/0.167`) and beats `TimeBridge-GP` on **all three `W=64` metrics** (Table 3: `0.067` vs `0.072`, `0.442` vs `0.548`, `0.065` vs `0.149`), corroborated by visible blue wing artifacts in Figure 4(e) — none of which is discussed in Section 6.2.
   * On `ETTh 75%` imputation MSE (Table 6), `SSSD` (`0.588±0.012`) outperforms `TimeBridge` (`0.661±0.031`), unmentioned in Section 6.4 prose (which claims *"Both tables demonstrate that TimeBridge achieves the lowest measures in imputation tasks"*).
9. **Figure 2 (`plot_acc_time.pdf`) Model Conflation & Unreported Sources:**
   * Vector calibration reveals Figure 2 conflates `DiffTime†` (Uncond) and `SSSD` (Trend/Imputation) into `"SSSD (DiffTime)"`, plots `TimeBridge-GP` (`0.051`) under the label `"TimeBridge"`, omits the `× 1e-3` scale on Imputation MSE (MuJoCo only), and plots ETTh sampling times (`5.008`, `1.426 ms/example`) taken from a **commented-out table** (`tab:comp`, `main.tex` L1022–1037) plus an unreported `25.80 ms/example` bar for SSSD.
10. **RBF Kernel Bandwidth $\gamma$ Dropped Silently Between Section 4.1 & Appendix B.3:**
    * Section 4.1 (`main.tex` L484) defines $\mathcal{K}(i, j) = \eta \exp(-\gamma |i - j|^2)$, yet Appendix B.3 Eq. (28) (`main.tex` L1284) sets $\gamma = 1$ without explanation, and Table 14 never lists $\gamma$ (while commented lines `main.tex` L1194–1195 reveal an earlier abandoned `Bandwidth selection {'G', 'RT'}` hyperparameter!).
11. **Zero Split Specifications, Zero Random Seeds & Broken Baseline URL:**
    * Nowhere in the 12-page paper are train/test split ratios, chronological vs random split policies, or random seeds reported.
    * Appendix B.1 (`main.tex` L1207) cites `https://github.com/SSSD/sssd` for SSSD (non-canonical URL; official repo is `AI4HealthUOL/SSSD`).
12. **Minor Editorial / Formatting Defects:**
    * Table 6 `ETTh 50%` omits underlines on 2nd-best `TimeBridge` (`0.226±0.010`, `0.248±0.002`).
    * Table 2 (`tab:main`) writes `MuJoCo`, whereas Tables 5, 16, and Figure 4b write `Mujoco`; Table 9 writes `Stock` vs `Stocks`.
    * Appendix B.3 (`main.tex` L1300) prints plural `"in Algorithms 1"`; Table 15 header prints `"Datatset link"`; `main.tex` L380 writes `"signal-to-ratio (SNR)"` (missing `"noise"`).

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, License, File Tree, AST Check & Dependencies

| Attribute | Verified Value (`JinseongP/TimeBridge`) |
| :--- | :--- |
| **GitHub URL** | `https://github.com/JinseongP/TimeBridge` (`git remote -v`) |
| **Branch** | `main` (`origin/main`) |
| **Verified Commit SHA (`HEAD`)** | `023a0aa9f6dbd24f66bd84eb8983bb78affd4e27` (`2026-02-06 15:39:01 +0900`, author `Seungyun`, `"v1.1"`) |
| **License** | **MIT License** (`LICENSE:1–21`, `Copyright (c) 2025 Jinseong Park`) |
| **Static AST Check (`python3 -B`)** | **32 / 32 `.py` files pass `ast.parse`, 0 syntax errors** |
| **Custom C++/CUDA Extensions** | **None** (`0` `.cu`/`.cpp`/`.c`/`.pyx`/`setup.py`/`torch.ops` files; pure PyTorch + NumPy + SciPy + `numba` JIT at `engine/solver.py:339–341`) |

* **Complete Repository File Tree (32 `.py`, 8 `.yaml`, 4 `.ipynb`, 0 datasets):**
  * **Root:** `main.py`, `requirements.txt`, `LICENSE`, `README.md`, `.gitignore`.
  * **`Config/` (8 YAMLs):** `energy.yaml`, `etth.yaml`, `fmri.yaml`, `mujoco.yaml`, `mujoco_sssd.yaml` (**incomplete — missing `dataloader:` section**), `sines.yaml`, `stock.yaml`, `stocks.yaml` (duplicate of `stock.yaml` with `name: stock`).
  * **`Data/`:** `build_dataloader.py` (**zero datasets committed**).
  * **`Models/bridge_diffusion/` (7 files):** `bridge_karras_diffusion.py` (TimeBridge `KarrasDenoiserTS` + `Diffusion_TS`), `karras_diffusion.py` (DDBM VP/VE bridge + `sample_heun`), `model_utils.py` (`butter_lowpass_filter`, `poly_approx`, `gp`), `transformer.py` (Diffusion-TS backbone + `--cond_embedding` split `Conv_MLP`), `resample.py` (`RealUniformSampler`), `nn.py`, `img_transformations.py` (post-paper ImagenTime delay/STFT module).
  * **`Models/interpretable_diffusion/` (3 files):** Vendored Diffusion-TS (`gaussian_diffusion.py`, `model_utils.py`, `transformer.py` — bypassed by `main.py:134`).
  * **`Models/ts2vec/` (5 files):** `ts2vec.py`, `utils.py`, `models/{encoder,dilated_conv,losses}.py`.
  * **`engine/` (3 files):** `solver.py` (Trainer + Numba `_interpolate_numba`), `lr_sch.py`, `logger.py`.
  * **`Utils/` (12 files):** `Data_utils/{real_datasets,sine_dataset,mujoco_dataset}.py`, `conditional_metric.py` (unpublished `perc_error_distance`, `satisfaction_rate`), `context_fid.py`, `cross_correlation.py`, `discriminative_metric.py`, `predictive_metric.py`, `imputation_utils.py`, `io_utils.py`, `masking_utils.py`, `metric_utils.py`.
  * **`run/` (4 executed notebooks):** `01_Unconditional_Generation.ipynb` (all 6 datasets, `TimeBridge-GP`), `02_Conditional_Generation_final.ipynb` (`Energy` & `ETTh` Butterworth trend), `03_Imputation_Energy-final.ipynb` (`Energy` `W=48`), `03_Imputation_Etth-final.ipynb` (`ETTh` `W=48`).
* **Dependencies & Build / Portability Risks (`requirements.txt:1–19`):**
  * Pinned/listed packages: `torch==2.0.1`, `torchvision==0.15.2`, `torchaudio==2.0.2`, `einops==0.6.0`, `ema-pytorch==0.2.1`, `matplotlib==3.6.0`, `seaborn==0.12.2`, `tqdm==4.64.1`, `dm-control==1.0.12`, `dm-env==1.6`, `dm-tree==0.1.8`, `mujoco==2.3.4`, `pyyaml`, `statsmodels`, `gpytorch`, `numba`, `numpy==1.24.3`, `tensorflow-cpu==2.13.1`, `typing-extensions==4.5.0`.
  * **Missing Dependencies & Portability Hazards:**
    1. **`scikit-learn` is completely omitted from `requirements.txt`** (and not a transitive dependency of listed packages), yet `main.py:6`, `Utils/Data_utils/real_datasets.py:7`, `Utils/discriminative_metric.py:25`, `Utils/predictive_metric.py:24`, and `Models/bridge_diffusion/model_utils.py:13` hard-import `sklearn`. `pandas` and `scipy` are also omitted (relying on transitive installs from `statsmodels`/`seaborn`).
    2. **Hardcoded CUDA requirements:** `main.py:176` calls `.cuda()` unconditionally (`model = instantiate_from_config(config['model']).cuda()`) and `Utils/context_fid.py:25` hardcodes `device=0` (GPU 0), crashing on CPU/MPS without patching.
    3. **Deprecated APIs:** `Models/ts2vec/utils.py:62` retains `dtype=np.bool` (dead code in `data_dropout`, fails under repo's own `numpy==1.24.3` if called); `Utils/metric_utils.py:165–166` retains `sns.distplot` (removed in Seaborn `≥ 0.14`); `Models/bridge_diffusion/resample.py:147` uses `dtype=np.int` (removed in NumPy `≥ 1.24`).
    4. **Hardware:** Trained on 4× RTX 4090 GPUs per paper (each notebook runs single-GPU via `CUDA_VISIBLE_DEVICES`); zero multi-GPU DDP code is wired in `main.py` (`--gpu` disables DDP per help text, `main.py:41–43`).

---

### 2.2 Data Acquisition, Loaders, Splits & Leakage Audit (All Paper Tasks + Missing Suites)

* **External Data Hosting (`README.md:10`):** Zero raw CSV/MAT datasets or automated downloaders are committed; `Stocks`, `ETTh1`, `Energy`, and `fMRI` point to the identical external Google Drive archive (`dataset.zip`) inherited from Diffusion-TS (`README.md:6, 10`).
* **Zero CMAPSS or Mixed-Type Code:** Full-repo grep confirms `0` matches for `cmapss`, `tabular`, or `categorical`.
* **Per-Experiment Forensic Verification:**
  1. **Unconditional `W = 24` (`Config/{sines,mujoco,etth,stock,energy,fmri}.yaml`, `run/01_Unconditional_Generation.ipynb`):**
     * **Split & Normalization:** Real datasets set `proportion: 1.0` (`NO_HOLDOUT_POPULATION`), stride-1 overlapping windows (`real_datasets.py:62–68`), global `MinMaxScaler` mapped to `[-1, 1]` for training and unnormalized to `[0, 1]` for evaluation (`main.py:257–259`). `Sines` (`sine_dataset.py:70–114`) and `MuJoCo` (`mujoco_dataset.py:60–91`) simulate `10,000` trajectories with `seed=123` (test YAMLs reuse `seed: 123`, duplicating training trajectories `0..999`!).
     * **Inherited Upstream Data Bugs:** `fMRIDataset` (`real_datasets.py:171–186`) slices stride-1 windows across 50 concatenated 200-step subjects (**1,127 corrupted cross-subject seam windows**); `Energy` retains `rv1 == rv2` at `dim - 1`; `Stocks` retains `Close == Adj_Close`.
     * **Duplicate `stock.yaml` vs `stocks.yaml` Collision Bug:** Both set `name: stock` (`stocks.yaml:46`), causing `--data stocks --eval` to crash with `FileNotFoundError` at `main.py:274` (`samples/stocks_norm_truth_24_train.npy` vs saved `stock_norm_truth_24_train.npy`).
     * **Executed Notebook vs Paper Table 2 & Hidden Predictive Scores (`run/01_Unconditional_Generation.ipynb` Cells 5–10):** Running exact Table 14 `TimeBridge-GP` settings yields systematically worse `Context-FID` on `Energy` (`0.090±.009` vs Paper `0.064±.007`, **+41%**) and `ETTh` (`0.084±.009` vs `0.067±.007`, **+25%**), plus slightly worse `Sines` (`0.008` vs `0.006`) and `Stocks` (`0.057` vs `0.054`), while matching closely on `MuJoCo` (`0.016` vs `0.016`) and `fMRI` (`0.097` vs `0.096`). Crucially, Cells 5–10 print the **Predictive Score omitted from Paper Table 2**: `Sines 0.093±.000`, `MuJoCo 0.009±.001`, `ETTh 0.121±.006`, `Stocks 0.038±.000`, `Energy 0.251±.000`, `fMRI 0.100±.000` — **trailing Diffusion-TS Table 1 (`0.093`, `0.007`, `0.119`, `0.036`, `0.250`, `0.099`) on 5 of 6 datasets!**
     * **Plain `TimeBridge` (`--prior mean`):** Supported in `engine/solver.py:142–145` and `bridge_karras_diffusion.py:689–695`, though no notebook cell runs `--prior mean`.
  2. **Trend-Conditioned Synthesis (`run/02_Conditional_Generation_final.ipynb`, Table 4):**
     * **Zero Holdout & In-Sample Memorized Trend Sampling:** Notebook sets `SAMPLE = 0`, `MODE = "generation"`, `--proportion` defaults to **`1.0`**, and `--cond_embedding` is enabled (`Cell 1, Cell 4`). At sampling time (`bridge_karras_diffusion.py:706–709`), `sample_prior` draws random indices directly from `self.saved_prior` (the trends computed on the **100% training windows**) and `main.py:274` evaluates against `*_norm_truth_24_train.npy` (identical training set!).
     * **Undocumented Trend Extraction (`Models/bridge_diffusion/model_utils.py:17–60`, `engine/solver.py:147–154`):** `trend` = 4th-order Butterworth lowpass (`order=4`, `filter_period=7`, `Wn = 2/7 ≈ 0.2857`, `scipy.signal.filtfilt`, clipped to `[-1, 1]`); `trend-poly` = channel-wise `np.polyfit(..., degree=3)`; `trend-linear` = `degree=1`.
     * **Executed Notebook vs Paper Table 4:** Notebook only runs `PRIOR = 'trend'` (Butterworth) with `sigma_data = 0.05` on Energy (NOT `0.025` as Paper Table 16 footnote `†` claims!). Executed `Energy Butterworth` prints `C-FID = 0.00246`, `Corr = 0.4872`, **`Disc = 0.03038 ± 0.01205`** (**8.2× worse** than Paper Table 4's `0.0037 ± 0.0035`!); `ETTh Butterworth` matches closely (`C-FID 0.00216` vs `0.0023`, `Corr 0.02365` vs `0.0237`, `Disc 0.00198` vs `0.0021`).
  3. **Imputation `W = 48` on ETTh & Energy (`run/03_Imputation_{Energy,Etth}-final.ipynb`, Tables 6 & 11):**
     * **CATASTROPHIC RANDOM STRIDE-1 WINDOW SPLIT LEAKAGE (`Utils/Data_utils/real_datasets.py:62–70, 110–126`):** Unlike Diffusion-TS's later commit (which switched `divide()` to sequential `np.arange(size)`), TimeBridge's `real_datasets.py:117` **actively executes `id_rdm = np.random.permutation(size)`** AFTER slicing stride-1 overlapping `W = 48` windows (`lines 64–67`)! At `proportion = 0.9`, **`99%` of test windows share `47 / 48` (`97.9%`) of their exact ground-truth timesteps with adjacent training windows**, leaking masked target values verbatim into training targets!
     * **Global `MinMaxScaler` Leakage (`real_datasets.py:136–137`):** `MinMaxScaler().fit(data)` runs on 100% of rows prior to `divide()`.
     * **UNDISCLOSED `d_model = 192` CAPACITY INFLATION (3.9×–8.7× Params!):** Both `03_Imputation_Energy-final.ipynb` Cell 1 and `03_Imputation_Etth-final.ipynb` Cell 2 pass `OPTS = "... model.params.d_model {4*LENGTH}"` (`4 * 48 = 192`), inflating ETTh from `353.5K` (`d_model=64`) to **`3,086,731` (`2.94M`, 8.7× Diffusion-TS)** and Energy from `1.14M` (`d_model=96`) to **`4,433,536` (`4.23M`, 3.9× Diffusion-TS)** — completely undisclosed in Paper Tables 14 & 16!
     * **Static Training Masks & `batch_size = 256`:** `engine/solver.py:66–94` precomputes `self.saved_prior` ONCE on a single fixed mask per training window (never resampled per epoch); `Data/build_dataloader.py:26` trains with `batch_size = config['dataloader']['sample_size'] = 256` (not `64/128`); and `main.py:147–148` overrides `--proportion` ONLY on `train_dataset`, leaving `test_dataset` hardcoded at `0.9` in YAML.
     * **Broken Cell 4 in `03_Imputation_Etth-final.ipynb`:** Loop `for MISSING in [0,25, 0.5, 0.75]:` contains comma typo `0,25` (instead of `0.25`), **crashing** on `MISSING = 0` (`ValueError: Found array with 0 sample(s)`) and running `MISSING = 25` (`0.544 MSE`)! Executed Cell 2/3 Energy outputs (`15.21`, `28.90`, `59.32`; `TimeBridge-75%`: `11.40`, `21.80`) and ETTh outputs (`0.170`, `0.178`, `0.627`; `TimeBridge-75%`: `0.197` at 50%) also differ by 5%–20% from Paper Table 6 (`17.06`, `30.64`, `63.84`, `12.03`, `23.07`; `0.159`, `0.226`, `0.661`, `0.199`).
     * **Numba Interpolation Prior (`engine/solver.py:341–426`):** Implements `impt-linear` (`prior_mode=0`, constant nearest boundary clamping) and `impt-quadratic` (`prior_mode=1`, 3-point Lagrange interpolation). Edge bug (`line 350`): if `< 2` points are observed in a channel, skips interpolation, leaving missing values at `0.0` (midpoint in `[-1, 1]`).
  4. **Completely Missing / Unimplemented Experiments in Repo:**
     * **`MuJoCo W = 100` Imputation (Table 5):** `Config/mujoco_sssd.yaml` (`lines 1–40`) contains **no `dataloader:` block** (crashes with `KeyError: 'dataloader'` in `main.py:147`), and zero NRTSI `mujoco_{train,test}.npy` loader or notebook exists!
     * **Long-Horizon `W = 64, 192, 360` (Tables 3 & 10):** Zero dedicated YAMLs or notebooks (must be invoked manually via `opts` overrides).
     * **Wasserstein Distance (Table 8), Extreme Top-`k%` Variance (Table 9), Compute Profiling (Table 12 / Fig. 2):** **Zero** scripts or functions exist anywhere in the repo.
     * **Baseline Reimplementations (`Diffusion-TS`, `SSSD`, etc.):** Zero `SSSD` code; although `Models/interpretable_diffusion/` is vendored, `main.py:134` unconditionally overwrites `config['model']['target'] = 'Models.bridge_diffusion.bridge_karras_diffusion.Diffusion_TS'`, preventing running Diffusion-TS from `main.py` without editing code.

---

### 2.3 Model Architecture, Bridge Formulation, Priors, Optimizer & Parameter Verification

* **Exact Analytical Parameter Counts vs Executed Notebook Logs (`get_model_parameters_info`, `Utils/io_utils.py:87–130`):**
  * Exact analytical counts from `Models/bridge_diffusion/transformer.py` match every notebook log (using binary `K = 1024`, `M = 1,048,576` per `io_utils.py:105–106`) to **100% precision** (`cond=True` preserves exact count by splitting `n_embd` into two `n_embd // 2` `Conv_MLP` projections at `transformer.py:401–403`):

| Configuration | `W`, `d`, `enc/dec`, `d_model`, `ks` | Exact Trainable Params | Binary Logged (`io_utils.py`) | Executed Notebook Log | Notes vs Paper |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Sines W=24`** (`sines.yaml`) | `24, 5, 1/2, 64, 1` | **235,249** | `229.74K` | `229.74K` (`01_Uncond` Cell 9) | Matches Diffusion-TS shipped code |
| **`Stocks W=24`** (`stock.yaml`) | `24, 6, 2/2, 64, 1` | **294,390** | `287.49K` | `287.49K` (`01_Uncond` Cell 10) | Matches Diffusion-TS shipped code |
| **`ETTh W=24`** (`etth.yaml`) | `24, 7, 3/2, 64, 1` | **353,531** | `345.25K` | `345.25K` (`01_Uncond` Cell 6, `02_Cond` Cell 4) | Same for `cond=False` & `cond=True` |
| **`MuJoCo W=24`** (`mujoco.yaml`) | `24, 14, 3/2, 64, 1` | **360,286** | `351.84K` | `351.84K` (`01_Uncond` Cell 8) | Matches Diffusion-TS shipped code |
| **`Energy W=24`** (`energy.yaml`) | `24, 28, 4/3, 96, 1` | **1,139,752** | `1.09M` | `1.09M` (`01_Uncond` Cell 5, `02_Cond` Cell 4) | Same for `cond=False` & `cond=True` |
| **`fMRI W=24`** (`fmri.yaml`) | `24, 50, 4/4, 96, 5` | **1,406,098** | `1.34M` | `1.34M` (`01_Uncond` Cell 7) | Matches Diffusion-TS shipped code |
| **`MuJoCo W=100`** (`mujoco_sssd.yaml`) | `100, 14, 3/3, 64, 1` | **517,234** | `505.11K` | *(no notebook)* | Missing `dataloader` in YAML |
| **`ETTh W=48` Imput.** (`03_Imput_Etth`) | `48, 7, 3/2, 192, 1` | **3,086,731** | `2.94M` | `2.94M` (`03_Imput_Etth` Cell 3–4) | **8.7× undisclosed `d_model=192` inflation!** |
| **`Energy W=48` Imput.** (`03_Imput_Energy`) | `48, 28, 4/3, 192, 1` | **4,433,536** | `4.23M` | `4.23M` (`03_Imput_Energy` Cell 2–3) | **3.9× undisclosed `d_model=192` inflation!** |

* **Five Major Model / Prior / Sampler Code Divergences from Paper Equations:**
  1. **GP Prior Formula Mismatch (`Models/bridge_diffusion/model_utils.py:63–86`):** Instead of Paper Eq. (28) ($\boldsymbol{\Sigma}_{i,j} = \mathrm{diag}(\boldsymbol{\sigma}^2)_{i,j} + \eta \exp(-|i-j|^2)$), `gp()` computes **`stds = x.float().std(dim=0)`** (standard deviation $\sigma$, NOT variance $\sigma^2$!) and adds **`torch.diag(stds[:, i])`** onto the covariance matrix, AND sets RBF lengthscale $l = \mathrm{std}(\text{entire flattened dataset})$ (`kernel = exp(-distances^2 / (2 * l^2))`, NOT $\gamma = 1$)! The `bw='GAUSSIAN'` CLI argument is never used.
  2. **Endpoint $\mathbf{x}_T$ Ignored by $D_\theta$ Unless `--cond_embedding` Is Passed (`transformer.py:400–435`):** In unconditional `TimeBridge` / `TimeBridge-GP` AND imputation (`01_Uncond`, `03_Imput_*`), `--cond_embedding` is `False`, so `Transformer.forward` **ignores `cond=xT` entirely** (`D_\theta(\mathbf{x}_t, t)` only, contradicting Paper Eq. 16's $D_\theta(\mathbf{x}_t, t, \mathbf{x}_T)$).
  3. **L1 Loss + Bridge-Karras Weighting + Unrescaled `sigmas` (`bridge_karras_diffusion.py:33, 67–68, 105–122, 149–159, 212`):** Uses **`loss_type = 'l1'` (`F.l1_loss`)** on time + FFT (`ff_weight = sqrt(seq_length)/5`) weighted by `bridge_karras` weights (`karras_diffusion.py:84–102`), NOT L2 MSE as Paper Eq. (17) states. In `D_matching` (`line 150`), passes raw continuous `sigmas ∈ [1e-4, 1.0]` directly into `SinusoidalPosEmb` without `rescaled_t`.
  4. **Point-Preserving Sampler Implementation vs Paper Algorithm 1 (`karras_diffusion.py:305, 350, 364–431`; `bridge_karras_diffusion.py:883–959`):**
     * **Confirms Stage 1 Anomalies #2 & #3:** `get_d_vp` (`line 305`) has the correct minus sign on `grad_logq`; `vp_snr_sqrt_reciprocal` (`line 350`) has the missing `** 0.5`; Euler churn (`line 376`) uses `(dt).abs() ** 0.5`.
     * **Differs from Algorithm 1:** Does **NOT** mask drift `d` or noise `ε` inside Euler or Heun substeps; instead integrates all coordinates unmasked and overwrites **`x[partial_mask] = x_T[partial_mask]`** only at the end of each outer step (`lines 427–428`), meaning intermediate Heun evaluations see drifted observed entries. Exact NFE = **`119`** (`40` steps × 3 - 1) is verified across all notebook logs.
  5. **Optimizer, Warmup LR 10× Paper Typo, EMA & Hardcoded Save (`Config/*.yaml:21–40`; `main.py:163–169`; `engine/solver.py:44–49, 248–263`):**
     * Confirms **Stage 1 Anomaly #4**: ALL 8 YAMLs set `base_lr: 1.0e-5`, `warmup_lr: 8.0e-4` (**`0.0008`**, proving Table 14's `0.008` is a 10× typo!).
     * Inherits Diffusion-TS's undisclosed `EMA(decay=0.995, update_interval=10)`, `gradient_accumulate_every: 2`, `clip_grad_norm_(1.0)`, and `ReduceLROnPlateauWithWarmup` stepped on noisy training loss.
     * `engine/solver.py:262`: hardcoded `if self.milestone == 10:` discards checkpoints `1..9`.
  6. **Unpublished / Broken Post-Paper Code (`bridge_karras_diffusion.py:198, 379–630`, `img_transformations.py`):** Defaults `use_img_transform=True` in `Diffusion_TS.__init__` (overridden to `False` by `main.py:98, 150`), imports ImagenTime's delay/STFT module, defines `_inverse_img_transform` twice (`lines 453, 487`), and crashes with `NameError: name 'spec' is not defined` at `line 407` if STFT is enabled.

---

### 2.4 Evaluation Code Forensic Audit

* **Silent Zero-Out Bug Without `"BEST"` in `--name` (`main.py:296–312`):** Unless `"BEST"` appears as a literal substring of `args.name` or `args.config_suffix`, `main.py --eval` **skips Discriminative & Predictive scoring entirely and logs `0.000`** to `result.csv`!
* **Single Bank × 5 Metric Repeats + 95% Student-t CI Mislabeled as Interval/SD (`main.py:255–261, 281–320`; `Utils/metric_utils.py:13–19`):**
  * Unconditional & trend evaluation generates **1 single synthetic `.npy` bank** (`for i in range(args.iteration):` is commented out at `main.py:255`), then loops 5 stochastic evaluator passes and prints `display_scores` = **95% Student-t CI half-width (`df=4`, `1.2417×SD`)**!
  * Imputation (`main.py:201–237`) loops 5 stochastic sampling draws from **1 trained checkpoint** and computes **`mean_squared_error` & `mean_absolute_error` in unnormalized raw physical space** (`lines 216–226`, **confirming Stage 1 Anomaly #6** that Table 6 is raw-scale while Fig. 6 plots `[0, 1]`).
* **Inherited Diffusion-TS Evaluator Flaws:**
  * `Utils/discriminative_metric.py:71, 76, 102, 157` & `Utils/predictive_metric.py:48, 54, 76, 107`: **1-layer** TF1 `GRUCell` (`hidden_dim = int(dim/2)`), last-channel-only predictor (`rv2` noise trap on Energy), `extract_time(ori_data)` bug, and `len(y_pred_fake_curr)` bug.
  * `Utils/context_fid.py:24–34`: Refits a fresh **TS2Vec from scratch** on every single call with hardcoded `device=0` (not an external frozen pretrained encoder).
  * `Utils/cross_correlation.py:8–58`: Lower-triangular (including diagonal!) lag-0 correlation error divided by hardcoded `10.` on unseeded random subsamples of size `N / 5` (`main.py:278, 289–290`).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2408.06672v3`) | Stage 2 (Verified Repo Reality, `023a0aa9`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Imputation Split Leakage & Hidden `d_model=192` Inflation** | Sec. 6.4 & Table 6 report `W=48` ETTh & Energy imputation with zero split specification and Table 14/16 `d_model = 64 / 96`. | `Utils/Data_utils/real_datasets.py:62–70, 117` slices stride-1 `W=48` windows FIRST then randomly splits 90/10 via **`np.random.permutation(size)`** (**99% of test windows share `47/48 = 97.9%` of exact timesteps with train windows!**) + global `MinMaxScaler` (`lines 136–137`). Both `run/03_Imputation_{Energy,Etth}-final.ipynb` override `d_model = 192` (**`2.94M` = 8.7× params on ETTh; `4.23M` = 3.9× params on Energy!**); `03_Imputation_Etth-final.ipynb` Cell 4 crashes on typo `[0,25, 0.5, 0.75]`. | **CRITICAL (Leakage + Unfair Capacity)** — Published Table 6 imputation gains are severely inflated by 97.9% train/test overlap and 4×–9× undisclosed model size. |
| **Trend-Conditioned Zero Holdout & Score Gap** | Sec. 6.3 & Table 4 evaluate `Linear`, `Polynomial`, `Butterworth` trends on ETTh & Energy (`sigma_data=0.025†` for Energy Butterworth). | `run/02_Conditional_Generation_final.ipynb` uses `proportion=1.0` (**zero test split**), samples trends from memorized training `self.saved_prior` (`bridge_karras_diffusion.py:706–709`), scores vs `*_train.npy`, uses `sigma_data=0.05` (not `0.025`), and logs Energy Butterworth Discriminative `0.0304` (**8.2× worse** than Table 4 `0.0037`). | **CRITICAL (In-Sample Eval)** — Trend task evaluates reconstruction of training trends with no out-of-sample split. |
| **GP Prior Formula Mismatch** | Sec. 4.1 & App. B.3 Eq. (28): $\boldsymbol{\Sigma}_{i,j} = \mathrm{diag}(\boldsymbol{\sigma}^2)_{i,j} + \eta \exp(-|i-j|^2)$. | `Models/bridge_diffusion/model_utils.py:66–84` adds **standard deviation `stds` ($\sigma$, not $\sigma^2$)** to covariance diagonal and divides squared distance by `2 * l^2` where `l = std(entire dataset)` (ignoring `bw='GAUSSIAN'`). | **HIGH** — Implemented `TimeBridge-GP` prior covariance differs materially from Eq. (28). |
| **Loss, `x_T` Conditioning, Warmup LR & Sampler Pseudocode** | Eq. (16)–(17): $D_\theta(\mathbf{x}_t, t, \mathbf{x}_T)$, L2 time+FFT loss; Table 14 `Warmup LR = 0.008`; Eq. (11)/(30) & Alg. 1 have sign/sqrt/mask bugs; Alg. 1 masks every substep. | `bridge_karras_diffusion.py:33, 67–68, 150`: **`L1` loss** + `ff_weight = sqrt(W)/5` + `bridge_karras` weights; raw `sigmas` to `SinusoidalPosEmb`; `transformer.py:430–435` **ignores `x_T`** unless `--cond_embedding` is set; YAMLs set `warmup_lr: 8.0e-4` (**10× typo in Table 14**); `karras_diffusion.py:305, 350, 376, 427–428` fixes Eq. (11)/(30) & Alg. 1 math bugs, but runs unmasked Euler+Heun and clamps `x[partial_mask] = x_T[partial_mask]` only at step end. Undisclosed `EMA(0.995)`, `grad_accum=2`, `ReduceLROnPlateauWithWarmup`. | **HIGH** — Bridge training & sampling run cleanly once patched, but equations and Table 14 diverge substantially from shipped code. |
| **Omitted Predictive Score & Notebook vs Table 2 Gaps** | Table 2 omits Predictive Score entirely and reports `Energy C-FID 0.064`, `ETTh C-FID 0.067`. | `run/01_Unconditional_Generation.ipynb` Cells 5–10 print worse `Energy C-FID 0.090` (+41%) & `ETTh C-FID 0.084` (+25%), AND reveal **Predictive Scores (`0.093, 0.009, 0.121, 0.038, 0.251, 0.100`) losing to Diffusion-TS on 5/6 datasets**. | **HIGH (Reporting Bias)** — Explains silent omission of Predictive Score from compiled paper. |
| **Missing Suites & Code/Evaluator Bugs** | Claims MuJoCo `W=100` (Table 5), `W=64/192/360` (Tables 3, 10), Wasserstein (Table 8), Extreme (Table 9), Compute (Table 12), SSSD/Diffusion-TS comparisons; "5 runs". | `Config/mujoco_sssd.yaml` lacks `dataloader:` (`KeyError`); **zero** scripts for Tables 5, 8, 9, 12 or baselines (`main.py:134` even blocks running vendored Diffusion-TS); `main.py:296` silently writes `0.000` for Disc/Pred unless `"BEST"` is in `--name`; `stocks.yaml:46` crashes `--eval`; `solver.py:262` saves only milestone 10; `requirements.txt` omits `scikit-learn`/`pandas`/`scipy`; `main.py:176` & `context_fid.py:25` hardcode CUDA; `display_scores` prints 95% t-CI (`df=4`) on 1 generator bank; `fMRI` has 1,127 cross-subject seam windows; `sines/mujoco.yaml` duplicate `seed=123`. | **CRITICAL** — Directly governs which experiments are reproducible vs `BLACK_BOX_AVOID`. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Exact Shared Pipeline Overlap (`P01_uncond_ts_w24`, `P03_reference_cohorts`) & Pipeline Decision

* **Primary Exact Overlap — Shared Pipeline `P01_uncond_ts_w24` (NO New Pipeline Warranted):**
  * `TimeBridge` and `TimeBridge-GP` evaluate the **exact 6 core continuous datasets (`Sines`, `MuJoCo`, `ETTh1`, `Stocks`, `Energy`, `fMRI`) at `W = 24`** (plus long-horizon `W = 64`) on the **exact Diffusion-TS codebase and `NO_HOLDOUT_POPULATION` unconditional regime** (`proportion = 1.0`, stride-1 windows, `[0, 1]` evaluation).
  * Therefore, `TimeBridge` (`--prior mean`) and `TimeBridge-GP` (`--prior gp`) plug directly into **`P01_uncond_ts_w24`** (already listed under `category_d_companions` in `P01/spec.yaml:249–250`), enabling a **single DISB run** per dataset to benchmark head-to-head against TimeBridge alongside all 9 Category C models (`Diffusion-TS`, `FlowTS`, `PaD-TS`, `ImagenTime`, `Irregular_ImagenTime`, `TimeGAN`, `TimeVAE`, `KoVAE`, `TimeAutoDiff_core`) on both `legacy_p01` and `clean_chronological` tracks!
  * **No new standalone pipeline is needed** for TimeBridge's trend or leaked imputation tasks (`Table 4` has zero holdout and `Table 6` is invalidated by 97.9% stride-1 overlap leakage + 4×–9× undisclosed capacity inflation); any conditional imputation comparison belongs cleanly under Paper 4's leak-free conditional companion to `P01_clean` (strict chronological raw-row holdout prior to windowing, matched `d_model`).
* **Secondary Companion Overlap — `P03_reference_cohorts` (CMAPSS Continuous-Only):**
  * Neither `arXiv:2408.06672v3` nor `JinseongP/TimeBridge` includes CMAPSS or any mixed-type sequential tabular dataset, and TimeBridge has **zero native support** for categorical features (`op_regime`), static parent attributes (`engine_cluster`), or variable-length trajectories (`L ≤ 362`).
  * However, because `Models/bridge_diffusion/` is clean MIT-licensed pure PyTorch, TimeBridge can be wrapped as a **continuous-only fixed-length/padded companion baseline on CMAPSS's 6 continuous sensors** (`s_2, s_3, s_4, s_7, s_11, s_12` per `P03_reference_cohorts/spec.yaml:21, 24`) — explicitly documenting that TimeBridge drops categorical `op_regime` & static `engine_cluster` and pads/truncates to fixed `W`, directly contrasting with **DISB**, which jointly generates continuous + categorical + parent-conditioned variable-length trajectories via `WindowAxial` + active mask `m`!

### 4.2 Q2: Mandatory Upstream Fixes for Fair Head-to-Head Evaluation with DISB

To compare **DISB (Direct–Inverse Schrödinger Bridge)** fairly against TimeBridge on `P01_uncond_ts_w24` (`legacy_p01` + `clean_chronological`) and `P03_reference_cohorts` (CMAPSS continuous-only), the benchmark harness must:
1. **Fix `P01_clean` Split, Scaler, Deduplication & Subject Seams:** Use `P01_uncond_ts_w24/prepare_data.py` (`clean_chronological` track: 80/20 contiguous raw-row chronological block holdout with zero window overlap, train-only `MinMaxScaler`, drop `Stocks Adj_Close` & `Energy rv1/rv2`, 40/10 disjoint subject holdout with 0 cross-subject seams on `fMRI`, disjoint seeds on `Sines`/`MuJoCo`).
2. **Eliminate TimeBridge's Imputation Leakage & Capacity Inflation (`real_datasets.py:117`, `03_Imput_*.ipynb`):** Never use `real_datasets.py:117`'s `np.random.permutation` over overlapping stride-1 windows; always split raw rows chronologically BEFORE windowing and match `d_model` (never secretly inflate to `192`).
3. **Eliminate Evaluator & Runner Bugs:** Bypass `main.py`'s `"BEST"` zero-out trap (`main.py:296`), `stocks.yaml` filename crash, `display_scores` 95% t-CI on 1 bank (`metric_utils.py:14`), hardcoded `.cuda()`/`device=0`, and missing `scikit-learn`; evaluate exported `.npy` synthetic banks from **≥3 independent generator seeds** through `P01/evaluate.py` (which also scores all-channel Predictive MAE — restoring the metric TimeBridge omitted!).
4. **Log Exact GP Prior Variant:** Explicitly record that official `TimeBridge-GP` (`model_utils.py:63–86`) adds `std` ($\sigma$) with global-$l$ RBF kernel rather than Paper Eq. (28)'s $\sigma^2$ + $\gamma=1$.

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (Head-to-Head vs. TimeBridge)

| Pipeline & Dataset | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Continuous Codec & Blockwise Recoupling Grouping | Conditioning Mode (vs. TimeBridge) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P01_uncond_ts_w24` (`legacy_p01`): `Sines`, `Stocks`, `ETTh1`, `MuJoCo`, `Energy`, `fMRI`** | `NO_HOLDOUT_POPULATION` (`proportion=1.0`, stride-1 ascending windows; harmonized `3,685` Stocks, `17,420` ETTh1, `19,735` Energy) | `W = 24` (+ `W = 64` long track); $m \equiv \mathbf{1}^W$ | `p = 0`; `q = d` continuous (`5, 6, 7, 14, 28, 50`); `D` = normalized step position $\tau \in [0, 1]$ | Matched `[0, 1]` MinMax affine codec (internal `[-1, 1]` bridge space, round-trip `< 1e-5`); single joint block (`Sines`, `ETTh1`, `Stocks`, `MuJoCo`) or subsystem/ROI blocks (`Energy`, `fMRI`). | **Unconditional** `WindowAxial` Direct–Inverse Schrödinger Bridge (`1` DISB run benchmarks vs `TimeBridge`, `TimeBridge-GP`, & all 9 Cat. C models). |
| **`P01_uncond_ts_w24` (`clean_chronological`): `Stocks`, `ETTh1`, `Energy`, `fMRI`, `Sines`, `MuJoCo`** | 80/20 contiguous chronological raw-row holdout (`Stocks`/`ETTh1`/`Energy`), 40/10 disjoint subject holdout (`fMRI`, 0 seams), 80/20 disjoint episodes (`Sines`/`MuJoCo`) | `W = 24` (+ `W ∈ {64, 192, 360}` where supported); $m \equiv \mathbf{1}^W$ | `p = 0`; deduplicated `q`: `Stocks 5`, `ETTh1 7`, `Energy 26`, `fMRI 50`, `Sines 5`, `MuJoCo 14`; `D` = step $\tau \in [0, 1]$ | **Train-only** invertible MinMax/quantile continuous codec; evaluated in physical & `[0, 1]` space across ≥3 independent generator seeds via `P01/evaluate.py` (incl. all-channel Predictive MAE). | **Unconditional** joint `WindowAxial` DISB vs patched standalone `TimeBridge` / `TimeBridge-GP` (`Models/bridge_diffusion/`). |
| **Clean Conditional Imputation Companion (`ETTh1`, `Energy` `W=48`; `MuJoCo` `W=100`)** | Strict **raw-row chronological 80/20 or 90/10** (`ETTh1`/`Energy`, 0 window overlap, fixing `real_datasets.py:117`); NRTSI 80/20 (`MuJoCo`) | `W = 48 / 100`; $m \equiv \mathbf{1}^W$ (observation mask `obs_m` supplied as conditioning) | `p = 0`; `q = 7 / 26 / 14`; `D` = step $\tau$ + observed mask `obs_m` | Strict **train-only** scaler; matched parameter budget (no `d_model=192` inflation); scored in both physical units and `[0, 1]` across multi-seed draws. | Compare **DISB** (paired conditional bridge & frozen unconditional DISB + Algorithm 11 SMC) directly vs patched `TimeBridge` (`impt-linear`, matched `d_model`). |
| **`P03_reference_cohorts`: `CMAPSS` (Continuous-Only Comparison vs Full Mixed-Type DISB)** | `NO_HOLDOUT_POPULATION` (in-population cohort; downstream MLE/MLD split strictly by `engine_id`) | Variable-length up to `max_W = 362`; DISB uses active mask $m \in \{0,1\}^{362}$ (TimeBridge requires fixed-`W` padding/truncation) | **DISB:** static parent `engine_cluster` + `6` continuous sensors (`s_2, s_3, s_4, s_7, s_11, s_12`) + categorical `op_regime`; **TimeBridge companion:** continuous `6` sensors only (`p=0`, drops `op_regime` & `engine_cluster`) | Train/cohort continuous quantile/MinMax codec + DISB discrete codec for `op_regime`; joint dynamic block conditioned on synthesized parent design `D` (never real parent copy). | **DISB:** full mixed-type parent-conditioned variable-length bridge vs **TimeBridge (continuous-only)**: fixed-window `mean`/`gp` bridge on the 6 continuous sensors alone. |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`TimeBridge, Dataset, Task`) | Verdict | Strict Evidence (`file:line`) & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **`(TimeBridge & TimeBridge-GP, Sines & MuJoCo, W=24 Unconditional — Table 2)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | MIT-licensed pure PyTorch (`32/32` AST pass, `0` custom CUDA ops), self-contained generators (`Utils/Data_utils/{sine,mujoco}_dataset.py`), exact hyperparameters in `run/01_Unconditional_Generation.ipynb` Cells 8–9 with executed outputs (`MuJoCo C-FID 0.016`, `Sines 0.008`, `119 NFE`). Requires documented fixes: (1) install omitted `scikit-learn`/`pandas`/`scipy` (`requirements.txt:1–19`); (2) replace hardcoded `.cuda()` (`main.py:176`) & `device=0` (`context_fid.py:25`) for CPU/MPS; (3) ensure `"BEST"` in `--name` (`main.py:296`) or use `P01/evaluate.py` across ≥3 generator seeds (fixing `display_scores` 95% t-CI); (4) note `gp()` adds $\sigma$ (not $\sigma^2$) with global-$l$ kernel (`model_utils.py:66–84`). |
| **`(TimeBridge & TimeBridge-GP, Stocks / ETTh1 / Energy / fMRI, W=24 Unconditional — Table 2)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Complete training/sampling code (`main.py`, `engine/solver.py`, `Models/bridge_diffusion/*`, `Config/{stock,etth,energy,fmri}.yaml`) and executed notebook (`run/01_Unconditional_Generation.ipynb` Cells 5–7, 10) exist. Requires: (1) fetching public raw datasets directly (not committed; repo points to Google Drive `dataset.zip` at `README.md:10`); (2) using `--data stock` (not `stocks`, which crashes at `main.py:274`); (3) dependency/CUDA/evaluator fixes above; (4) running on canonical `P01_uncond_ts_w24` (`legacy_p01` + `clean_chronological`) to fix `fMRI` 1,127 cross-subject seam windows (`real_datasets.py:183`), `Energy rv1/rv2`, `Stocks Adj_Close`, and report omitted Predictive Score (note executed notebook `Energy/ETTh C-FID` are 25%–41% higher than Table 2). |
| **`(TimeBridge-GP, ETTh1 / Stocks / Energy / fMRI, Long-Horizon W=64, 192, 360 Unconditional — Tables 3 & 10)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Core model dynamically supports arbitrary `seq_length` via CLI `opts` (`main.py:131`, `bridge_karras_diffusion.py:212` auto-scales `ff_weight = sqrt(W)/5`), though zero `W=64/192/360` YAMLs or notebooks ship in the repo and Table 10's tuned `σ_data` values are omitted from text. Runnable cleanly by passing `seq_length`/`window` overrides through `P01_uncond_ts_w24`. |
| **`(TimeBridge, ETTh1 & Energy, W=24 Ablations: VE / F-matching / w/o Fourier — Table 7)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | All three ablation switches are directly implemented and exposed: `--pred_mode ve` (`main.py:65`), `--model_matching F_matching` (`main.py:88`, `bridge_karras_diffusion.py:155–159`), and `model.params.use_ff False` via `opts` (`bridge_karras_diffusion.py:108`). Requires the same dataset fetch + dependency/evaluator fixes as Table 2. |
| **`(TimeBridge, Standalone Core Adapted to P03 CMAPSS Continuous-Only)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(Adapted Companion — Not in Paper)* | Pure-PyTorch MIT-licensed `Models/bridge_diffusion/{bridge_karras_diffusion,karras_diffusion,transformer,model_utils}.py` can be cleanly wrapped onto CMAPSS's 6 continuous sensors (`s_2, s_3, s_4, s_7, s_11, s_12`) with fixed-length padding/truncation for a continuous-only comparison on `P03_reference_cohorts`, explicitly excluding categorical `op_regime` and static `engine_cluster`. |
| **`(TimeBridge, ETTh1 & Energy, Trend-Conditioned Synthesis — Table 4)`** | **`BLACK_BOX_AVOID`** *(In-Sample Training-Trend Eval & 8.2× Energy Discrepancy)* | While `--prior trend|trend-poly|trend-linear --cond_embedding` runs (`run/02_Conditional_Generation_final.ipynb`), the published protocol sets `proportion=1.0` (zero test holdout), samples trends directly from the memorized training `self.saved_prior` (`bridge_karras_diffusion.py:706–709`), scores against `*_train.npy`, uses `sigma_data=0.05` vs Table 16's `0.025†`, and produces Energy Butterworth Discriminative `0.0304` (8.2× worse than Paper Table 4 `0.0037`). Do not reuse published Table 4 numbers; only compare on a new leak-free holdout split. |
| **`(TimeBridge & TimeBridge-75%, ETTh1 & Energy, W=48 Imputation Linear/Quadratic — Tables 6 & 11)`** | **`BLACK_BOX_AVOID`** *(Severe 97.9% Stride-1 Leakage, 4×–9× Undisclosed Capacity Inflation & Reversed Table 11)* | Published Tables 6 & 11 are irreconcilably compromised: (1) `Utils/Data_utils/real_datasets.py:62–70, 117` applies `np.random.permutation(size)` AFTER stride-1 `W=48` windowing so **99% of test windows share 47/48 (97.9%) exact values with training windows**, plus global `MinMaxScaler` leakage (`lines 136–137`); (2) both `run/03_Imputation_{Energy,Etth}-final.ipynb` secretly override `d_model = 192` (`2.94M` = 8.7× params on ETTh, `4.23M` = 3.9× on Energy); (3) `03_Imputation_Etth-final.ipynb` Cell 4 crashes on `[0,25, 0.5, 0.75]`; (4) Paper Table 11 reverses ETTh columns (`0.66, 0.20, 0.15`). Never cite published Table 6/11 scores; if evaluating TimeBridge imputation, re-run only after patching `real_datasets.py` to raw-row chronological holdout and matching `d_model`. |
| **`(TimeBridge, MuJoCo, W=100 Imputation 70/80/90% — Table 5)`** | **`BLACK_BOX_AVOID`** *(Missing Dataloader & Unimplemented Pipeline)* | `Config/mujoco_sssd.yaml` (`lines 1–40`) omits the entire `dataloader:` block (`KeyError` on invocation), and **zero** NRTSI `mujoco_{train,test}.npy` loader, random-mask config, or runner notebook exists in the repository. |
| **`(TimeBridge, Wasserstein / Extreme Top-k% / Compute Profiling — Tables 8, 9, 12 & Fig. 2)`** | **`BLACK_BOX_AVOID`** *(Zero Implementation in Repo)* | Zero scripts or functions exist anywhere in `JinseongP/TimeBridge` for Wasserstein distance (Table 8), extreme top-`20%/50%` variance subsetting (Table 9, whose text also contradicts the table "10/12" vs 12/12), or Table 12 / Figure 2 runtime profiling. |
| **`(External Baselines in Paper Tables 2, 4, 5, 6: Diffusion-TS, SSSD, TimeGAN, TimeVAE, Cot-GAN, Diffwave, DiffTime, CSDI, etc.)`** | **`BLACK_BOX_AVOID`** *(via TimeBridge repo)* | Zero `SSSD` or other baseline code ships in `JinseongP/TimeBridge`; `main.py:134` even overwrites `config['model']['target']` preventing execution of vendored `Models/interpretable_diffusion/` Diffusion-TS. Always run each baseline from its own audited upstream repository on Paper 4's canonical shared pipelines (`P01`, `P03`, etc.). |
