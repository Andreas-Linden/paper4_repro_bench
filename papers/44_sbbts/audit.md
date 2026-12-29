# Paper Audit: SBBTS (`44_sbbts`)

* **Paper ID:** `44_sbbts` (Category D — Newly Discovered 2026 Schrödinger-Bridge Time-Series Paper, Roster #44; direct successor to Roster #31 `31_robust_sbts` and #32 `32_nonparametric_sbts`)
* **Title:** *SBBTS: A Unified Schrödinger–Bass Framework for Synthetic Financial Time Series*
* **arXiv Version Audited:** `arXiv:2604.07159v1` (`cs.LG`, `q-fin.ST`, `stat.ML`; submitted `2026-04-08`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed and verified on disk before GitHub inspection; Stages 2–5 verified against official repo `https://github.com/alexouadi/SBBTS` (`master`, commit `a76cadea519a6b7e2d1d2ee5762f277a619d3dfc`, `2026-05-18`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2604.07159.pdf`, `tex_src/sbbts_paper.tex`, `tex_src/biblioSBB.bib`, `tex_src/00README.json`, `tex_src/figures_sbbts/*.png`, and rendered `pages/*.png`). Stages 2–5 were audited exclusively against a clean clone of `alexouadi/SBBTS` after Stage 1 was sealed and programmatically verified on disk.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved in [`citation.bib`](citation.bib) (key: `alouadi2026sbbts`).
* **Authors:** Alexandre Alouadi, Grégoire Loeper, Célian Marsala, Othmane Mazhar, Huyên Pham.
* **Emails & Affiliations (`sbbts_paper.tex` L301–307, p. 1):**
  * **Alexandre Alouadi** (`alexandre.alouadi@bnpparibas.com`) — BNPP and École Polytechnique *(CIFRE industrial collaboration between BNP-PAR and École Polytechnique)*.
  * **Grégoire Loeper** (`gregoire.loeper@bnpparibas.com`) — BNPP and Monash University.
  * **Célian Marsala** (`celian.marsala@ensae.fr`) — BNPP and ENSAE Paris.
  * **Othmane Mazhar** (`othmane.xx90@gmail.com`) — LPSM, Université Paris Cité and Sorbonne University *(Chair "Futures of Quantitative Finance")*.
  * **Huyên Pham** (`huyen.pham@polytechnique.edu`) — École Polytechnique, CMAP *(Chair "Financial Risks", FiME, EDF–CACIB Chair "Finance and Sustainable Development")*.
* **Venue & Formatting Provenance:**
  * Compiled PDF (`2604.07159.pdf`, **26 pages**, standard `article` 11pt layout, compiled with TeX Live 2025 `pdflatex`) carries the arXiv margin stamp `arXiv:2604.07159v1 [cs.LG] 8 Apr 2026` with **no conference/journal venue header** (preprint only).
  * `arxiv_meta.xml` lists categories `cs.LG` (primary), `q-fin.ST`, and `stat.ML`, with no `arxiv:comment`, `arxiv:doi`, or `arxiv:journal_ref`. Its `<summary>` matches the compiled PDF abstract verbatim except for missing the final code-URL sentence and a missing space (`"SchrödingerBridge"`).
  * **Direct Lineage:** Builds directly on **Nonparametric SBTS** (Hamdouche, Henry-Labordère & Pham, JMLR 2026 — Roster `#32`), **Robust SBTS** (Alouadi, Barreau, Carlier & Pham, ICAIF 2025 — Roster `#31`), **SBB theory** (Henry-Labordère, Loeper, Mazhar, Pham & Touzi, `arXiv:2603.27712`, 2026), and **LightSBB-M** (Alouadi et al., `arXiv:2601.19312`, 2026).
* **Paper-Claimed Code & Data URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Code (Abstract, p. 1, `sbbts_paper.tex` L324–325):** `https://github.com/alexouadi/SBBTS` (no license stated in paper).
  * **Dataset / Baseline URLs:** Zero external download URLs are provided for the S&P 500 dataset (attributed only to citation `Cetingoz & Lehalle, 2025`, `arXiv:2501.03993`), TabICL (`Qu et al., ICML 2025`), or SBTS baseline (`Hamdouche et al., 2026` / `Alouadi et al., 2025`).

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object — Multi-Step Schrödinger–Bass Semimartingale Bridge (Sections 2–4):**
  * **SBBTS (Schrödinger–Bass Bridge for Time Series)** extends the two-marginal Schrödinger–Bridge–Bass (SBB) problem (Henry-Labordère et al., 2026) to continuous-time semimartingales $X_t = X_0 + \int_0^t \alpha_s\,ds + \int_0^t \sigma_s\,dW_s$ on $\Omega = C([0, T], \mathbb{R}^d)$ constrained to match the **full $(n+1)$-step joint distribution** $\mathbb{P} \circ (X_{t_0}, \dots, X_{t_n})^{-1} = \mu \in \mathcal{P}((\mathbb{R}^d)^{n+1})$ on a discrete grid $0 = t_0 < t_1 < \dots < t_n = T$ (Eq. 3.1).
  * **Joint Drift + Volatility Control Objective (Eq. 2.2 / Theorem 3.2):**
    $$\mathrm{SBBTS}(\mu) := \inf_{\mathbb{P} \in \mathcal{P}(\mu)} \mathbb{E}_{\mathbb{P}}\!\left[\frac{1}{2}\int_0^T \big(\|\alpha_t\|^2 + \beta \|\sigma_t - I_d\|^2\big)\,dt\right],$$
    where $\beta > 0$ interpolates between **classical Schrödinger Bridge** ($\beta \to \infty$, forcing fixed volatility $\sigma_t \equiv I_d$, which cannot represent stochastic volatility or state-dependent noise correlation) and **Bass martingale optimal transport** ($\beta \to 0$, forcing drift $\alpha_t \equiv 0$, which ignores temporal predictive drift). *(Note: Eq. 2.2 omits the $\frac{1}{2}$ factor present in Theorem 3.2 Eq. 3.2 and Appendix A.)*
  * **Sequential Conditional Decomposition (Theorem 3.2, p. 6; Proof in Appendix A.2):** Under $\beta \Delta t_i > 1$ ($\Delta t_i = t_{i+1} - t_i$) and Assumption 3.1 (finite second moment and finite KL of each conditional $\mu_{i+1|0:i}(\cdot \mid x_{0:i})$ w.r.t. $\mathcal{N}_{\Delta t_i}$), the joint $(n+1)$-marginal problem decouples via dynamic programming into $n$ sequential two-marginal SBB problems transporting $\delta_{x_i}$ to $\mu_{i+1|0:i}(\cdot \mid x_{0:i})$:
    $$\mathrm{SBBTS}(\mu) = \sum_{i=0}^{n-1} \int V_i(x_{0:i})\,\mu_i(dx_{0:i}), \qquad V_i(x_{0:i}) = \mathrm{SBB}\big(\delta_{x_i}, \mu_{i+1|0:i}(\cdot \mid x_{0:i})\big).$$
  * **Stretched-DSB Representation & Large-$\beta$ Iterative Bridge-Matching Algorithm (Section 2 & Section 4, Algorithm 1):**
    * The SBB optimal process $X_t$ is obtained by pushing an auxiliary **Diffusion Schrödinger Bridge (DSB)** $dY_t = \nabla_y \log h_t(Y_t)\,dt + dW_t$ through the convex-gradient stretch map $\mathscr{Y}_t^{-1}(y) = \nabla_y \Phi_t(y) = y + \frac{1}{\beta}\nabla_y \log h_t(y)$, where $\Phi_t(y) = \frac{|y|^2}{2} + \frac{1}{\beta}\log h_t(y)$, yielding optimal drift $\alpha_t^* = \nabla_y \log h_t(Y_t)$ and **state-dependent optimal volatility $\sigma_t^* = D_y^2 \Phi_t(Y_t) = I_d + \frac{1}{\beta}\nabla_y^2 \log h_t(Y_t)$**!
    * **Large-$\beta$ fixed-point approximation (Eq. 4.0, p. 7):** Approximates the implicit forward map $\mathscr{Y}_t(x) = x - \frac{1}{\beta}\nabla_y \log h_t(\mathscr{Y}_t(x)) \simeq x - \frac{1}{\beta}\nabla_y \log h_t(x)$ (following LightSBB-M, `arXiv:2601.19312`), replacing fixed Gaussian mixtures with a neural score/drift network $s_\theta(t, Y_t, \Phi_\theta(Y_{t_0:t_i}))$.
    * **Iterative Bridge-Matching Training (Algorithm 1, Eq. 4.1–4.2):** Initializes $\mathscr{Y}^0 = I_d$ ($s_\theta^0 \equiv 0$). Over $K$ outer fixed-point iterations ($K = 5$, Table 2), maps data endpoints $X_{t_i}^b, X_{t_{i+1}}^b$ to auxiliary states $Y_{t_i}^b, Y_{t_{i+1}}^b$ via $x - \frac{1}{\beta} s_\theta^k(\cdot)$, draws Brownian-bridge intermediates $Y_t^b \sim \mathbb{W}_{|Y_{t_i}^b, Y_{t_{i+1}}^b}$ for $t \sim \mathcal{U}([t_i, t_{i+1}))$, and trains $s_\theta$ via **Brownian-bridge drift matching (identical in form to IMF / Bridge Matching along physical time intervals!)**:
      $$\mathcal{L}(\theta) = \frac{1}{N}\sum_{i=0}^{N-1} \mathbb{E}_{t \sim \mathcal{U}([t_i, t_{i+1}))}\mathbb{E}_{Y_{t_{i+1}}, Y_t}\!\left[\left\|s_\theta\big(t, Y_t, \Phi_\theta(Y_{t_0:t_i})\big) - \frac{Y_{t_{i+1}} - Y_t}{t_{i+1} - t}\right\|_2^2\right].$$
    * **Critical comparison vs. DISB (Direct–Inverse Schrödinger Bridge):** Unlike DISB (which transports an entire packed multivariate window $W \times (p+q)$ jointly in artificial bridge time $s \in [0, 1]$ via bidirectional Direct–Inverse IMF/IPMF recoupling and supports mixed continuous/categorical/masked/static features), **SBBTS runs autoregressively along physical time $t_0 \to t_1 \to \dots \to t_N$**, running a continuous-time SDE bridge across every single inter-step interval $[t_i, t_{i+1})$ conditioned on a causal Transformer prefix embedding $c_i = \Phi_\theta(Y_{t_0:t_i})$, with outer iterations $k = 0 \dots K-1$ updating the Bass stretch map $\mathscr{Y}^k$ rather than bidirectional forward/backward IMF couplings!
* **Mixed-Type Handling:** **Strictly continuous ($\mathbb{R}^d$)**. No discrete/categorical variables, static covariates, or missing-value masks are formulated or evaluated.
* **Backbone Architecture (Section 4 Fig. 1 & Appendix B, p. 18):**
  * **Time & State Encoders:** Two independent FNNs (`Linear -> LayerNorm -> SiLU -> Linear`) mapping $t \in \mathbb{R} \to \mathbb{R}^{d_{\text{model}}}$ and $Y_t \in \mathbb{R}^d \to \mathbb{R}^{d_{\text{model}}}$.
  * **History Encoder $\Phi_\theta$:** Linear projection $\mathbb{R}^d \to \mathbb{R}^{d_{\text{model}}}$ + **1-layer causal encoder-only Transformer** (`d_model = 128`, `n_head = 16`, Table 2) outputting $c_i \in \mathbb{R}^{d_{\text{model}}}$.
  * **Output Head:** Concatenates `[t_emb, Y_{t_emb}, c_i]` ($\mathbb{R}^{3 d_{\text{model}}}$) and projects to $\mathbb{R}^d$ via a final FNN (`Linear -> LayerNorm -> SiLU -> Linear`).
  * **Omitted Architecture/Hyperparameter Details:** Exact **$\beta$** value (never reported anywhere in the paper!), FNN hidden dimensions, Transformer FFN hidden dimension, dropout, positional encoding type, $\Delta t_i$ convention (Table 2 gives $T = 1, \tilde{T} = 0.99$, i.e., normalized per-step horizon $[0, 1]$ with cutoff $\xi = 0.01$), and **trainable parameter count** (never reported).
* **Optimization, Conditioning, NFE & Sequence Length Contract (Table 2, p. 19; Section 4, p. 8):**
  * **Optimizer & Training Budget (Table 2):** Adam, `lr = 1e-3`, `Batch Size = 128`, `n_epoch = 1000` per outer loop (unclear whether `1000` total or `1000 × K = 5000` epochs!), `K = 5` outer Bass iterations, single NVIDIA A100 SXM4 40 GB GPU.
  * **Conditioning Mechanism:** Unconditional sequence generation via autoregressive prefix conditioning on $Y_{t_0:t_i}$ (starts from empirical/known $X_{t_0}$); no external metadata conditioning or imputation mechanism.
  * **NFE / Sampling Cost:** Euler–Maruyama integration of Eq. (2.4) uses **`N^π = 50` sub-steps per inter-step interval $[t_i, t_{i+1})$** (Table 2), plus **1 extra evaluation at $\tilde{t}_{i+1} = 0.99$** to apply the inverse Bass stretch map $X_{t_{i+1}} = Y_{t_{i+1}} + \frac{1}{\beta} s_\theta^K(\tilde{t}_{i+1}, Y_{t_{i+1}}, c_i)$ (and 1 initial evaluation at $t_0$). For a 252-step trajectory (`251` intervals), total neural drift NFE per generated path is **`251 × 51 + 1 = 12,802` NFE** (or `252 × 51 = 12,852` for length 253)! *(Note: $\Phi_\theta$ only needs updating once per discrete step $i$, whereas the FNN output head runs `N^π = 50` times per step.)*
  * **Sequence Length & Extrapolation Contract:** Causal Transformer encoder $\Phi_\theta$ handles sequences up to `N = 252` (Heston) and `N = 253` (S&P 500 PCA clusters); whether positional encodings allow extrapolation beyond training length is not specified.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (5 Numbered Tables Total: 1 Main Body + 4 Appendix; Plus 1 Algorithm Block)

All 5 numbered tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (**5 CSV files, 16 total data rows; verified programmatically via Python `csv.reader`**):

| Table # | CSV File | PDF Location | LaTeX Label | Data Rows | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 5.2.5, p. 13 | `tab:test_comparison` | 6 | S&P 500 Test set TabICL performance across 4 training configs (`Zero-Shot`, `Real + Noise`, `Real`, `SBBTS`; 5 seeds, `mean (SD)`) × 6 metrics (3 classification + 3 financial). **Contains 10× `Std Daily Return (%)` unit bug** and stray bolding on `(0.002)` SDs. |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | App. C, p. 19 | `tab:parameters_exp` | 1 | Shared SBBTS hyperparameters (`K=5, T=1, T̃=0.99, n_epoch=1000, BS=128, lr=1e-3, d_model=128, n_head=16, N^π=50`). **Omits $\beta$!** |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | App. C.1, p. 19 | `tab:params_combined_resized` | 1 | Heston parameter sampling ranges (`κ=[0.5,4], θ=[0.5,1.5], ξ=[0.1,0.9], ρ=[-0.9,0.9], r=[0.01,0.1]`). Differs from `#31` Table 4 on `ξ` (`0.1` vs `0.01`) and `r` (`0.01` vs `0.02`). |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | App. C.2.1, p. 22 | `tab:stat_metric` | 6 | S&P 500 tail-risk (`VaR_99%`, `VaR_95%`, `ES_99%`, `ES_95%`) & annualized stats (`Ann. Ret`, `Ann. Std`) averaged across 433 instruments for `Real`, `SBBTS`, `SBTS` (no SDs, no bolding, split unstated). |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | App. C.2.5, p. 25 | `tab:ic_comparaison` | 2 | 95% bootstrap Sharpe Ratio CIs (`Riondato, 2018`) on `Validation` and `Test` for `Real` vs `SBBTS` (overlapping intervals → improvement **not** statistically significant). |
| *(Algorithm 1)* | *(pseudocode, not tabular)* | Sec. 4, p. 8 | `alg:sbb_algo_beta_large` | — | `Algorithm 1: SBBTS training algorithm` (outer loop $k=0\dots K-1$, inner bridge matching). |

* **Boldface Highlights Recorded (Verified on Rendered Pages `13, 19, 22, 25`):**
  * **Table 1 (p. 13):** `SBBTS` is **bold** on 5 of 6 rows (`Accuracy 0.532 (0.005)`, `Log Loss 0.691 (0.002)`, `ROC AUC 0.521 (0.007)`, `Avg Daily Return 0.143 (0.015)`, `Sharpe Ratio 2.113 (0.20)`). On `Std Daily Return (%) (↓)`, `Zero-Shot` mean **`0.103`** is bold, while the subscript SD **`(0.002)`** is anomalously bolded on both `Real` (`0.110 (0.002)`) and `SBBTS` (`0.108 (0.002)`).
  * **Tables 2–5:** No boldface applied to any numeric cell.

#### Compiled Figures (7 Numbered Figures Covering 13 Unique PNGs + 3 Unused PNG Assets = 16 PNGs Total)

Full per-figure audit (separating Caption/Text Claims vs direct `read_file` Plot-Read Observations on all 16 PNGs) is documented in [`figures_paper.md`](figures_paper.md):
* **Main-Body Figures (Figures 1–4, pp. 7–14):** Architecture schematic of $s_\theta$ (Fig. 1), 5-panel Heston MLE KDE comparison vs SBTS (Fig. 2 — reveals $r = 1.0$ & $\theta \approx 0.07$ MLE boundary artifacts), S&P 500 Test cumulative return & excess return vs buy-and-hold (Fig. 3 — omits `Real + Noise`), and Validation/Test Log Loss & Sharpe scaling vs synthetic volume `0..240×` (Fig. 4 — plots `240×` instead of prose's `200×`, and Validation Sharpe `~+0.39` vs Table 5 CI midpoint `+0.84`).
* **Appendix Figures (Figures 5–7, pp. 20–21):** Clusters 1–3 return & squared-return ACFs (Fig. 5 — reveals undisclosed negative lag-1 return-ACF spikes `-0.075`/`-0.045` in SBBTS), Clusters 1–3 factor histograms (Fig. 6 — standardized factors mislabeled `Log return`), and `433×433` correlation heatmaps (Fig. 7 — geometry dominated by fixed empirical PCA matrix $P_{1:16}$).
* **Unused Assets (`figures_sbbts/`):** Earlier Heston SBBTS runs (`xi_2.png`, `rho_2.png`) and an uncompiled **TRAIN-set TabICL bar chart** (`train_ft_tabicl.png`, independently confirming the 10× `Std Daily Return` unit error!).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (Only 2 Datasets Total — Zero Overlap with `P01`–`P07`)

| # | Dataset | Type | Dim ($d$) | Seq. Len ($N$) | Paper Description & Claimed Source | Tasks / Tables / Figures |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | **Heston Stochastic Volatility** (§5.1, App. C.1) | Synthetic | `2` (`X_t, v_t`) | `252` | 2D SDE $dX_t = r X_t dt + \sqrt{v_t} X_t dW_t^X$, $dv_t = \kappa(\theta - v_t)dt + \xi\sqrt{v_t} dW_t^v$, params uniform in Table 3; `5,000` real train / `5,000` generated paths | Uncond. path generation + per-path MLE recovery vs `SBTS` (Fig. 2, Table 3) |
| 2 | **S&P 500 Daily Stock Returns** (§5.2, App. C.2) | Real | `433` assets (reduced to `m=16` PCA factors in `3` clusters + 433 2-GMM residuals) | `N_train = 2,263` days; windows `253` (App. C.2.4) / paths `252` (App. C.2.2) | Daily returns of `433` tradable S&P 500 stocks from `2010-01-05` to `2021-12-31`, sourced from `Cetingoz & Lehalle (2025)` (`arXiv:2501.03993`) | Synthetic return quality vs `SBTS` (Figs. 5–7, Table 4) + **TabICL** next-day return-sign forecasting augmentation (Tables 1 & 5, Figs. 3–4) |

* **Explicit Check vs. `P01_uncond_ts_w24` and `P02`–`P07`:** Paper #44 evaluates **NONE** of the `P01` datasets (`Stocks GOOG`, `ETTh1`, `Energy`, `Sines`, `MuJoCo`, `fMRI`), nor any `P02`–`P07` dataset. Unlike Roster `#31` (`31_robust_sbts`, which ran `W=24` `Stocks`, `Energy`, `Air`, `Sine`, `AR`), SBBTS drops all TimeGAN/Diffusion-TS `P01` benchmarks entirely and focuses exclusively on Heston (`d=2, L=252`) and S&P 500 (`d=433`) TabICL data augmentation.

#### Data Preprocessing, Dimensionality Reduction & Feature Engineering

* **Variance-Matching Scaling (Appendix C, p. 19):** States *"we follow the same scaling procedure introduced in Alouadi et al. (2025) (see Section 6)"* — i.e., rescaling increments by $\sqrt{\Delta t} / \sigma$ before bridge training and inverting afterward (exact scope — per-channel vs global, train-only vs full — is unstated). Appendix A.1 also proposes covariance-calibrated reference volatility $\bar{\sigma}_i$, without clarifying whether it is actually used in Section 5.
* **S&P 500 PCA + Clustering + GMM Decomposition (Appendix C.2.4, p. 24):**
  1. Projects training return matrix $X \in \mathbb{R}^{2263 \times 433}$ onto `m = 16` PCA factors $F \in \mathbb{R}^{2263 \times 16}$ (following Cetingoz & Lehalle, 2025).
  2. Groups the `16` factors into **`3` clusters** via $k$-means (assuming identically distributed factors per cluster; exact cluster sizes / whether each factor inside a cluster is treated as 1D or multi-D are unstated).
  3. Slices each cluster with stride-1 sliding windows of length **`253`** and fits **one SBBTS model independently per cluster** (3 separate models!).
  4. Models the 433-dimensional idiosyncratic residuals $R = X - F P_{1:16}^\top$ **independently across assets and across time** (i.i.d.!) via a **2-component Gaussian mixture (GMM)**, then reconstructs $\hat{X} = \hat{F} P_{1:16}^\top + \hat{R}$.
* **TabICL Handcrafted Tabular Features (Appendix C.2.3, pp. 23–24):**
  * Converts return matrix $\mathbf{R} \in (\mathbb{R}^d)^N$ into per-(day, asset) tabular rows using **7 feature families**: `return_t-1_market` (`1`), `cum_ret_h1` (`6` horizons: `5, 10, 21, 63, 126, 252`), `vol_h1` (`6` horizons), `ret_t-1_zscore_h` (`4` horizons: `3, 5, 10, 21`), `mkt_cumret_h` (`4`), `mkt_vol_h` (`4`), `mkt_mean_h` (`4`) → **29 engineered features** total, with a maximum trailing lookback of **`252` days**.

#### Split Topology & Authors' Exact Motivation

1. **Synthetic Heston Experiment (Section 5.1 — `NO_HOLDOUT_POPULATION` Simulated Reference):**
   * *Claimed protocol:* Simulates `5,000` real Heston paths (`L = 252`, parameters drawn independently from Table 3 ranges), fits SBBTS (and SBTS), generates `5,000` synthetic paths, and compares per-path MLE density plots (`Data` vs `SBTS` vs `SBBTS`).
   * *Authors' exact motivation:* Follows `Alouadi et al. (2025)` (`#31`) to stress-test whether a generative model captures a *"heterogeneous parameter configuration"* (stochastic volatility $\xi$ and leverage correlation $\rho$) that fixed-volatility Schrödinger bridges mathematically fail to reproduce.
2. **S&P 500 Financial Data Augmentation (Section 5.2 — `CHRONOLOGICAL_SPLIT`):**
   * *Claimed split (Section 5.2.3, p. 11):*
     * **Train:** `2010-01-05` to `2018-12-31` (`N = 2,263` trading days, App. C.2.4) — used to fit PCA + k-means + GMM + SBBTS, and to train/fine-tune TabICL (under `Real`, `Real + Noise`, or `SBBTS` synthetic regimes).
     * **Validation:** `2019-01-01` to `2020-06-30` (`377` trading days → `355` forecasting episodes with `n_context = 22`, App. C.2.2) — used for **TabICL early stopping** (`patience = 6` epochs on validation log-loss) and Figure 4 left.
     * **Test:** `2020-07-01` to `2021-12-31` (~`380` trading days) — held-out prospective evaluation in Table 1, Table 5, Fig. 3, and Fig. 4 right.
   * *Authors' exact motivation:* Strict chronological train/val/test separation prevents lookahead leakage in prospective financial return-sign forecasting and tests whether purely synthetic SBBTS pre-training/continuation improves out-of-sample alpha (`ROC AUC`, `Sharpe Ratio`) over real-only training in a low-SNR, data-scarce regime.

#### Evaluation Protocol (Sections 5.1, 5.2.4–5.2.5, Appendix C.2)

* **Heston MLE Evaluation:** Euler bivariate-Gaussian approximate MLE inherited from `Alouadi et al. (2025)` (`#31`); evaluated qualitatively via 5 KDE plots only (zero numeric metrics).
* **S&P 500 Generative Quality (Appendix C.2.1):** Return & squared-return ACF curves (60 lags), cluster factor histograms, `433×433` correlation heatmaps, and cross-asset-averaged `VaR_{99%}`, `VaR_{95%}`, `ES_{99%}`, `ES_{95%}`, `Ann. Ret`, `Ann. Std` vs `SBTS` (Table 4, single run, no SD).
* **Downstream TabICL Continuation Pre-Training & Evaluation (Section 5.2.4–5.2.5, Appendix C.2.2):**
  * Base model: Pre-trained **TabICL** (`Qu et al., ICML 2025`), used as `Zero-Shot` baseline or continued-trained with **return-magnitude-weighted BCE log-loss** (`AdamW`, `lr = 3e-7`, gradient accumulation over `32` episodes, feature permutation per epoch, early stopping `patience = 6` on real validation log-loss).
  * Episode definition: `n_context = 22` days context predicting next day across all `433` instruments simultaneously. At each epoch, samples `n_path` synthetic paths (`40` or `200`) and trains on `50%` of episodes via contiguous block sampling.
  * Metrics: Classification (`Accuracy` at threshold `0.5`, `Log Loss`, `ROC AUC`) and Financial (`Daily PnL` with continuous weights $\mathbf{w}_t = 2\hat{\mathbf{p}}_t - \mathbf{1} \in [-1, 1]^d$, zero transaction costs; `Std Daily Return`; annualized `Sharpe Ratio = mean(PnL)/std(PnL) * sqrt(252)`), averaged over **`5` independent random seeds** (`mean (SD)`), plus 95% bootstrap Sharpe CIs (`Riondato, 2018`, Table 5).
* **Hardware & Seeds:** Single NVIDIA A100 SXM4 40 GB GPU; **zero random seeds** named anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Local Paper Files)

1. **CRITICAL — Exact 10× Unit Error in `Std Daily Return (%)` Across Table 1 & Unused `train_ft_tabicl.png` (Sec. 5.2.5, p. 13):**
   * By Eq. on p. 12, $\text{Sharpe} = (\overline{\text{PnL}} / \sigma_{\text{PnL}})\sqrt{252}$ ($\sqrt{252} \approx 15.8745$). Plugging Table 1's reported means yields:
     * `Real + Noise`: $(0.086 / 0.105)\sqrt{252} = \mathbf{13.00}$ vs Table 1 **`1.300`** (**exactly 10×**).
     * `Real`: $(0.112 / 0.110)\sqrt{252} = \mathbf{16.16}$ vs Table 1 **`1.613`** (**exactly 10×**).
     * `SBBTS`: $(0.143 / 0.108)\sqrt{252} = \mathbf{21.02}$ vs Table 1 **`2.113`** (**exactly 10×**).
     * `Zero-Shot`: $(-0.020 / 0.103)\sqrt{252} = \mathbf{-3.08}$ vs Table 1 **`-0.254`** (**12.1×** — and `-0.020%` daily over 377 days is only `-7.3%`, contradicting Figure 3's `-16.8%`!).
   * Unused `train_ft_tabicl.png` exhibits the identical 10× factor (`0.052/0.093 * sqrt(252) = 8.88` vs `0.894`), proving `Std Daily Return (%)` is off by 10× (true daily portfolio std is `~1.08%`, misprinted as `0.108%`!).
2. **CRITICAL — Complete Omission of Core Hyperparameter $\beta$ (Everywhere in Paper!):**
   * Although $\beta > 1/\Delta t_i$ is the paper's defining trade-off parameter between Schrödinger Bridge and Bass transport (and Section 6 explicitly flags *"the model's behavior is influenced by the regularization parameter $\beta$, whose optimal selection currently lacks a systematic criterion"*), **the numerical value(s) of $\beta$ used in Heston and S&P 500 experiments are never stated anywhere in the paper or Table 2!**
3. **CRITICAL — Lookback Window (`252` Days) vs. Synthetic Path Length (`252`/`253` Days) & Episode Count (`230`) Contradiction (App. C.2.2–C.2.4):**
   * Appendix C.2.3 (p. 24) constructs `cum_ret_h1` and `vol_h1` with maximum lookback **$h_1 = 252$ days**.
   * Yet Appendix C.2.4 (p. 24) generates S&P 500 synthetic paths of length **`253`** (`252` inputs + `1` target day), while Appendix C.2.2 (p. 22) defines a path as `252 × 433` yielding **`252 - 22 = 230` episodes** (each episode `[d_r, ..., d_{r+22}]` actually containing 23 days, not 22!). A 252-day synthetic path cannot supply 230 distinct episodes with valid 252-day trailing lookback features without NaNs, zero-padding, shorter lookbacks, or much longer generated paths!
4. **CRITICAL — Three Conflicting Validation/Test Lengths (`377` vs `355` vs `420`) & Validation Sharpe Contradiction (`+0.39` vs `[-0.62, 2.30]`):**
   * Section 5.2.3 sets Validation = `2019-01-01..2020-06-30` (`377` trading days → `355` episodes in App. C.2.2 p. 23) and Test = `2020-07-01..2021-12-31` (~`380` trading days).
   * Yet Appendix C.2.5 (p. 25) claims *"the validation and test sets, each comprising **`420` i.i.d. observations**"* (impossible in an 18-month US equity calendar — and daily rolling financial returns are not i.i.d.!).
   * Figure 4 left shows `240×` SBBTS Validation Sharpe ≈ **`+0.39 ± 0.08`**, contradicting Table 5's Validation 95% CI `[-0.62, 2.30]` (midpoint **`+0.84`**). Moreover, Table 5 confirms SBBTS vs Real Test Sharpe CIs (`[0.58, 3.34]` vs `[0.28, 3.32]`) **heavily overlap and are NOT statistically significant**!
5. **CRITICAL — Five Mathematical & Algorithmic Inconsistencies in SBBTS Equations & Algorithm 1:**
   * **Missing $\frac{1}{2}$ factor:** Eq. (2.2) (p. 3) omits $\frac{1}{2}$ from $J(\mathbb{P})$, whereas Theorem 3.2 (p. 6), Eq. (1) in App. A.1 (p. 15), and Proof (p. 16) all include $\frac{1}{2}$.
   * **Algorithm 1 encoder input & in-place target mutation (p. 8):** Lines 5–6 feed raw **`X_{t_0:t_i}^b`** into $\Phi_\theta^k$, contradicting Eq. (4.1) and inference (which feed **`Y_{t_0:t_i}`**); Line 8 mutates $\theta^k$ in-place while Lines 5–6 use $s_\theta^k$ to define the transport targets $Y^b$ inside the same `repeat` loop!
   * **Inference SDE state typo (p. 8):** Writes `s_θ^K(t, X_t, Φ_θ^K(Y_{t_0}))` (`X_t` instead of `Y_t`).
   * **Undefined $\varepsilon$ (App. B, p. 18):** Writes $s_\theta \simeq \varepsilon \nabla_y \log h_t^*(Y_t)$ when Section 2 sets $\varepsilon = 1$.
   * **Endpoint index mismatch & overloaded $\xi$:** Section 3 uses $t_0 \dots t_n$, Section 4 switches to $t_0 \dots t_N$, and $\xi$ denotes both the time-cutoff offset $\tilde{t}_{i+1} = t_{i+1} - \xi$ (p. 8) and Heston vol-of-vol (p. 9).
6. **HIGH — Potential Lookahead Formula Bug in Appendix C.2.3 Feature Definitions (p. 23):**
   * `feature.return_t-1_market` uses $R_{t-1}$, and `feature.ret_t-1_zscore_h` puts $R_{t-1, i}$ in the numerator, YET `cum_ret_h1`, `vol_h1`, `mkt_cumret_h`, `mkt_mean_h`, and the z-score denominator $\mu_{t,i}^{(h)}, \sigma_{t,i}^{(h)}$ all sum from **$k = 0$ to $h - 1$** (including contemporaneous **$R_{t, i}$** alongside lag-1 $R_{t-1, i}$!) — plus $\sigma_{t, i}^{(h)}$ misprints asset index $i$ as $d$ (`R_{t-k, d} - \mu_{t, d}^{(h)}`). Must verify exact indexing in Stage 2!
7. **HIGH — Ambiguity Over Purely Synthetic vs. Real+Synthetic Training & `200×` vs `240×` Multiplier:**
   * Section 5.2.2 (p. 10) and Section 5.2.5 (p. 12) state TabICL is trained on *"augmented synthetic SBBTS samples **only**"* (`200×` synthetic paths; corroborated by unused `train_ft_tabicl.png` `"FT on SYNTH S&P DATA"`), whereas Section 5.2.5 (p. 13) says *"augmenting the training set with SBBTS-generated synthetic data"*, and Figure 4's x-axis ends at **`240×`** (no `200×` tick!). Also `Real + Noise` never specifies its augmentation multiplier $p$.
8. **HIGH — Heston MLE Boundary Pile-Up, Feller Violation & Zero Quantitative Metrics (Sec. 5.1, Fig. 2, Table 3):**
   * Figure 2 (`r.png`, `theta.png`, `kappa.png`) reveals severe Euler-MLE saturation (`r = 1.0` secondary spike despite true $r \in [0.01, 0.1]$; $\theta \approx 0.07$ spike despite $\theta \in [0.5, 1.5]$; $\kappa$ tail to `15` despite $\kappa \in [0.5, 4]$), Table 3 violates the Feller condition ($2\kappa\theta = 0.5 < \xi^2 = 0.81$), SBTS hyperparameters $(h, k, N^\pi)$ are omitted, and zero quantitative divergence scores ($W_1$/KS) are reported.
9. **MEDIUM — Undisclosed S&P 500 Generative Defects & Omitted Validation Table (App. C.2.1 & C.2.5):**
   * Figure 5 shows sharp negative lag-1 return ACF spikes in SBBTS (`-0.075` on C1 vs Real `-0.007`; `-0.045` on C2 vs Real `+0.018`), Figure 6 mislabels standardized PCA factors (`[-4, +4]`) as `Log return` and shows Cluster 3 tail truncation, Figure 7 correlation similarity is largely forced by reusing real PCA loadings $P_{1:16}$, and Section 5.2.5's promised *"Additional results on the validation set ... in Appendix C.2.5"* omits all validation classification/return metrics except the 2-row Sharpe CI Table 5.
10. **LOW — Editorial, Table Formatting & Bibliography Defects:**
    * Table 1 caption starts lowercase (`"test set performance"`), bolds SDs `(0.002)` on `Real`/`SBBTS` `Std Daily Return`, omits `Real + Noise` from Figure 3; abstract/text typos (`"CIFRE industial"`, `"methods [8] provides"`, `"formally constraint"`); `biblioSBB.bib` contains ~10 duplicate reference pairs and assigns the identical `arXiv:2601.19312` ID to two different titles (`alouadi2026lightsbbmbridgingschrodingerbass` and `alouadi2026pdederivationschrodingerbassbridge`).

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, License, File Tree, AST Check & Dependencies

| Attribute | Verified Value (`alexouadi/SBBTS`) |
| :--- | :--- |
| **GitHub URL** | `https://github.com/alexouadi/SBBTS` (`git remote -v`; matches Paper Abstract p. 1) |
| **Branch** | `master` (`origin/master`) |
| **Verified Commit SHA (`HEAD`)** | `a76cadea519a6b7e2d1d2ee5762f277a619d3dfc` (`2026-05-18 17:01:34 +0200`, Alexandre Alouadi, `"Updating files"` — fixes internal `gmlab_projects` import in `run_heston.py:6` only, leaving `run_augmentation.py:6` broken) |
| **License** | **`UNSPECIFIED` (zero `LICENSE` or `COPYING` file anywhere in repository → All Rights Reserved by default)** |
| **Static AST Check (`python3 -B`)** | **18 / 18 `.py` files pass `ast.parse`** + **14 / 14 code cells in `augmentation_experiments.ipynb` pass `ast.parse`**, 0 Python syntax errors |
| **Custom C++/CUDA Extensions** | **None** (`0` `.c`/`.cpp`/`.cu`/`.pyx`/`setup.py`/`pyproject.toml` files; pure PyTorch + NumPy + SciPy + scikit-learn + Numba JIT) |

* **Complete Repository File Tree (18 `.py` incl. 5 empty `__init__.py`, 1 `.ipynb`, 1 committed `.csv`, `README.md`, `requirements.txt`):**
  * **Root:** `README.md`, `requirements.txt`, `__init__.py`, `run_heston.py` (63 lines), `run_augmentation.py` (64 lines), `diffusion_dsbm.py` (112 lines), `augmentation_experiments.ipynb` (22 cells: 14 code, 8 markdown, with executed outputs).
  * **`models/`:** `__init__.py`, `encoder_only.py` (77 lines: `PositionalEncoding`, `EncoderOnly`), `sbbts_model.py` (155 lines: `get_timestep_embedding`, `MLP`, `ScoreNN`, `InverseMLP`).
  * **`training/`:** `__init__.py`, `training_sbbts_dsbm.py` (163 lines: `get_loss`, `training_sbbts_dsbm`, `clean_memory`), `training_sbbts_inv.py` (166 lines: small-$\beta$ alternating trainer `training_sbbts_dsbm_inv`), `early_stopping.py` (50 lines).
  * **`data_augmentation/`:** `__init__.py`, `decompostion.py` *(sic: missing `i`)* (217 lines: Marchenko–Pastur PCA, k-means factor clustering, per-asset 2-GMM residuals, reconstruction), `create_features.py` (296 lines: lagged feature engineering + `trading_strat`).
  * **`utils/`:** `__init__.py`, `data_generation.py` (121 lines: `DataGenerator.generate_heston`), `get_params.py` (256 lines: Numba OU/Heston MLE + KDE plotting), `plot_metrics.py` (177 lines: `my_acf`, `plot_acf`, `plot_return_dist`, `plot_corr_matrix`).
  * **`data/`:** `training_data.csv` (**27.97 MB committed S&P 500 daily returns**, SHA-256 `cf0a671c0245433896943e52f0503b01ea62a2ae3ed3ec90fb9121caa84cbf03`). **No** `sp500_cluster_*.pkl`/`.npy`, `c{1,2,3}_synth.npy`, or `returns_synth.npy` files are committed.
* **Dependencies, Import Failures & Build/Portability Hazards (`requirements.txt:1–9`):**
  * **Completely unpinned `requirements.txt`:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `tqdm`, `torch`, `matplotlib`, `seaborn`, `numba` (no version pins; zero `tabicl` package because TabICL code is absent!).
  * **4 Immediate Runtime Crashes Out-of-the-Box:**
    1. **Broken bare relative imports (`models/sbbts_model.py:7`, `training/training_sbbts_dsbm.py:8`, `training/training_sbbts_inv.py:9`):** Import `from encoder_only import EncoderOnly` and `from early_stopping import EarlyStopping` without package prefixes; running `python run_heston.py` or `python run_augmentation.py` from repo root immediately fails with `ModuleNotFoundError: No module named 'encoder_only'` unless `models/` and `training/` are manually placed on `PYTHONPATH`.
    2. **Broken private BNPP internal import (`run_augmentation.py:6`):** Still imports `from gmlab_projects.time_series_generation.utils.data_generation import *` (fixed in `run_heston.py:6` by commit `a76cade`, forgotten in `run_augmentation.py:6`!), immediately raising `ModuleNotFoundError: No module named 'gmlab_projects'`.
    3. **Missing file & `.pkl`/`.npy` mismatch (`run_augmentation.py:15` vs `augmentation_experiments.ipynb` Cell 8):** `run_augmentation.py:15` calls `np.load(f"data/sp500_cluster_{ind}.pkl")` (missing from `data/`, and `np.load` on `.pkl` requires `allow_pickle=True`), whereas `augmentation_experiments.ipynb` Cell 8 saves `.npy` (`np.save('data/sp500_cluster_1.npy', c1)`).
    4. **Deprecated Seaborn API & MPS crash:** `utils/get_params.py:79–108, 239–244` passes removed `shade=True` to `sns.kdeplot` (crashes on `seaborn >= 0.14`); `training/training_sbbts_dsbm.py:161–163` (`clean_memory`) executes `torch.cuda.set_device(device)` whenever `device != torch.device('cpu')`, crashing on Apple MPS.

---

### 2.2 Data Acquisition, Row Ordering, PCA/Scaler Scope & Feature Leakage Audit

1. **Committed S&P 500 Dataset (`data/training_data.csv`, `data_augmentation/create_features.py:49–71`, `augmentation_experiments.ipynb` Cells 5–12):**
   * **Exact verified schema & ordering:** Shape **`(3020, 434)`** (`Date` + `433` tickers `A..ZION`), **0 NaNs**, **strictly ascending chronological** (`2010-01-05` to `2021-12-31`, `is_monotonic_increasing == True`, **NO `[::-1]` time reversal!**), raw daily returns (`min = -0.5386`, `max = +0.7459`, `mean = +0.000765`, `std = 0.01905`).
   * **Exact split row counts (`augmentation_experiments.ipynb` Cell 5):**
     * Train (`2010-01-05..2018-12-31`): **`2,263`** rows
     * Validation (`2019-01-01..2020-06-30`): **`377`** rows
     * Test (`2020-07-01..2021-12-31`): **`380`** rows (`2263 + 377 + 380 = 3020` exact — refuting Paper App. C.2.5's claim of `420` observations per split!).
   * **CRITICAL PCA FACTOR-COUNT SMOKING GUN (`m = 14` Train-Only vs `m = 16` Full-Dataset Leakage!):**
     * `get_decomposition(X)` (`data_augmentation/decompostion.py:22–55`) standardizes returns (`mu_hat`, `sigma_hat`, `ddof=1`), forms the correlation matrix, and retains all eigenvalues exceeding the Marchenko–Pastur bound $\lambda_+ = (1 + \sqrt{d/n})^2$ (`line 20, 44–45`).
     * Executed on **`df_train` (`2,263 × 433`)**, `get_decomposition` yields **`m = 14` factors** — confirmed both by `augmentation_experiments.ipynb` Cell 7 output `((2263, 14), (433, 14), (2263, 433))` and our direct verification (`labels = [2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]` → Cluster 0: 9 factors / `18,099` windows; Cluster 1: 4 factors / `8,044` windows; Cluster 2: 1 factor [PC1] / `2,011` windows).
     * Executed on the **FULL `3,020 × 433` matrix (Train + Val + Test)**, `get_decomposition` yields **EXACTLY `m = 16` factors** — matching Paper Appendix C.2.4's claim *"In our experiments, we found $m = 16$"*! This strongly indicates the paper's `m = 16` PCA decomposition was computed on the full 12-year dataset (leaking val/test covariance!), whereas the released notebook fits PCA cleanly on `df_train` (`m = 14`).
   * **Feature Engineering Causality vs. 252-Day Synthetic NaN Bomb (`data_augmentation/create_features.py:15–34, 73–253`):**
     * **Causality verified (paper formula typo cleared):** `_roll` (`line 26`) explicitly applies `shifted = series.shift(1)` (`# dont tke the return of the day no leakage`) before `.rolling(window).{sum,std,mean}` (`ddof=0` population std vs Paper App. C.2.3's `h-1` sample std), so the repo features are **strictly causal** (Paper App. C.2.3 erroneously wrote $\sum_{k=0}^{h-1} R_{t-k}$ without lag-1 shift).
     * **Stage 1 Anomaly #3 100% CONFIRMED — `252 / 253` Days Are 100% NaN on Synthetic Paths:** Running `make_path_dataframe` (`lines 73–160`) on any `(253, 433)` synthetic path produces **`252 / 253` days = 100% `NaN`** in `feature.cum_ret_252d` and `feature.vol_252d` (`126 / 253` NaN in `126d`; `63 / 253` NaN in `63d`; only Day 253 has complete non-NaN features!). By contrast, `make_real_dataframe` (`lines 162–253`, Cell 17) runs over all `3,020` real days so Val/Test rows have zero NaNs (note also `make_real_dataframe` omits `binarize_target` and `extra.Return`, unlike `make_path_dataframe:147–148`).
2. **Synthetic Heston Data Generator (`utils/data_generation.py:12–121`, `run_heston.py:14–31`):**
   * **Undocumented Inverse-Gaussian Variance Scheme:** Rather than Euler–Maruyama (as in `31_robust_sbts`), `generate_heston` simulates integrated variance $U_t$ via an Inverse-Gaussian draw (`simulate_ig`, `lines 41–55`) and updates $V_{t+1} = V_t + \kappa\theta\Delta t - \kappa U_t + \xi Z_t$ (`line 78`) and $\log S_{t+1}$ (`lines 99–105`) with `dt = 1/252`, `S0 = 1.0`, `v0 = 1.0`, returning `(M, N+1, 2)` (`(5000, 253, 2)`). Direct test across `M = 5,000` paths yields `0 / 5,000` non-positive variances (`min_V = 0.0437`), explaining why `np.diff(np.log(X_data), axis=1)` (`run_heston.py:23`, applied to **both** price $S_t$ and variance $v_t$!) never produces NaNs.
   * **Global Scaler Leakage Into SBBTS 80/20 Validation Split (`run_heston.py:27–30`, `run_augmentation.py:27–30` vs `training_sbbts_dsbm.py:67–82`):** Both runner scripts compute `scale = X.std(dim=(0, 1)) / sqrt(T)` on **100% of `X`** (including the prepended zero column `X[:, 0] = 0`!) **before** `training_sbbts_dsbm.py:67` slices `X` into `80%` train (`[:size]`) / `20%` validation (`[size:]`). In `run_augmentation.py`, `X` is a vertically concatenated stack of overlapping stride-1 windows per factor (`decompostion.py:96–101`), so slicing `[:size]` vs `[size:]` leaks overlapping 252-day windows across the boundary and isolates different factors into validation!

---

### 2.3 SBBTS Algorithm, Architecture, Parameter Counts, NFE & Core Bugs

* **Exact Verified Hyperparameters & Parameter Counts (`ScoreNN`, `models/sbbts_model.py`, `models/encoder_only.py`):**
  * **Omitted Paper Hyperparameter `beta` Revealed:** `beta = 100` in both `run_heston.py:33` and `run_augmentation.py:34` (triggering the large-$\beta$ path `training_sbbts_dsbm`; small-$\beta$ `InverseMLP` branch `training_sbbts_inv.py` is unused at default `beta = 100`).
  * **Architecture divergences vs Paper Appendix B & Table 2:**
    * `run_heston.py:15, 42–45, 62`: `d=2, d_model=128, hidden_dim=64, nhead=32, n_layers=2, N_pi=60, M_simu=4000` (Paper Table 2/App. B/Sec. 5.1 claim `n_head=16, n_layers=1, N^π=50, M_simu=5000`!).
    * `run_augmentation.py:19, 43–46, 63`: `d=1, d_model=128, hidden_dim=64, nhead=32, n_layers=1, N_pi=50, M_simu=1000`.
    * `sbbts_model.py:72`: applies sinusoidal `get_timestep_embedding(t, d_model)` before `t_encoder` (undisclosed in App. B); `cond_fusion` (`lines 55–59`) omits `LayerNorm` (contradicting App. B's *"similar FNN"*); `EncoderOnly` (`encoder_only.py:59`) uses PyTorch default `dim_feedforward=2048` and `dropout=0.1` (undisclosed in paper!).
  * **Exact Analytical Trainable Parameter Counts (computed directly from `ScoreNN`):**
    * **Heston (`run_heston.py`, `n_layers=2, d=2`):** **`1,277,890`** (`tf_encoder`: `1,186,432`; `drift_mlp`: `91,458`).
    * **S&P 500 Cluster (`run_augmentation.py`, `n_layers=1, d=1`):** **`684,545`** (`tf_encoder`: `593,280`; `drift_mlp`: `91,265`; × 3 cluster models = **`2,053,635`** total).
    * **Paper Table 2 / App. B (`n_layers=1, nhead=16, d=2`):** **`684,866`** (`tf_encoder`: `593,408`; `drift_mlp`: `91,458`).
  * **Exact Verified NFE (`diffusion_dsbm.py:30–61`):** For `N` intervals, runs `N` calls to `model.tf_encoder` (`O(i^2)` causal history at step `i`) and `N × (N_pi + 1)` calls to `model.get_drift` (`252 × 61 = 15,372` drift NFE on Heston `run_heston.py`; `253 × 51 = 12,903` drift NFE per factor on S&P 500 `run_augmentation.py`).

* **FOUR CRITICAL ALGORITHMIC BUGS IN CORE SBBTS TRAINING & SAMPLING CODE:**
  1. **CRITICAL BUG #1 — Live Gradients Through Bass Transport Targets (`training/training_sbbts_dsbm.py:94–105, 121–128`):**
     * In outer iterations `k >= 1`, `y_0_` and `y_T_` are computed from the **live, training-mode `model` WITHOUT `torch.no_grad()` or `.detach()`** (verified programmatically: `y_0_.requires_grad == True`!).
     * Therefore `loss.backward()` (`line 104`) differentiates directly through BOTH `y_0_`, `y_T_`, `y_t`, AND the regression target `score_target = (y_T - y_t) / (T - t)`! Rather than solving fixed-point bridge matching against a frozen previous iterate $s_\theta^{k-1}$ (Algorithm 1), the optimizer updates `model` against a moving target it can jointly shrink.
     * Worse, the validation loop (`lines 121–128`) also recomputes `y_0_`, `y_T_` with the live `model` every epoch, so **`EarlyStopping` (`line 137`, `patience=15, delta=1e-3`, undisclosed in paper!) compares validation losses evaluated on changing target distributions across epochs!** (And `line 76`'s `curr_epoch = min(n_epochs, max(1000, int(n_epochs * np.exp(-0.2 * k))))` is dead code for `n_epochs = 1000`, always returning `1000`.)
  2. **CRITICAL BUG #2 — Causal Mask Dropped at Inference (`models/encoder_only.py:75–77`):**
     * `EncoderOnly.forward` applies `mask=self.mask` **only** when `training=True` (`line 76`); during sampling (`diffusion_dsbm.py:49`, `training=False`), `line 77` calls `self.past_encoder(y_emb)[:, -1:]` with **`mask=None`**!
     * On `n_layers = 2` (`run_heston.py:45`), Layer 1 performs **bidirectional** attention across `0..i` before Layer 2 aggregates token `i`, creating a severe train-vs-inference distribution shift (verified numerically: **`max_abs_diff = 0.1363`** on identical prefix vs `4.8e-7` for `n_layers = 1`!).
  3. **HIGH BUG #3 — Single-Point Initial State `y_0` (`training_sbbts_dsbm.py:146–149`, `diffusion_dsbm.py:43–45`):**
     * Computes a single vector `y_0` from `x_0[:1, :1]` (the dummy `0.0` at $t = 0$ of path `0`) and broadcasts it to all `M_simu` paths. Fails for any dataset whose initial state $X_{t_0}$ is non-degenerate (requires log-return/zero-anchored preprocessing).
  4. **MEDIUM BUG #4 — Broken Small-$\beta$ Trainer (`training/training_sbbts_inv.py:67–152`, `models/sbbts_model.py:110–155`):**
     * Unused at `beta = 100`, but if invoked (`beta < 100` Heston / `< 50` Augmentation): `InverseMLP(t, y)` drops history context `h` entirely, `lines 118–130` run `model` in `.train()` mode without `no_grad()`, early stopping monitors training loss (`line 106`), and docstring misstates return tuple as `(model, model_inv)` when `line 152` returns `(model, y_0)`.

---

### 2.4 Evaluation Code Forensic Audit (Resolving Stage 1 Anomalies)

* **1. Heston MLE Evaluator (`utils/get_params.py:116–256`) — 100% Solves Stage 1 Anomaly #8:**
  * `get_params_estimation` (`lines 176–194`) runs `scipy.optimize.minimize(..., method='L-BFGS-B')` with **box bounds `r ∈ [0, 1]`** (`line 181`) and fixed starting guess **`x0 = [2.0, 0.02, 0.1, -0.5, 0.03]`** (`line 188`). This directly causes BOTH Figure 2 `r.png`'s huge secondary pile-up at `r = 1.0` AND `theta.png`'s spurious spike near `θ ≈ 0.02–0.07` (failed/boundary-trapped L-BFGS-B runs!).
  * `plot_params_distrib_Heston` (`lines 221–234`) applies **joint 5D `[5%, 95%]` percentile filtering** (discarding up to ~40% of paths; paper omits this), computes **zero quantitative divergence metrics**, and is never called from `run_heston.py`.
* **2. S&P 500 Generative Quality Plotters (`utils/plot_metrics.py:5–177`) — 100% Solves Figure 6 Histogram Spikiness:**
  * **`plot_return_dist` Catastrophic Indexing Bug (`lines 105–117`):** Inside `for i in range(len(x_data)):` (where `len(x_data) == 3` clusters!), computes `len_ = min(len(x_data), len(x_sbbts))` (= `3`!) and indexes `x_data[i][idx]` with `idx = np.random.permutation(3)` — plotting **only the first 3 windows (`759` scalars!) per cluster** instead of all `2,011–18,099` windows!
  * `plot_acf` (`lines 60–61, 76–77`) plots `mean_acf[1:]` against default 0-indexed x-axis `0..59` (`Time (days)`), confirming Figure 5's `x = 0` is lag 1.
  * **Zero code exists for Table 4** (`VaR_99/95`, `ES_99/95`, `Ann. Ret`, `Ann. Std`) or for the `SBTS` baseline.
* **3. Downstream TabICL Trading & Evaluation Code — 100% ABSENT Except `trading_strat` (`data_augmentation/create_features.py:255–296`):**
  * **Zero TabICL code** exists anywhere in the repo or git history (no `Zero-Shot`, `Real`, `Real + Noise`, `SBBTS` trainer/evaluator, no 5-seed loop, no `Accuracy`/`Log Loss`/`ROC AUC`, no Fig. 3/4 scripts, no Table 5 Riondato Sharpe CI script).
  * **Critical PnL Normalization Discrepancy (`create_features.py:289–296`):** Unlike Paper Section 5.2.4's $\frac{1}{d}\mathbf{w}^\top \mathbf{R}$, `trading_strat(..., normalise=True)` divides `w = 2*pred - 1` by **`np.abs(w).sum()` (L1 gross-leverage normalization)**, amplifying daily return mean and std by ~10×–20× when $\hat{p} \approx 0.5$! Also `line 295` computes Sharpe with `ddof=1` while `line 296` returns `daily_ret.std()` (`ddof=0`) and returns raw fractions (explaining Table 1's 10× `Std Daily Return (%)` unit error when formatting `%`).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2604.07159v1`) | Stage 2 (Verified Repo Reality, `a76cadea`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Core Hyperparameter $\beta$, Architecture Width/Depth & NFE** | **$\beta$ omitted everywhere!** Table 2 & App. B claim `n_head=16`, **1 Transformer layer**, `N^π=50`, `n_epoch=1000`, `K=5`, `M_simu=5000` (Heston), direct FNN on $t$, `LayerNorm` in output FNN, no early stopping mentioned, 0 param counts. | `run_heston.py:15,33,39–45,62` & `run_augmentation.py:34,40–46`: **`beta = 100`**; **`nhead = 32`** (2× Table 2!); Heston uses **`n_layers = 2`**, **`N_pi = 60`**, **`M_simu = 4000`** (`1,277,890` params; Aug `684,545` params/cluster); `sbbts_model.py:55–59,72` adds sinusoidal time embedding, drops `LayerNorm` in `cond_fusion`, uses hidden `64` + PyTorch default FFN `2048`/`dropout=0.1`; `EarlyStopping(patience=15, delta=1e-3)` stops epochs early. | **HIGH** — Paper omits $\beta$, understates Heston depth/NFE/heads, and omits early stopping & param counts. |
| **Algorithm 1 Bass Outer Loop & Causal Transformer Masking** | Alg. 1 updates $Y^k$ from previous iterate $s_\theta^k$, trains causal encoder $\Phi_\theta$ consistently at train & inference. | (1) `training_sbbts_dsbm.py:94–105,121–128` computes `y_0_, y_T_` using the **live `model` WITHOUT `no_grad()`/`.detach()`** (`y_0_.requires_grad == True`!), differentiating through targets and mutating `val_loss` targets every epoch; (2) `encoder_only.py:75–77` **drops `mask=self.mask` at inference**, causing bidirectional leakage on Heston `n_layers=2` (`max_abs_diff = 0.1363`); (3) `y_0` hardcoded to sample `0` (`training_sbbts_dsbm.py:146`). | **CRITICAL (Bugs)** — Both training objective (`k>=1`) and Heston inference attention diverge from Paper Algorithm 1. |
| **PCA Factor Count (`m=16` vs `m=14`) & Scaler Scope Leakage** | App. C.2.4 claims PCA on `N=2263` train matrix yields **`m = 16`** factors; App. C.2.5 claims **`420`** val/test observations; scaling scope unstated. | Committed `data/training_data.csv` (`3020×434`, ascending, 0 NaNs) has exact splits **`2263 / 377 / 380`** (never `420`). `get_decomposition` (`decompostion.py:22–55`) gives **`m = 14`** on `df_train` (`augmentation_experiments.ipynb` Cell 7) and **`m = 16` ONLY on full `3020×433` (Train+Val+Test!)** — strong evidence of full-period PCA leakage in paper! Both `run_heston.py:27` & `run_augmentation.py:27` fit `scale` on 100% of `X` before 80/20 split (`training_sbbts_dsbm.py:67`). | **CRITICAL (Leakage)** — Explains `m=16` vs `m=14` discrepancy and confirms internal scaler/window leakage. |
| **Feature Causality vs. 252-Day Synthetic NaN Bomb** | App. C.2.3 writes non-causal $\sum_{k=0}^{h-1} R_{t-k}$ (`ddof=1`), yet App. C.2.2 claims 252-day synthetic paths yield `230` episodes with 252-day lookback features. | `create_features.py:26,31` IS strictly causal (`series.shift(1)`, `ddof=0`), clearing the paper's formula typo. **HOWEVER**, running `make_path_dataframe` (`lines 73–160`) on `(253, 433)` synthetic paths produces **100% NaN in `cum_ret_252d` & `vol_252d` on `252 / 253` days** (`126/253` NaN in `126d`, `63/253` in `63d`), vs zero NaNs on real val/test! | **CRITICAL** — Massive train-vs-eval feature missingness asymmetry on synthetic paths (`99.6%` NaN on 252d features). |
| **TabICL Downstream Code, Baselines & Evaluation Metrics** | Sec. 5.2, Tables 1, 4, 5 & Figs. 3–4 report 5-seed TabICL (`Zero-Shot`, `Real+Noise`, `Real`, `SBBTS` `200×`/`240×`), VaR/ES vs SBTS, Riondato Sharpe CIs, and `1/d w^T R` daily PnL. | **0% of TabICL, `Real+Noise`, `SBTS`, Table 1, Table 4, Table 5, Fig. 3, or Fig. 4 code exists in repo!** `create_features.py:289–293` (`trading_strat`) uses **L1 weight normalization `w / sum(|w|)`** (amplifying returns ~10–20× vs Paper's `1/d`), mixes `ddof=1` (Sharpe) vs `ddof=0` (returned std), and Table 1 misprints `Std Daily Return (%)` off by **10×** (`0.108%` vs `1.08%`). | **CRITICAL (Missing Code + Evaluator Mismatch)** — Entire financial forecasting benchmark is non-reproducible from official repo. |
| **Packaging, Imports, Heston MLE & Plotting Bugs** | Paper claims code is available at `alexouadi/SBBTS`; Fig. 2 shows `r=1.0` & `θ≈0.07` spikes; Fig. 6 shows cluster histograms. | **4 out-of-the-box crashes:** bare imports `encoder_only` (`sbbts_model.py:7`) & `early_stopping` (`training_sbbts_dsbm.py:8`), dead BNPP import `gmlab_projects` (`run_augmentation.py:6`), missing `sp500_cluster_*.pkl` (`run_augmentation.py:15` vs `.npy` Cell 8), `shade=True` (`get_params.py:239`), MPS `clean_memory` crash (`training_sbbts_dsbm.py:161`). `get_params.py:181,188` (`r∈[0,1]`, `x0[1]=0.02`) causes Fig. 2 MLE spikes; **`plot_metrics.py:106`** (`len_=min(len(x_data),len(x_sbbts))=3`) plots only **3 windows** per cluster in Fig. 6! Unlicensed (`0` `LICENSE` file); zero RNG seeds. | **CRITICAL** — Repo requires surgical fixes just to run Heston or S&P 500 cluster synthesis; Figure 6 plotted only 3 windows per cluster. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Does DISB Need SBBTS's Exact Split for Head-to-Head Comparison? (Overlap vs `P01`–`P07`)

* **No new shared benchmark pipeline (`P08`) is warranted, and Paper #44 has ZERO direct dataset overlap with `P01`–`P07`:**
  1. **S&P 500 TabICL Data Augmentation (Sec. 5.2):** **NO** — `BLACK_BOX_AVOID`. Zero TabICL training/evaluation code exists in the repo, the headline Sharpe difference over real-only training is statistically insignificant by the authors' own Table 5 (`[0.58, 3.34]` vs `[0.28, 3.32]`), and the feature/metric pipeline has unresolved `252/253`-day synthetic NaNs, 10× unit errors, and L1-normalized PnL discrepancies.
  2. **Synthetic Heston 2D SDE (`L = 252`, Sec. 5.1):** **OPTIONAL / SECONDARY ONLY** — useful solely as a targeted **stochastic-volatility & correlated-noise diagnostic** comparing DISB against SBBTS and fixed-volatility SBTS (where DISB can use the identical Inverse-Gaussian Heston `M=5,000, L=252` generator with a clean holdout test set and quantitative metrics).
  3. **SBBTS Core Algorithm Adapted Onto `P01_uncond_ts_w24`:** **YES (HIGH VALUE AS A CATEGORY D BASELINE ON `P01`)** — Because SBBTS's pure-PyTorch `ScoreNN` + `training_sbbts_dsbm` + `generate_dsbm` accept arbitrary continuous `(M, W, d)` tensors (zero custom CUDA ops), running a **bug-fixed SBBTS wrapper on `P01_uncond_ts_w24`** (`Stocks`, `ETTh1`, `Energy`, `Sines`, `MuJoCo`, `fMRI`) lets **1 DISB run** directly benchmark against the **2026 neural Schrödinger–Bass successor** to `31_robust_sbts` alongside all 11 existing `P01` baselines, while exposing SBBTS's autoregressive physical-time NFE overhead (`24 × 51 = 1,224` NFE at `W=24` vs DISB's ~20–50 NFE) and continuous-only limitation!

### 4.2 Q2: Upstream Methodological Flaws Requiring a Clean, Leak-Free Variant

Any head-to-head run involving SBBTS (either on `P01_uncond_ts_w24` / `P01_clean` or on the optional Heston `L=252` / S&P 500 433-asset return-generation diagnostics) **must** fix six verified Stage 2 defects in a clean variant:
1. **Live-Gradient Moving-Target Bug (`training_sbbts_dsbm.py:94–105, 121–128`):** Snapshot a frozen `model_prev = copy.deepcopy(model).eval()` at the start of each outer iteration `k >= 1` and compute `y_0_, y_T_` inside `with torch.no_grad():` so bridge matching trains against a stationary Bass transport target and `EarlyStopping` compares consistent validation losses.
2. **Inference Causal-Mask Leakage (`encoder_only.py:77`):** Always pass `mask=self.mask[:y_emb.size(1), :y_emb.size(1)]` during inference (`training=False`), eliminating the `0.1363` bidirectional attention mismatch on `n_layers >= 2`.
3. **Global Scaler & Full-Period PCA Leakage (`run_heston.py:27`, `run_augmentation.py:27`, Paper App. C.2.4 `m=16`):** Fit `scale` strictly on the training split (excluding prepended dummy `0` step), split non-overlapping chronological blocks before windowing, and keep S&P 500 PCA strictly train-only (`m = 14`, never full-period `m = 16`).
4. **Hardcoded Single-Point `y_0` (`training_sbbts_dsbm.py:146`):** For non-zero-anchored series (`P01` normalized levels), initialize $X_{t_0}$ by sampling from the empirical training initial marginal $\mu_{t_0}$ rather than cloning `x_0[:1, :1]`.
5. **Heston MLE Boundary Artifacts & Missing Quantitative Metrics (`utils/get_params.py:176–194`):** Replace/augment the box-trapped `r ∈ [0, 1]` Euler MLE with **model-free quantitative metrics** directly on trajectories (realized quadratic variation, log-return vs variance-increment leverage correlation $\widehat{\mathrm{Corr}}(\Delta \log S_t, \Delta v_t)$, marginal & increment $W_1$, ACF-1, plus quantitative $W_1$/KS on MLE densities without dropping 40% of paths).
6. **S&P 500 Plotter & Downstream Feature Fixes (`plot_metrics.py:106`, `create_features.py`):** Fix `len_` indexing in `plot_return_dist`, ensure synthetic horizon length $\ge 252 + n_{\text{episodes}}$ if computing 252-day lookbacks (preventing `99.6%` NaN columns), and report both equal-weighted `1/d` and L1-normalized Sharpe ratios with exact unit conversion (`× 100` for both mean and std).

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (Head-to-Head Positioning vs. SBBTS)

*(No separate `P08` is created; primary head-to-head comparison runs via **1 shared DISB run on `P01_uncond_ts_w24` / `P01_clean`**, with optional secondary continuous-finance diagnostics on **Heston `L=252`** and **S&P 500 433-asset daily returns**.)*

| Evaluation Track | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Continuous Codec & Blockwise Recoupling Grouping | Conditioning Mode & Algorithmic Advantage vs. SBBTS |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P01_uncond_ts_w24` & `P01_clean` (Primary Shared Pipeline)** | `NO_HOLDOUT_POPULATION` (`legacy_p01`) + chronological 80/20 (`clean_chronological`) | `W = 24`; $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = d` continuous (`5..50`); `D` = step `0..23` (+ calendar harmonics in `clean`) | Canonical `P01` `[0, 1]` MinMax (train-only in `clean`); physical subsystem groups (exact contract of `19_diffusion_ts` §4.3). | **Unconditional joint `WindowAxial` bridge** (~20–50 NFE total vs SBBTS's `1,224` autoregressive NFE; zero single-point `y_0` restriction; 1 run benchmarks against SBBTS + 11 `P01` models). |
| **Optional Diagnostic: Synthetic Heston (`L=252, d=2`)** | Clean `4,000` train / `1,000` held-out test simulated Heston trajectories (`seed`-fixed Inverse-Gaussian scheme) | `W = 252` (log-returns $(\Delta \log S_t, \Delta \log v_t)$ with $S_0=v_0=1$); $m \equiv \mathbf{1}^{252}$ | `p = 0`; `q = 2` continuous (`log_ret_S`, `log_ret_v`); `D` = trading day `t/252` | Train-only standardized / quantile-normal continuous codec; single coupled block `{log_ret_S, log_ret_v}` so DISB jointly models leverage correlation $\rho$ and volatility-of-volatility $\xi$ without fixing Brownian quadratic variation. | **Unconditional joint `WindowAxial` bridge** (~30–50 NFE total vs SBBTS's `15,372` NFE = **>300× faster sampling**); directly tests whether non-autoregressive Direct–Inverse recoupling recovers stochastic volatility $(\xi, \rho)$ without Bass stretch approximation. |
| **Optional Diagnostic: S&P 500 433-Asset Returns (`2010–2021`)** | Strict chronological `Train 2010–2018 (2,263)` / `Val 2019–2020H1 (377)` / `Test 2020H2–2021 (380)` (`W`-day embargo) | `W = 64` or `252`; $m \equiv \mathbf{1}^W$ | `p = 0`; either direct `q = 433` assets OR clean train-only `m = 14` PCA factors (`q = 14`) matching `decompostion.py`; `D` = relative step `0..W-1` (+ day-of-week/month harmonics) | Train-only heavy-tail-preserving quantile/student-t or standardized continuous codec; blockwise recoupling groups by market sector or PCA factor cluster `{PC1} \| {Cluster 1} \| {Cluster 0}` (preserving cross-cluster dependence that SBBTS breaks by fitting 3 independent cluster models + i.i.d. GMM residuals!). | **Unconditional joint synthesis** (or **frozen DISB + Alg. 11 SMC** / paired conditional next-day return forecasting); natively models cross-factor and temporal dependencies jointly without SBBTS's lag-1 `-0.075` ACF artifact. |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`SBBTS, Dataset, Task`) | Verdict | Strict Evidence (`file:line`) & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **`(SBBTS, Heston 2D Stochastic Volatility L=252 — Sec. 5.1, Fig. 2, Table 3)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Complete self-contained pipeline in `utils/data_generation.py:12–121`, `models/{encoder_only,sbbts_model}.py`, `training/training_sbbts_dsbm.py`, `diffusion_dsbm.py`, `run_heston.py`, and `utils/get_params.py:116–256` (`18/18` AST pass, `0` custom CUDA ops, `0` external data). Requires documented fixes: (1) fix bare relative imports (`models/sbbts_model.py:7`, `training/training_sbbts_dsbm.py:8`); (2) fix `shade=True` in `utils/get_params.py:239–244` (`seaborn >= 0.14`) and wire MLE call/save into `run_heston.py`; (3) guard `clean_memory` (`training_sbbts_dsbm.py:161`) for non-CUDA and add RNG seeds; (4) harmonize `M_simu=4000, N_pi=60, nhead=32, n_layers=2` (`run_heston.py:15,44–45,62`) vs Paper Table 2/App. B (`5000, 50, 16, 1`); (5) in clean variant, fix `no_grad()`/frozen `model_prev` (`training_sbbts_dsbm.py:94–105`), inference causal mask (`encoder_only.py:77`), train-only `scale`, and add quantitative $W_1$/KS metrics. *(Note: `SBTS` baseline curve must be sourced from `31_robust_sbts`.)* |
| **`(SBBTS, S&P 500 433-Asset PCA/Cluster Generation & Quality Plots — App. C.2.1 & C.2.4, Figs. 5–7)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(Figs. 5–7 only; **Table 4 VaR/ES is `BLACK_BOX_AVOID`**)* | Raw `data/training_data.csv` (`3020×434`, SHA-256 `cf0a671c...`, ascending, 0 NaNs), `data_augmentation/decompostion.py`, `augmentation_experiments.ipynb` (Cells 5–12), `run_augmentation.py`, and `utils/plot_metrics.py` all exist. Requires fixes: (1) remove dead BNPP import `gmlab_projects` (`run_augmentation.py:6`) and fix bare relative imports (`sbbts_model.py:7`, `training_sbbts_dsbm.py:8`); (2) align `.pkl` vs `.npy` cluster paths (`run_augmentation.py:15` vs Cell 8) and generate all 3 clusters (`c{1,2,3}_synth.npy` missing); (3) fix `utils/plot_metrics.py:106` (`len_` bug plotting only 3 windows per cluster in Fig. 6); (4) harmonize train-only PCA `m=14` (Cell 7) vs paper's `m=16`; (5) fix `training_sbbts_dsbm.py:94–105` live-gradient bug. **Table 4 (`VaR`/`ES`/`Ann.Ret`/`Ann.Std` vs `SBTS`) has zero code in repo.** |
| **`(SBBTS, S&P 500 Downstream TabICL Forecasting & Augmentation — Sec. 5.2, Tables 1 & 5, Figs. 3–4)`** | **`BLACK_BOX_AVOID`** | **Zero TabICL training, evaluation, or baseline code exists in `alexouadi/SBBTS`:** no `tabicl` dependency or script, no `22`-day episode block sampler, no weighted BCE loss, no `Zero-Shot` / `Real` / `Real + Noise` ($\lambda=0.5$) / `SBBTS` 5-seed runner, no `Accuracy`/`Log Loss`/`ROC AUC`, no Fig. 3/4 scripts, and no Riondato bootstrap Sharpe CI (Table 5). Furthermore, `make_path_dataframe` (`create_features.py:73–160`) produces `99.6%` NaNs (`252/253` days) on 252-day features for length-253 synthetic paths, `trading_strat` (`lines 289–293`) contradicts Paper Sec. 5.2.4's `1/d` PnL with L1 normalization, Table 1 misprints `Std Daily Return (%)` off by 10×, App. C.2.5 misstates split length as `420` (actual `377`/`380`), and Table 5 concedes the Sharpe improvement is **not statistically significant**. |
| **`(SBBTS, External Baselines in Paper: SBTS in Fig. 2 & Table 4; TabICL Zero-Shot / Real / Real+Noise in Table 1)`** | **`BLACK_BOX_AVOID`** *(via `alexouadi/SBBTS` repo)* | Zero baseline code exists in `alexouadi/SBBTS`. Source `SBTS` from audited repo `31_robust_sbts` (`alexouadi/SBTS@b42c0d72`); TabICL baselines are completely unimplemented. |
| **`(SBBTS Core Algorithm Adapted to Shared Pipeline P01_uncond_ts_w24)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(optional Category D competitor, not a published paper table)* | Pure-PyTorch `ScoreNN` + `training_sbbts_dsbm` + `generate_dsbm` accept arbitrary `(M, W, d)` continuous tensors with zero C++/CUDA build risk; requires a thin `P01` wrapper fixing the 5 verified core bugs (`sbbts_model.py:7`, `training_sbbts_dsbm.py:8,94–105,146,161`, `encoder_only.py:77`, train-only scaling, and empirical $X_{t_0}$ sampling). |
