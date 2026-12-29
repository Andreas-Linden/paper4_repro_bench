# Paper Audit: FlowTS (`20_flowts`)

* **Paper ID:** `20_flowts` (Category C, Roster #20)
* **Title:** *FlowTS: Time Series Generation via Rectified Flow*
* **arXiv Version Audited:** `arXiv:2411.07506v3` (`cs.LG`, secondary `cs.AI`; v1: `2024-11-12`, v3: `2025-02-08`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed prior to GitHub inspection; Stages 2–5 verified against official repository `UNITES-Lab/FlowTS` (`1ec35fb1d3d89d91a1607a9f949a515347d54c8c`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2411.07506v3.pdf`, `tex_src/main2.tex`, `tex_src/abstract.tex`, `tex_src/introduction.tex`, `tex_src/relatedwork.tex`, `tex_src/framework.tex`, `tex_src/experiment.tex`, `tex_src/conclusion.tex`, `tex_src/appendix.tex`, `tex_src/refs.bib`, and `tex_src/fig/*`). No GitHub repositories or external web resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `hu2025flowts`).
* **Authors (10):** Yang Hu\* (Westlake University), Xiao Wang\* (University of Washington), Zezhen Ding\* (`Zezhen DING` in PDF/LaTeX; `Zezhen Ding` in `arxiv_meta.xml`; The Hong Kong University of Science and Technology), Lirong Wu (Westlake University), Huatian Zhang (University of Science and Technology of China), Stan Z. Li (Westlake University), Sheng Wang (University of Washington), Jiheng Zhang (The Hong Kong University of Science and Technology), Ziyun Li† (KTH Royal Institute of Technology), Tianlong Chen† (Department of Computer Science, University of North Carolina at Chapel Hill). (`*` = Equal contribution, `†` = Co-corresponding authors.)
* **Corresponding Authors:** Tianlong Chen (`tianlong@cs.unc.edu`), Ziyun Li (`liziyun2014@gmail.com`).
* **Venue & Formatting Provenance:** Compiled PDF (`2411.07506v3.pdf`, 10 pages: pp. 1–8 main body, pp. 9–10 References, **0 appendix pages**) carries the page-1 footer **`Preprint. Draft version. Comments welcome.`** and arXiv margin stamp `arXiv:2411.07506v3 [cs.LG] 8 Feb 2025`. The LaTeX source loads `icml2025.sty` with `\def\isaccepted{1}` (revealing author identities on a draft preprint rather than indicating ICML 2025 acceptance). Notably, `\input{appendix}` is commented out at `main2.tex:225`, excluding `appendix.tex` (which contained the training algorithm `alg:flowts` and draft duplicate figures with unfilled `\lipsum` placeholder text).
* **Paper-Claimed URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Code Repository (Abstract, p. 1 & `arxiv_meta.xml`):** `https://github.com/UNITES-Lab/FlowTS`
  * **Dataset Source URLs (Section 4.1 Footnotes 1–6, p. 5):**
    * `Stocks`: `finance.yahoo.com/quote/GOOG/history?p=GOOG`
    * `ETTh`: `github.com/zhouhaoyi/ETDataset` (Zhou et al., 2021)
    * `Energy`: `archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction`
    * `fMRI`: `fmrib.ox.ac.uk/datasets/netsim/`
    * `Sines`: `github.com/jsyoon0823/TimeGAN` (Yoon et al., 2019)
    * `Mujoco`: `github.com/google-deepmind/dm_control`
    * `Solar` (used in Table 3, Fig. 6, Fig. 7c): **No URL and omitted from Section 4.1 Datasets.**
  * **Baseline Repositories:** None cited by URL in the paper.
* **Abstract Provenance Check (`arxiv_meta.xml` vs. `2411.07506v3.pdf`):** Identical text word-for-word (both carry the metric-swap error reporting Discriminative scores `0.019` and `0.011` as "context FID scores" and claiming `2.7e-4` as MuJoCo 70% previous best).

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * FlowTS is a continuous-time **ODE-based Rectified Flow** model (Liu et al., 2022) transporting standard isotropic Gaussian noise $Z_0 \sim \pi_0 = \mathcal{N}(0, I)$ to target multivariate continuous time series $Z_1 = X_{1:\ell} \sim \pi_1$ directly in raw/normalized continuous sequence space $\mathbb{R}^{\ell \times d}$ (no latent VAE encoder or discrete tokenization).
  * **Linear Interpolation Path (Section 3.2, p. 3):** $Z_t = t Z_1 + (1 - t) Z_0$ for $t \in [0, 1]$.
  * **Velocity Field ODE (Eq. 3):** $\frac{dZ_t}{dt} = v(Z_t, t)$, with neural velocity predictor $G_\theta: \mathbb{R}^{\ell \times d} \times [0, 1] \to \mathbb{R}^{\ell \times d}$.
  * **Training Objective (Eqs. 4–5):** Unconstrained MSE velocity regression along linear paths:
    $$\mathcal{L} = \mathbb{E}_{t \sim \text{Logit-Normal}}\bigl[\|(Z_1 - Z_0) - G(Z_t, t)\|^2\bigr],$$
    where $t$ is drawn from a Logit-Normal distribution citing Esser et al. (2024) (Stable Diffusion 3). **The Logit-Normal $(\mu, \sigma)$ parameters are NOT specified in the compiled PDF** (even the uncompiled `alg:flowts` in `appendix.tex` leaves $\mu, \sigma$ symbolic).
  * **Task Scope:** Supports **unconditional generation**, **conditional forecasting**, and **conditional imputation**. Does **not** perform time-series classification.
* **Backbone Architecture (Section 3.4 & Figure 3, pp. 4–5):**
  * **Base Structure:** Encoder–decoder Transformer (Vaswani et al., 2017) with $N$ encoder blocks and $M$ decoder blocks, following **Diffusion-TS** (Yuan & Qiao, 2024). Takes noisy state $Z_t$ and scalar timestep $t$ through an `Embedding` layer to output predicted drift/velocity $v_t$.
  * **Trend & Seasonality Decomposition (inherited from Diffusion-TS):** Decoder head branches into a `Projection Layer` feeding parallel `Trend Synthetic Layer` (`Trend`) and `Fourier Synthetic Layer` (`Seasonality`), alongside a feed-forward residual branch decomposed via `⊖` into `Residual` and `Mean` (note: Figure 3 omits an outgoing arrow from `Mean` to $v_t$).
  * **Attention Register Tokens (Darcet et al., 2023):** Learnable persistent global memory tokens concatenated (`⊕`) to sequence tokens before self-attention in encoder/decoder blocks and before decoder cross-attention (Fig. 3).
    * Disclosed counts (Section 4.1, p. 5): **4 register tokens** for sequence length `24`; **128 register tokens** for sequence length `256` (and Table 4 ablation). Register counts for lengths `64`, `128`, and `192` (`Solar 168 -> 24`) and for `MuJoCo` conditional imputation are **NOT specified**.
  * **Rotary Position Embedding (RoPE, Su et al., 2024):** Applied multiplicatively (`⊗`) to Query and Key representations in encoder/decoder self-attention (Fig. 3).
    * Disclosed base frequency (Section 4.1, p. 5 & Table 4): **`50k`** (the explicit rotation formula $\theta_i = 50000^{-2(i-1)/d}$ appears only in commented-out `framework.tex` L260–265, absent from the compiled PDF). Whether RoPE is applied to concatenated register tokens or only sequence tokens is ambiguous in Figure 3.
* **Sampling & Training-Free Conditioning Mechanism (Section 3.3, Algorithms 1–2, pp. 3–4):**
  * **Adaptive Power Schedule:** Non-uniform time grid $t_i = (i / N)^k$ with $k \in (0, 1]$ ($k = 1$ recovers uniform spacing). Small $k < 1$ places larger jumps near $t = 0$ (claimed "exploration") and denser steps near $t = 1$ (claimed "exploitation").
  * **Unconditional Generation (Algorithm 1, p. 3):** Deterministic forward Euler ODE integration from $\hat{\mathbf{Z}}_0 \sim \mathcal{N}(0, \mathbf{I})$ at $t_0 = 0$: for $i = 0, \dots, N-1$, sets $t_{i+1} = ((i+1)/N)^k$, evaluates $\hat{\mathbf{v}}_{t_i} = G_\theta(\mathbf{Z}_{t_i}, t_i)$ *(hat omitted in Alg. 1)*, and updates $\hat{\mathbf{Z}}_{t_{i+1}} = \hat{\mathbf{Z}}_{t_i} + (t_{i+1} - t_i)\hat{\mathbf{v}}_{t_i}$.
  * **Training-Free Conditional Generation — Forecasting & Imputation (Algorithm 2, p. 4):** Reuses the unconditionally trained $G_\theta$ with a binary observation mask $\mathbf{M} \in \{0, 1\}^{\ell \times d}$ (forecasting masks the prefix $1 \dots m$; imputation masks arbitrary observed positions). Starts from $\hat{\mathbf{Z}}_1 \sim \mathcal{N}(0, \mathbf{I})$; for each $i = 0, \dots, N-1$:
    1. $t_i = (i / N)^k$;
    2. Draws **fresh independent Gaussian noise** $\mathbf{Z}_0 \sim \mathcal{N}(0, \mathbf{I})$;
    3. Overwrites observed entries: $\hat{\mathbf{Z}}_1 = \hat{\mathbf{Z}}_1 \odot (1 - \mathbf{M}) + \mathbf{Z}_1 \odot \mathbf{M}$;
    4. Re-interpolates to $t_i$: $\hat{\mathbf{Z}}_{t_i} = t_i \hat{\mathbf{Z}}_1 + (1 - t_i)\mathbf{Z}_0$;
    5. Predicts velocity $\hat{\mathbf{v}}_{t_i} = G_\theta(\hat{\mathbf{Z}}_{t_i}, t_i)$ and performs a **single-step jump to $t = 1$**: $\hat{\mathbf{Z}}_1 = \hat{\mathbf{Z}}_{t_i} + (1 - t_i)\hat{\mathbf{v}}_{t_i}$.
    * *Important methodological note:* Unlike Algorithm 1 (deterministic ODE), Algorithm 2 is a **stochastic iterative re-noising / projection loop** (resembling RePaint / SDEdit-style resampling in rectified flow coordinates), NOT a deterministic ODE solver. Moreover, at $i = 0$, $t_0 = 0$ completely discards $\hat{\mathbf{Z}}_1$ and observed $\mathbf{Z}_1 \odot \mathbf{M}$ in step 4 ($\hat{\mathbf{Z}}_0 = \mathbf{Z}_0$), and after the last step $i = N-1$, $\hat{\mathbf{Z}}_1$ is returned without re-enforcing the observation mask $\mathbf{M}$.
* **NFE & Parameter Count:**
  * **Parameter count & architectural dimensions:** **NOT reported anywhere in the compiled PDF.** Layer counts ($N, M$), hidden/embedding dimension, feed-forward dimension, number of attention heads, dropout, batch size, learning rate, optimizer schedule, and training iterations per dataset are all omitted, deferred only to *"closely follow the Diffusion-TS experimental setup, using the same hyperparameters, including batch size, attention heads, learning rate (AdamW), training iterations, etc."* (Section 4.1, p. 5). *(Commented-out runtime table caption at `experiment.tex:497` mentions `learning rate = 1e-3`, `QK-norm disabled`, `Attention-RoPE enabled`, and `200 inference steps`, none of which appear in the compiled PDF.)*
  * **NFE (Function Evaluations per Sample):** Exact $N$ and $k$ used to produce Tables 1, 2, and 4 are **NOT disclosed** in the compiled PDF. Sweeps visible in figures show:
    * Unconditional efficiency sweeps on Energy: $N \in \{30, 100, 200\}$ (Fig. 4) and $N \in \{1, 2, 4, 8, 16, 32\}$ (Fig. 5).
    * Conditional benchmarks (Table 3 / Fig. 7): Headline MuJoCo imputation results (`6.53e-5` / `0.07e-3` at 70%; `1.35e-4` / `0.14e-3` at 80%) are achieved at **`N = 100, k = 0.03125`**, and the headline Solar forecasting result (`MSE = 213`) requires **`N = 800, k = 0.03125`** (Fig. 7c).

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (4 Tables Total — All in Section 4 Main Body; 0 Appendix Tables)

All 4 compiled tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (**57 data rows total**):

| Table # | CSV File | Rows | PDF Location | LaTeX Label | Contents & Key Notes |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | 29 | Sec. 4, p. 6 | `tab:unconditional` | Unconditional 24-length benchmark: 4 metrics (`Discriminative`, `Predictive`, `Context-FID`, `Correlational`, all Lower Better) × 7 models (+ `Original` under `Predictive`) × 6 datasets (`Sines`, `Stocks`, `ETTh`, `MuJoCo`, `Energy`, `fMRI`). Values in `mean±.sd`. |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | 12 | Sec. 4.3, p. 7 | `tablelong` | Unconditional Long-term benchmark on **`ETTh` only**: 4 metrics × 3 lengths (`64`, `128`, `256`) × 7 models. Values in `mean ± sd`. |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | 13 | Sec. 4.3, p. 7 | `tab:combined_results` | Conditional benchmark: `Solar Forecasting (168 -> 24)` (MSE) and `Mujoco Imputation` (`Missing(70 %)`, `Missing(80 %)`, MSE in `1e-3`). 13 models; missing cells verbatim `--`; no SDs reported. |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | 3 | Sec. 4.4, p. 8 | `tab:ablation_study` | Ablation study of FID (`Context-FID` in text; Lower Better) on `ETTh` and `Energy` for `Base model`, `+Rope`, `+Rope +Register` (RoPE 50k, 128 register tokens; sequence length unspecified). |

* **Boldface Highlight Audit (Tables 1–4):**
  * **Table 1:**
    * *Discriminative:* `FlowTS` bolded on all 6 datasets (all lowest).
    * *Predictive:* `FlowTS` bolded on `Sines (0.092±.000)`, `Stocks (0.036±.000)`, `ETTh (0.118±.005)`, `Energy (0.250±.000)`, `fMRI (0.099±.000)`; `Diffusion-TS` bolded on `MuJoCo (0.007±.000)`, `Energy (0.250±.000)`, `fMRI (0.099±.000)`. **Bolding inconsistency on `Stocks`:** `Diffusion-TS` achieves an exact tie `0.036±.000` with `FlowTS` yet is **not bolded**, whereas both models are bolded on the exact ties for `Energy` and `fMRI`. *(Reference row `Original` is unbolded throughout, including `0.090±.001` on `fMRI`.)*
    * *Context-FID:* `FlowTS` bolded on `Sines`, `Stocks`, `ETTh`, `MuJoCo`, `Energy`; `Diffusion-TS` bolded on `fMRI (0.105±.006)` vs. `FlowTS (0.128±.009)`. All lowest.
    * *Correlational:* `Diffusion-TS` bolded on `Sines (0.015±.004)` (tie on mean with `FlowTS 0.015±.006`, broken by smaller SD) and `Stocks (0.004±.001)` (`FlowTS 0.012±.011`, behind both `Diffusion-TS` and `DiffTime 0.006±.002`); `FlowTS` bolded on `ETTh`, `MuJoCo`, `Energy`, `fMRI`.
  * **Table 2:** `FlowTS` bolded on 11/12 cells; `Diffusion-TS` bolded on `ETTh Discriminative (Length 256)` (`0.060 ± 0.030` vs. `FlowTS 0.081 ± 0.022`). All bolding matches table minima.
  * **Table 3:** `FlowTS` bolded on all 3 columns (`2.13e2`, `0.07`, `0.14`). All lowest.
  * **Table 4:** `+Rope +Register` bolded on both `ETTh` (`0.1981 ± 0.0073`) and `Energy` (`0.1173 ± 0.0134`). Both lowest.

* **Uncompiled / Commented-Out Tables in `tex_src/experiment.tex` (Excluded from Compiled PDF & CSVs):**
  1. **Omitted `Energy` Long-Term Benchmark (`experiment.tex` L67–122):** An earlier two-dataset version of Table 2 contained both `ETTh` and `Energy` across lengths `64`, `128`, and `256`. On the commented-out `Energy` half, **`FlowTS` lost to `Diffusion-TS` on 9 of 12 cells** — all 3 Discriminative rows (`0.131/0.301/0.404` vs. `0.078/0.143/0.290`), all 3 Predictive rows (`0.250/0.249/0.247` vs. `0.249/0.247/0.245`), Context-FID 128 (`0.100` vs. `0.087`), and Correlational 128 & 256 (`0.521/0.391` vs. `0.451/0.361`) — winning only Context-FID 64 (`0.058` vs `0.135`), Context-FID 256 (`0.083` vs `0.126`), and Correlational 64 (`0.534` vs `0.672`). This entire `Energy` block was commented out prior to arXiv v3 compilation without disclosure.
  2. **Commented-Out Inference Runtime Table (`experiment.tex` L495–554, 3 layout variants):** Reports total execution time for 200 inference steps (`Base`, `+RoPE`, `+RoPE +Register`) on length-24 (`Stocks`, `fMRI`, `ETTh`, `Sines`) and length-256 (`ETTh`, `Energy`), showing `+RoPE +Register` adds ~14–18% runtime overhead at length 256 (`223.49 → 263.06` on ETTh; `360.65 → 411.71` on Energy).
  3. **Empty 24-Length Ablation Skeleton (`experiment.tex` L574–595):** Unfilled placeholder for `w/o Attention Register`, `w/o Rope`, `w/o Logistic Normal` across all 6 datasets on Discriminative & Predictive scores.

#### Compiled Figures (8 Figures Covering 15 Image Files + 19 Unused Assets = 34 Files in `tex_src/fig/`)

Full visual inspection, caption/text claim separation, and exact vector-calibrated curve extractions are documented in [`figures_paper.md`](figures_paper.md):
* **Figure 1** (`pipe002.png`, p. 1): Illustrative 3D evolution comparison (DDPM vs. Rectified Flow).
* **Figure 2** (`pipe001.png`, p. 3): FlowTS Unconditional Training & Conditional Sampling schematic (omits Unconditional Sampling as `...`).
* **Figure 3** (`model.pdf`, p. 5): Encoder–Decoder Transformer architecture diagram (`Encoder Bolock` / `Decoder Bolock` typos; `Mean` lacks arrow to `v_t`).
* **Figure 4** (`train-infer-fid.pdf`, p. 5): Energy FID vs. Train Epochs (`2500–25000`, omitting `17500`) across $N \in \{30, 100, 200\}$.
* **Figure 5** (`timefid.pdf`, p. 6): Energy Context-FID vs. Inference time (s) across $N \in \{1, 2, 4, 8, 16, 32\}$ (reveals FlowTS is 9.1% slower per step at `2.282 s/step` vs. `2.091 s/step` with exact `2.000×` step doubling, while dominating the FID–time Pareto frontier).
* **Figure 6** (`forcast.png`, p. 7): Qualitative Solar `168 -> 24` single-channel trace.
* **Figure 7(a–c)** (`missing_rate_0.7_visualization.pdf`, `missing_rate_0.8_visualization.pdf`, `forcast_vis.pdf`, p. 8): Conditional MSE sweeps over $k \in \{2^{-5}, \dots, 2^0\}$ and $N$ on MuJoCo 70%/80% and Solar forecasting (reveals headline Solar MSE `213` requires $N = 800$ NFEs and non-monotonic U-shaped $k$ curves at lower $N$).
* **Figure 8(a–f)** (`{pca_visualization_*_with_box, tsne_visualization_*, kernel_density_visualization_*}.png`, p. 8): PCA, t-SNE, and KDE embeddings for FlowTS vs. Diffusion-TS on an **unspecified dataset/length**, with unexplained magenta boxes in PCA and separate t-SNE projections.

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (6 Described in Section 4.1 + 1 Undescribed Dataset Used in Section 4.3)

| Dataset | Category (Paper) | Paper Citation & Claimed Source URL | Tasks Evaluated | Seq. Lengths Reported | Dimensions / Sample Counts in Paper |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stocks** | Real-world | `finance.yahoo.com/quote/GOOG/history?p=GOOG` | Unconditional (Table 1) | `24` | **Not stated** |
| **ETTh** | Real-world | Zhou et al. (2021), `github.com/zhouhaoyi/ETDataset` | Unconditional short/long (Tables 1–2), Ablation (Table 4) | `24`, `64`, `128`, `256` (Table 4 unspecified) | **Not stated** |
| **Energy** | Real-world | `archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction` | Unconditional short (Table 1), Efficiency (Figs. 4–5), Ablation (Table 4) | `24` (Figs. 4–5 & Table 4 unspecified) | **Not stated** |
| **fMRI** | Simulation | `fmrib.ox.ac.uk/datasets/netsim/` | Unconditional (Table 1) | `24` | **Not stated** |
| **Sines** | Simulation | Yoon et al. (2019), `github.com/jsyoon0823/TimeGAN` | Unconditional (Table 1) | `24` | **Not stated** |
| **MuJoCo** (`Mujoco`) | Simulation | `github.com/google-deepmind/dm_control` | Unconditional (Table 1), Imputation 70% & 80% (Table 3, Fig. 7a–b) | `24` (imputation length **not stated**) | **Not stated** |
| **Solar** | *(Omitted from Sec. 4.1)* | **No URL or dataset citation** (protocol defers to Alcaraz & Strodthoff, 2022b; Tashiro et al., 2021) | Conditional Forecasting (Table 3, Fig. 6, Fig. 7c) | `168 -> 24` (window `192` in Fig. 6) | **Not stated** |

#### Data Preprocessing, Normalization & Post-Processing

* **Completely UNSPECIFIED in the compiled PDF.** The paper provides no details on feature scaling/normalization (e.g., MinMax `[0, 1]`, `[-1, 1]`, or z-score standardization), inverse-scaling before MSE/metric computation, missing-value handling in raw data, sliding-window extraction/stride, sub-sampling of `ETTh` (ETTh1 vs. ETTh2) or `fMRI` (`sim4` etc.), or post-processing/clipping of generated outputs (e.g., non-negativity clamping on `Solar`). Everything is deferred silently to *"closely follow the Diffusion-TS experimental setup"* (Section 4.1, p. 5) and *"following the practices in (Alcaraz & Strodthoff, 2022b) and (Tashiro et al., 2021)"* (Section 4.3, p. 7).

#### Split Topology & Authors' Exact Motivation

* **Split Topology:** **UNSPECIFIED in the compiled PDF.**
  * The paper states **no** train/validation/test split ratios, **no** chronological vs. random-window partition rule, **no** sliding-window stride/overlap disclosure (creating a major potential window-overlap leakage risk across train/test splits if inherited from TimeGAN/Diffusion-TS conventions), and **no** disclosure of whether conditional imputation/forecasting models (Table 3) were trained strictly on a training split disjoint from test windows or trained on overlapping sequences.
  * For unconditional evaluation (`Discriminative`, `Predictive`, `Context-FID`, `Correlational`), the paper does not state whether metrics compare synthetic samples against the training set or a held-out test set.
* **Authors' Exact Motivation for Split Topology:** **None stated.** The authors do not discuss or motivate data splitting anywhere in the manuscript; they rely solely on delegation sentences:
  * Section 4.1 (p. 5): *"For a fair comparison, we closely follow the Diffusion-TS experimental setup, using the same hyperparameters, including batch size, attention heads, learning rate (AdamW), training iterations, etc."*
  * Section 4.3 (p. 7): *"To demonstrate the effectiveness of FlowTS, we benchmarked it on the Solar and Mujoco datasets, following the practices in (Alcaraz & Strodthoff, 2022b) and (Tashiro et al., 2021)."* and *"We further evaluated FlowTS on the imputation task using the MuJoCo dataset (Table 3), following the setup in (Alcaraz & Strodthoff, 2022a)."*
* **Stage 2 Verification Priority:** Checking actual train/test split construction, window stride, scaling fit scope, and whether unconditional/conditional evaluation leaks test windows is a top priority once repository inspection begins.

#### Evaluation Protocol

* **Unconditional Metrics (Section 4.1, p. 5; following Diffusion-TS, Yuan & Qiao, 2024):**
  1. **Discriminative Score** (Yoon et al., 2019; lower is better): Post-hoc 2-layer LSTM binary classifier distinguishing real vs. synthetic sequences (error $|0.5 - \text{acc}|$, formula not explicitly written).
  2. **Predictive Score** (Yoon et al., 2019; lower is better): Train-on-Synthetic, Test-on-Real (TSTR) 2-layer LSTM next-step predictor evaluated by MAE.
  3. **Context-FID** (Jeha et al., 2022; lower is better): Fréchet Inception Distance computed on contextual time-series representations (pretrained encoder/TS2Vec architecture and training protocol not specified in text).
  4. **Correlational Score** (Liao et al., 2020; lower is better): Cross-correlation matrix discrepancy between real and synthetic data (exact L1/L2 norm definition not written).
* **Conditional Metrics (Section 4.3, p. 7):**
  * **Solar Forecasting (`168 -> 24`):** Raw-scale **MSE** over the 24-step forecast horizon (lower is better; Table 3 reports e.g. `2.13e2`). Whether MSE is computed from a single sample per test window or averaged over multiple conditional draws (e.g., mean of $K$ samples) is **not specified**.
  * **MuJoCo Imputation (`Missing(70 %)`, `Missing(80 %)`):** **MSE** scaled by `1e-3` (lower is better). Exact masking pattern (pointwise random vs. block missing) and number of samples per test instance are **not specified**.
* **Replicates, Seeds & Hardware:**
  * **Number of runs / random seeds:** **NOT reported anywhere in the paper.** Tables 1, 2, and 4 report `mean ± SD` without stating the number of seeds/trials (or whether SD reflects training seeds, generation draws, or post-hoc LSTM evaluation retries). Table 3 and Figures 4, 5, and 7 report single point estimates with **no standard deviations or confidence intervals**.
  * **Baseline numbers provenance:** Paper does not disclose whether baseline rows in Tables 1–3 were copied verbatim from Yuan & Qiao (2024) / Alcaraz & Strodthoff (2022) or re-executed locally (e.g., `DiffTime` appears in Tables 1–2 without even being introduced or cited in Section 4.1 or `refs.bib`, strongly suggesting table copy-over from Diffusion-TS — to be verified in Stage 2).
  * **Hardware / compute environment:** **NOT reported** (GPU type, CPU, RAM, PyTorch version, and number of generated samples timed in Fig. 5 are all omitted).

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Local Paper Files)

1. **Metric-Swap Error Repeated Across Abstract, Introduction, and Conclusion (`0.019` and `0.011`):**
   * Abstract (p. 1), Introduction Contributions (p. 2), Conclusion (p. 8), and `arxiv_meta.xml` all claim FlowTS achieves **"context FID scores of 0.019 and 0.011 on Stock and ETTh datasets (prev. best: 0.067, 0.061)"** (and Conclusion says *"FID scores of 0.019 (Stock) and 0.011 (ETTh)"*).
   * In Table 1 (p. 6), `0.019` (vs. `0.067`) and `0.011` (vs. `0.061`) are **Discriminative Scores**, NOT Context-FID! Actual Context-FID in Table 1 is **`0.015 ± .003`** on Stocks (prev. best: `TimeGAN 0.103 ± .013`, `Diffusion-TS 0.147 ± .025`) and **`0.024 ± .001`** on ETTh (prev. best: `Diffusion-TS 0.116 ± .010`).
2. **Wrong Previous-Best Claim on MuJoCo 70% Imputation (Abstract, Section 4.3, & Figure 7a):**
   * Abstract (p. 1: *"prev. best 2.7e-4"*), Section 4.3 (p. 7: *"compared to Diffusion-TS (0.00027)"*), and Figure 7(a) (`Previous SOTA: 2.70e-04`) all treat `Diffusion-TS (0.27e-3)` as the previous best, ignoring **`CSDI (0.24e-3)`** listed two rows above it in Table 3 (a `70.8%` reduction from `0.24` to `0.07`, or `72.8%` using Fig. 7a's `6.53e-5`, not `74.1%` vs. `0.27`).
3. **Headline Conditional Results Contradict "Eliminating Iterative Steps" Claim (Figure 7c):**
   * Abstract (p. 1), Introduction (p. 1), and Conclusion (p. 8) motivate FlowTS against diffusion models' *"hundreds to thousands of drift function evaluations"* and claim FlowTS *"eliminat[es] iterative steps"*. Yet Figure 7(c) reveals that FlowTS's headline Table 3 Solar MSE (`213`) requires **`N = 800` NFEs** (at $k = 0.03125$), and **`N = 10, 100,` and `200` ALL fail to beat Diffusion-TS (`375`) at any $k$**. Similarly, MuJoCo 70%/80% headlines require **`N = 100` NFEs** (`N = 10` loses to baselines by 2–10×).
4. **Cross-Length & Arithmetic Misreads of Tables 1 and 2 in Section 4.3 Prose (p. 7):**
   * *Table 2 ETTh Discriminative:* Claims *"improves by up to 83% over the second-best method (e.g., 0.010 vs. 0.060 for length 64)"* — **`0.060` is Diffusion-TS at length 256** (where FlowTS *loses* at `0.081`!), not length 64 (where Diffusion-TS is `0.106`, a `90.6%` reduction).
   * *Table 2 ETTh Context-FID:* Claims *"up to 88% lower (e.g., 0.039 vs. 0.423 for length 64)"* — **`0.423` is Diffusion-TS at length 256** (length 64 is `0.631`, a `93.8%` reduction; `0.039` vs `0.423` is `90.8%`, not `88%`).
   * *Table 2 ETTh Correlational:* Claims *"up to 61% improvement (e.g., 0.025 vs. 0.064 for length 256)"*, comparing only against `Diffusion-TS (0.064)` while overlooking that **`TimeVAE` (`0.046` at len 256, `0.054` at len 128, `0.067` at len 64)** is the true second-best method across all three lengths (`45.7%` improvement over `0.046`, not `61%`).
   * *Table 1 Short-Term Unconditional:* Claims Discriminative *"reduces error by up to 50% (e.g., 0.005 vs. 0.006 on Sines)"* (`0.005` vs `0.006` is `16.7%`, whereas ETTh is `82.0%` and Stocks `71.6%`); Context-FID *"up to 33% (e.g., 0.009 vs. 0.013 on MuJoCo)"* (`30.8%`, while Stocks is `85.4%`/`89.8%` and FlowTS *loses* on fMRI `0.128` vs `0.105`); Correlational *"up to 15% (e.g., 0.938 vs. 1.411 on fMRI)"* (`33.5%`, while FlowTS *loses* on Stocks `0.012` vs `0.004`/`0.006`).
5. **Undisclosed Omission of Unfavorable Long-Term `Energy` Benchmark (`experiment.tex` L67–122):**
   * The LaTeX source contains a full commented-out `Energy` long-term block (`64, 128, 256`) where `FlowTS` lost to `Diffusion-TS` on **9 of 12 cells** (including all 3 Discriminative and all 3 Predictive rows). The compiled Table 2 retains only `ETTh` (where FlowTS wins 11/12 cells) without mentioning `Energy` long-term performance.
6. **Table 4 Ablation Mismatch & Incomplete Factorial Design (p. 8):**
   * Table 4 uses `128` register tokens (associated with 256-length in Section 4.1) without specifying sequence length, yet its `+Rope +Register` Context-FID (`0.1981 ± 0.0073` on ETTh; `0.1173 ± 0.0134` on Energy) matches **none** of Table 1 (`0.024`, `0.031`), Table 2 (`0.039`, `0.128`, `0.302`), or commented-out Energy-256 (`0.083`). Moreover, it omits the `+Register` (without RoPE) ablation arm, preventing isolation of register-only gains.
7. **Figure 5 Per-Step Latency & Exact `2.000×` Timing Scaling (`timefid.pdf`, p. 6):**
   * Caption/text claim FlowTS outperforms Diffusion-TS in *"both accuracy and sampling speed"*, yet vector extraction of `timefid.pdf` shows FlowTS is **9.1% slower per fixed step** (`2.282 s/step` vs. `2.091 s/step`; faster only at equal target FID). Furthermore, every doubling of $N \in \{1, 2, 4, 8, 16, 32\}$ scales the plotted X-axis time by exactly `2.0000×` with zero jitter or fixed overhead, indicating linear extrapolation $N \times t_{\text{step}}$.
8. **False Monotonicity Claim for Adaptive $k$-Selection (Section 4.4 vs. Figure 7):**
   * Section 4.4 claims *"as $k$ decreases, the MSE loss also decreases"*, directly contradicted by Figure 7(a–c), where `N=10` (all panels), `N=100` (Solar), and `N=200` (Solar) exhibit sharp **U-shaped** curves that worsen substantially at small $k$.
9. **Algorithm 1 & 2 Mathematical, Notation & Prose Discrepancies (pp. 3–4):**
   * *Alg. 1:* Typos `\hat{\mathbf{Z}}0` (missing subscript), `\hat{\mathbf{v}}_{t{i}}` (missing subscript), and `G_\theta(\mathbf{Z}_{t_i}, t_i)` (missing hat on $\mathbf{Z}$).
   * *Alg. 2:* At $i = 0$, $t_0 = 0$ nullifies $\hat{\mathbf{Z}}_1$ and observed values $\mathbf{Z}_1 \odot \mathbf{M}$ in line 6 ($\hat{\mathbf{Z}}_0 = \mathbf{Z}_0$); after $i = N-1$, $\hat{\mathbf{Z}}_1$ is returned from the Euler jump without re-applying observation mask $\mathbf{M}$. Section 3.3 prose (p. 4) misdescribes line 8 as *"same as the unconditional generation to estimate the $\hat{Z}_{t+1}$ at next timestep $t+1$"*, whereas line 8 actually jumps to $t = 1$ ($\hat{\mathbf{Z}}_1 = \hat{\mathbf{Z}}_{t_i} + (1 - t_i)\hat{\mathbf{v}}_{t_i}$) and line 4 resamples fresh noise $\mathbf{Z}_0$ at every iteration.
10. **Table 1 Tie-Bolding Inconsistency (`Stocks` Predictive Score):**
    * `FlowTS` (`0.036±.000`) is bolded while `Diffusion-TS` (`0.036±.000`) is left unbolded, unlike the exact ties on `Energy` (`0.250±.000`) and `fMRI` (`0.099±.000`) where both are bolded.
11. **Missing Baseline Name, Missing Citations & Missing Dataset Entry (Section 4.1 & Table 3):**
    * Section 4.1 claims *"comparing with six baseline models"* but lists only **5** (`Diffusion-TS`, `TimeGAN`, `TimeVAE`, `Diffwave`, `CotGAN`), omitting **`DiffTime`**, which appears in Tables 1–2 and has **no entry in `refs.bib`**.
    * `Solar` is absent from Section 4.1 Datasets and has no citation/URL.
    * Nine conditional baselines in Table 3 (`GP-copula`, `TransMAF`, `TLAE`, `RNN GRU-D`, `ODE-RNN`, `NeuralCDE`, `Latent-ODE`, `NAOMI`, `NRTSI`) are never cited in the compiled text (despite entries sitting unused in `refs.bib`).
12. **Figure 3 Architecture Diagram Defects & Attribution Clash (`model.pdf`):**
    * Typos `Encoder Bolock`, `Decoder Bolock`, truncated `Add &`; `Mean` block has no outgoing arrow into $v_t$; caption colors `Trend` and `Fourier Synthetic Layers` green as *"novel additions"* despite Section 3.4 crediting them to Diffusion-TS.
13. **Figure 8 Unlabeled Dataset, Unexplained Zoom Boxes & Separate t-SNE Fits (`tsne`, p. 8):**
    * Neither caption nor text identifies the dataset or sequence length; PCA panels display an unexplained magenta rectangle (remnant of removed `*_zoomed.png` assets); t-SNE panels show incompatible `Original` (red) point clouds (non-shared projections); KDE panels use mismatched axis ticks (`0.2–0.7` / `0–5` vs. `0.3–0.7` / `0–6`) and clipped titles; all FlowTS filenames retain legacy name `FM-TS`.
14. **Figure 4 Terminology Clash & Missing Checkpoint (`train-infer-fid.pdf`):**
    * X-axis/caption say `Train Epochs` / *"sampling epochs"* while Section 4.2 calls them `training iterations`; no checkpoint is plotted at `17500`.
15. **Editorial, Structural & Bibliography Defects:**
    * Duplicated word *"Specifically, Specifically,"* (Section 4.1, p. 5); commented-out `\input{appendix}` drops the training algorithm (`alg:flowts`) from the published PDF; Section 4.4 prose misattaches *"with missing ratios of 0.7 and 0.8"* to Solar forecasting and switches notation from $N$ to $N_s$; `refs.bib` contains duplicate entries (`alcaraz2022diffusion` & `alcaraz2022diffusionbased`, `kong2020diffwave` & `kong2021diffwaveversatilediffusionmodel`, `song2020score` & `song2021scorebased`), unfilled placeholder `Accessed: DATE` in `klingai2024`, and literal `{\&}` math-escaped punctuation in `tamir2024conditional`.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Licensing, File Tree, Dependencies & Static AST Check

The official repository was inspected locally in read-only mode (no edits to repo files):

| Field | Verified Value (`file:line` / git metadata) |
| :--- | :--- |
| **Official GitHub URL** | `https://github.com/UNITES-Lab/FlowTS` *(legacy `https://github.com/unites-lab/fmts` 301-redirects to `UNITES-Lab/FlowTS`)* |
| **Branch & Commit SHA (`HEAD`)** | `main` @ `1ec35fb1d3d89d91a1607a9f949a515347d54c8c` (single squashed commit: `2025-02-03 10:01:52 -0600`, Tianlong Chen, `"Update README.md"`, 70 files, 44,901 insertions) |
| **License** | **MIT License** at `FMTS/LICENSE:1–21` with unfilled placeholder copyright **`Copyright (c) 2024 XXX`** (no root `LICENSE` file) |
| **Release Completeness** | Root `README.md:1` has 1 line (`FlowTS: Time Series Generation via Rectiﬁed Flow`); `FMTS/README.md:1–4` explicitly admits incomplete release: *"See run.sh, a self-contained script (train/evaluation/visualization) for solar forecsting. We will release all the experiments code in a week."* — **no follow-up commits were ever pushed.** |
| **Upstream Fork Lineage** | **Direct fork of `Y-debug-sys/Diffusion-TS`** — explicitly acknowledged in `FMTS/run.sh:2` and `FMTS/Models/interpretable_diffusion/transformer.py:12`; retains verbatim Diffusion-TS artifacts including `FMTS/Data/readme.md:1–48`, `FMTS/Utils/imputation_utils.py:35` (`label='Diffusion-TS'`), and committed `FMTS/Models/interpretable_diffusion/__pycache__/gaussian_diffusion.cpython-38.pyc` (alongside 16 other `.cpython-38.pyc` bytecode files). |
| **Static AST Verification** | **`23 / 23` `.py` files pass `ast.parse` with 0 syntax errors** (`python3 -B`, Python 3.9.6). |

* **Complete Repository File Tree (70 files total; 23 `.py`, 10 `.yaml`, 17 committed `.cpython-38.pyc`, 8 data files, 2 `.png`, 10 docs/logs/scripts):**
  * Root: `README.md`
  * `FMTS/`: `LICENSE`, `README.md`, `requirements.txt`, `run.sh`, `main.py`, `run.py`, `solar_nips.py`, `log.txt`, `solar_nips_0.png`, `solar_nips_1.png`
  * `FMTS/Config/`: `config.yaml`, `energy.yaml`, `etth.yaml`, `fmri.yaml`, `mujoco.yaml`, `mujoco_sssd.yaml`, `sines.yaml`, `solar.yaml`, `solar_update.yaml`, `stocks.yaml`
  * `FMTS/Data/`: `build_dataloader.py`, `readme.md`, `mujoco_test.npy`, `datasets/{ETTh.csv, energy_data.csv, stock_data.csv, fMRI/sim{1..4}.mat}`
  * `FMTS/Models/interpretable_diffusion/`: `FMTS.py`, `transformer.py`, `model_utils.py` *(plus stale `__pycache__/gaussian_diffusion.cpython-38.pyc`)*
  * `FMTS/Models/ts2vec/`: `ts2vec.py`, `utils.py`, `models/{dilated_conv.py, encoder.py, losses.py}`
  * `FMTS/Utils/`: `context_fid.py`, `cross_correlation.py`, `discriminative_metric.py`, `predictive_metric.py`, `imputation_utils.py`, `io_utils.py`, `masking_utils.py`, `metric_utils.py`, `Data_utils/{real_datasets.py, mujoco_dataset.py, sine_dataset.py}`

* **FATAL REPOSITORY BLOCKER — ENTIRE `engine/` PACKAGE IS MISSING:**
  * `FMTS/main.py:6–7` executes `from engine.logger import Logger` and `from engine.solver import Trainer`, and `FMTS/solar_nips.py:8` executes `from engine.solver import Trainer`.
  * **Zero `engine/` directory or files exist anywhere in `UNITES-Lab/FlowTS@1ec35fb1`.**
  * Consequently, **BOTH `FMTS/main.py` AND `FMTS/solar_nips.py` (invoked by `FMTS/run.sh:22`) crash immediately with `ModuleNotFoundError: No module named 'engine'`.** Because `engine/solver.py` (`Trainer`) is omitted, the entire training loop, optimizer (`AdamW` + `hucfg_lr` override vs. YAML `base_lr: 1.0e-5`), LR scheduler, EMA update (`ema-pytorch`), checkpoint save/load (`milestone`), and `Trainer.restore(...)` conditional-sampling wrapper are **absent from the repository**.

* **Dependencies, Device Portability & Build Risks (`FMTS/requirements.txt:1–15`, `FMTS/run.sh:4–8`):**
  * **Pinned packages (`FMTS/requirements.txt:1–15`):** `torch==2.0.1`, `einops==0.6.0`, `ema-pytorch==0.2.1`, `matplotlib==3.6.0`, `pandas==1.5.0`, `scikit-learn==1.1.2`, `scipy==1.8.1`, `seaborn==0.12.2`, `tqdm==4.64.1`, `dm-control==1.0.12`, `dm-env==1.6`, `dm-tree==0.1.8`, `mujoco==2.3.4`, `gluonts==0.12.6`, `pyyaml==6.0`. (`FMTS/run.sh:4` notes Python `3.8.10` tested and line 8 hardcodes `/opt/anaconda3/envs/torch1.8/bin`.)
  * **Missing / broken dependencies:**
    1. **`tensorflow` is OMITTED from `requirements.txt`**, yet `FMTS/run.py:128`, `FMTS/Utils/discriminative_metric.py:22–23`, and `FMTS/Utils/predictive_metric.py:20–22` require TensorFlow with **legacy TF 1.x compat graph API (`tensorflow._api.v2.compat.v1`, `tf1.nn.rnn_cell.GRUCell`, `tf1.nn.dynamic_rnn`, `tf1.Session`)**, incompatible with modern TF $\ge 2.16$ / Python 3.12+.
    2. **`numpy` is unpinned**, and `FMTS/Models/ts2vec/utils.py:62` uses removed `dtype=np.bool` (crashes on NumPy $\ge 1.24$ if `data_dropout` is called).
    3. `FMTS/Utils/metric_utils.py:158–159` calls `sns.distplot` (removed in Seaborn $\ge 0.14$).
  * **Zero custom C++/CUDA extensions:** Pure PyTorch (`torch.fft.rfft`, `torch.polar`, `torch.view_as_complex`).
  * **Hardcoded `.cuda()` calls (no CPU / MPS support without patching):** `FMTS/main.py:92`, `FMTS/Models/interpretable_diffusion/FMTS.py:57, 66, 118, 125, 131`, `FMTS/Models/interpretable_diffusion/transformer.py:203, 284` (`self.freqs_cis.cuda()`), and `FMTS/Utils/context_fid.py:23` (`device=0`).

---

### 2.2 Data Loaders, Committed Datasets, Scaling Scope, Splits & Leakage Audit (All 7 Datasets)

| Dataset | Committed File & Exact Verified Shape | Loader & Config (`file:line`) | Actual Split Topology & Seed | Scaling Scope & Leakage Diagnosis |
| :--- | :--- | :--- | :--- | :--- |
| **`Stocks`** | `FMTS/Data/datasets/stock_data.csv` — **3,685 rows × 6 cols** (`Open, High, Low, Close, Adj_Close, Volume`) | `CustomDataset` (`real_datasets.py:13–170`), `stocks.yaml:28–60` | **`NO_HOLDOUT_POPULATION`** (`proportion: 1.0`, `seed: 123`, `3,662` stride-1 `w=24` windows; `test_dataset` has `proportion: 0.9` unused in uncond) | `MinMaxScaler.fit(data)` on **100% of raw series** (`real_datasets.py:137–138`) → `[-1, 1]`. Uncond evaluated 100% in-sample (`run.py:46`). Conditional `proportion: 0.9` shuffles stride-1 windows *before* split (`lines 116–123`) → **severe window-overlap + scaler leakage**. |
| **`ETTh`** (`ETTh1`) | `FMTS/Data/datasets/ETTh.csv` — **17,420 rows × 8 cols** (`date` dropped at `real_datasets.py:134–135` → **7 numeric cols** `HUFL..OT`) | `CustomDataset` (`real_datasets.py:13–170`), `etth.yaml:27–59` | **`NO_HOLDOUT_POPULATION`** (`proportion: 1.0`, `seed: 123`; `17,397` / `17,357` / `17,293` / `17,165` stride-1 windows for `w=24/64/128/256`) | Same full-series `MinMaxScaler.fit` (`lines 137–138`) + 100% in-sample eval (`run.py:34, 54, 63, 71`). Note: `main.py:46, 81` defaults `--long_len=0`, corrupting `24 -> 0` if `--long_len` is omitted! |
| **`Energy`** | `FMTS/Data/datasets/energy_data.csv` — **19,735 rows × 28 cols** (`Appliances..Tdewpoint, rv1, rv2`) | `CustomDataset` (`real_datasets.py:13–170`), `energy.yaml:28–60` | **`NO_HOLDOUT_POPULATION`** (`proportion: 1.0`, `seed: 123`, `19,712` stride-1 `w=24` windows) | Full-series `MinMaxScaler.fit` + 100% in-sample eval (`run.py:31`). **Duplicate-column Predictive Score leakage:** `rv1 == rv2` verified verbatim (row 1: `13.2754331571`, row 19735: `34.1188505874`); `predictive_metric.py:103–105` predicts last col `dim-1` (`rv2`) from `0..dim-2` (containing identical `rv1`)! |
| **`fMRI`** | `FMTS/Data/datasets/fMRI/sim4.mat['ts']` — **10,000 rows × 50 cols** *(also commits unused `sim1..3.mat`)* | `fMRIDataset` (`real_datasets.py:172–187`), `fmri.yaml:28–60` | **`NO_HOLDOUT_POPULATION`** (`proportion: 1.0`, `seed: 123`, `9,977` stride-1 `w=24` windows) | Full-series `MinMaxScaler.fit` (`real_datasets.py:184–186`) + 100% in-sample eval (`run.py:37`). |
| **`Sines`** | Generated on-the-fly (`num=10,000, w=24, d=5`) | `SineDataset` (`sine_dataset.py:12–144`), `sines.yaml:28–58` | **`NO_HOLDOUT_POPULATION`** (`seed: 123`, `10,000` independent waves) | `freq ~ U(0, 0.1)`, `phase ~ U(0, 0.1)`, **unit amplitude** (`lines 94–98`, contradicting Sec. 4.1 *"different frequencies, amplitudes, and phases"*), scaled `[0,1] -> [-1,1]`; evaluated 100% in-sample (`run.py:43`). |
| **`MuJoCo`** (Uncond `w=24`) | Generated on-the-fly via `dm_control.suite.load('hopper', 'stand')` (`num=10,000, w=24, d=14`) | `MuJoCoDataset` (`mujoco_dataset.py:12–150`), `mujoco.yaml:28–58` | **`NO_HOLDOUT_POPULATION`** (`seed: 123`, `10,000` trajectories) | `MinMaxScaler.fit` on all `10,000` trajectories (`lines 89–90`), evaluated 100% in-sample (`run.py:40`). Note: if `period='test'` runs without passing `scalar`, test fits its own independent scaler (`lines 42–44`). |
| **`MuJoCo`** (Cond Imputation `70%/80%`) | `FMTS/Data/mujoco_test.npy` — **`(2000, 100, 14)` `float32`** (values in `[0.0397, 2.1814]`); **NO `mujoco_train.npy`** | `Config/mujoco_sssd.yaml:1–25` (**NO `dataloader` block**); **ZERO script references either file** | **UNSPECIFIED / MISSING IN REPO** (neither training data nor masking/imputation runner exists) | **Completely unverified** — orphaned `mujoco_test.npy` and `mujoco_sssd.yaml` (`seq_length: 100, d=14, max_epochs: 12000`) have no calling script. |
| **`Solar`** (Cond Forecasting `168 -> 24`) | Downloaded via GluonTS `get_dataset('solar_nips')` (`solar_nips.py:17–21`): `data_grouper(dataset.test)[0]['target'].T` → `(7177, 137)` | `FMTS/solar_nips.py:1–109`, `FMTS/run.sh:11–24`, `Config/solar_update.yaml:1–25` *(unused `solar.yaml` has `feature_size: 128`)* | **Chronological prefix + 1 SINGLE TEST WINDOW:** `train = data[:6912, :]` → **`36` non-overlapping 192h windows** (`line 52`, `bs=18`); `73h` gap (`6912..6984`); `test = data[6985:, :]` → **shape `(1, 192, 137)`** (1 single 24h forecast window!). **UNSEEDED.** | **Clean train-only `MinMaxScaler`** (`lines 26–29`: fit on `train`, transform `test`), inverse-transformed before raw MSE (`lines 80, 85, 87`). **Extreme single-window variance & reproduction failure:** authors' own committed `FMTS/log.txt:1` gives **`MSE = 331.05`** (not claimed `213`!). |

---

### 2.3 Model Code Forensic Audit (`FMTS.py`, `transformer.py`, `model_utils.py`, `Config/*.yaml`)

1. **ATTENTION REGISTER TOKENS ARE COMPLETELY COMMENTED OUT (DEAD PARAMETERS):**
   * `transformer.py:181–182` (`FullAttention.__init__`) and `transformer.py:258–260` (`CrossAttention.__init__`) hardcode **`self.regi_num = 128`** for EVERY dataset and sequence length (never `4` for length 24 as claimed in Section 4.1!) and instantiate `self.register` (and `self.register_2`).
   * **However, EVERY register concatenation and slicing operation in `forward()` is commented out:**
     * `FullAttention.forward()`: `# x = torch.cat([self.register.repeat(x.shape[0],1,1), x], 1)` (`transformer.py:186`) and `# y = y[:,self.regi_num:,:]` (`line 220`).
     * `CrossAttention.forward()`: `# x = torch.cat([self.register...])` (`line 265`), `# encoder_output = torch.cat([self.register_2...])` (`line 267`), and `# y = y[:,self.regi_num:,:]` (`line 303`).
   * Result: **Attention Registers are 100% inert in the shipped codebase**, contributing zero computation and zero gradients (only `57,344–196,608` unused dead weights).
2. **UNDISCLOSED RESIDUAL QK-RMSNorm IN EVERY ATTENTION LAYER:**
   * `transformer.py:171–172, 194–195` (`FullAttention`) and `transformer.py:248–249, 278–279` (`CrossAttention`) unconditionally apply `k = self.k_norm(k) + 0.1*k` and `q = self.q_norm(q) + 0.1*q` using `RMSNorm` (`model_utils.py:189–198`). This is never disclosed in the paper (and contradicts commented-out `experiment.tex:497` claiming `QK-norm disabled`).
3. **RoPE WIRING CONTRADICTS FIGURE 3 AND IS DISABLED IN SELF-ATTENTION BY DEFAULT & IN `run.sh`:**
   * `FullAttention.forward()` (`transformer.py:202–205`): RoPE (`theta=50000`, `line 177`) runs **only** if `int(os.environ.get('hucfg_attention_rope_use', '-1')) == 1` — **OFF by default**, and explicitly disabled in `FMTS/run.sh:16` (`export hucfg_attention_rope_use=-1`).
   * `CrossAttention.forward()` (`transformer.py:284–286`): RoPE (`theta=50000`, `line 254`) is **unconditionally applied** without checking `hucfg_attention_rope_use` — the exact opposite of Figure 3 (which drew RoPE on Encoder/Decoder self-attention and omitted it from Decoder cross-attention).
   * Additional Figure 3 mismatches: `DecoderBlock` (`transformer.py:400, 437`) uses unmasked bidirectional `FullAttention` (not `Masked Multi-Head Attention`); `Transformer.forward()` (`lines 547–551`) computes `out = self.combine_m(mean) + res_m + trend + self.combine_s(season) + res - res_m` (so `Mean` IS summed into $v_t$, proving Fig. 3's missing arrow from `Mean` is a drawing error); `LearnablePositionalEncoding`, `MovingBlock`, and `SeasonBlock` are unused dead classes.
4. **UNCONDITIONAL SAMPLING (`FMTS.sample`) USES SD3 HYPERBOLIC SHIFT (`alpha=3`), NOT ALGORITHM 1 (`t^k`):**
   * `FMTS.py:38, 59–69` defines `self.alpha = 3` and computes `t_shifted = (1 - (3*t)/(1 + 2*t)).flip(0)` (matching the **commented-out** draft Eq. in `framework.tex:185–196`), ignoring `hucfg_Kscale` completely. Timesteps are scaled by `self.time_scalar = 1000` (`FMTS.py:39, 66, 99, 131`) before `AdaLayerNorm`'s `SinusoidalPosEmb` (`model_utils.py:49–61`). Default NFE is `int(os.environ.get('hucfg_num_steps', '100'))` (`FMTS.py:41`), ignoring YAML `sampling_steps: 200/250`.
5. **TRAINING TIME SAMPLING DEFAULTS TO UNIFORM, NOT LOGIT-NORMAL (`FMTS._train_loss`):**
   * `FMTS.py:86–88`: draws `t = torch.rand(...)` by default; activates standard **`Logit-Normal(0, 1)`** (`torch.sigmoid(torch.randn(...))`) only when `hucfg_t_sampling=logitnorm` is set via environment variable (`run.sh:20`). Loss is pure MSE `F.mse_loss(model_out, z1 - z0)` (`FMTS.py:97–107`; Diffusion-TS's FFT loss is removed).
6. **CONDITIONAL SAMPLING (`FMTS.fast_sample_infill`, `FMTS.py:116–137`) — EXACT ALGORITHM 2 + UNDISCLOSED CLAMPING & BUGS:**
   * Matches Algorithm 2's stochastic iterative re-noising loop: fresh `z0 = torch.randn(shape).cuda()` every step (`line 125`), `t = (i/N) ** float(os.environ['hucfg_Kscale'])` (`lines 121–122`; **crashes with `KeyError` if `hucfg_Kscale` is unset**; at `i=0`, `t=0` discards `target` and `z1`), `zt[partial_mask] = target_t[partial_mask]` (`line 130`), single Euler jump `z1 = zt.clone() + (1 - t) * v` (`line 133`), returns `z1` without re-applying `partial_mask` (`line 137`).
   * **Undisclosed `[-1, 1]` clamping:** Line 134 applies `z1 = torch.clamp(z1, min=-1, max=1)` after every iteration (never mentioned in Algorithm 2 or paper text).
   * **Missing `@torch.no_grad()`:** Unlike `sample()` (`line 51`), `fast_sample_infill()` (`line 116`) has **no `@torch.no_grad()` decorator**, creating a massive autograd graph across 800 steps unless wrapped externally by the missing `Trainer.restore()`.
7. **Exact Per-Dataset Hyperparameters & Parameter Counts (Recovered from `FMTS/Config/*.yaml` + `transformer.py`):**

| Config (`FMTS/Config/*.yaml`) | `W` × `D` | `enc / dec / d_model / heads / ks` | `max_epochs` / `bs` / `ema` | Active Params | Dead Register Params | Total Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sines.yaml` | `24 × 5` | `1 / 2 / 64 / 4 / 1` | `12,000` / `128` / `0.995` | `232,817` | `57,344` | `290,161` |
| `stocks.yaml` | `24 × 6` | `2 / 2 / 64 / 4 / 1` | `10,000` / `64` / `0.995` | `292,086` | `65,536` | `357,622` |
| `etth.yaml` (`w=24/64/128/256`) | `W × 7` | `3 / 2 / 64 / 4 / 1` | `18,000` / `128` / `0.995` | `351k / 366k / 417k / 616k` | `73,728` | `425k–690k` |
| `mujoco.yaml` | `24 × 14` | `3 / 2 / 64 / 4 / 1` | `14,000` / `128` / `0.995` | `358,110` | `73,728` | `431,838` |
| `mujoco_sssd.yaml` *(no dataloader)* | `100 × 14` | `3 / 3 / 64 / 4 / 1` | `12,000` / *(none)* / `0.995` | `505,586` | `98,304` | `603,890` |
| `energy.yaml` | `24 × 28` | `4 / 3 / 96 / 4 / 1` | `25,000` / `64` / `0.995` | `1,137,064` | `159,744` | `1,296,808` |
| `fmri.yaml` | `24 × 50` | `4 / 4 / 96 / 4 / 5` | `15,000` / `64` / `0.995` | `1,403,794` | `196,608` | `1,600,402` |
| `solar_update.yaml` (`run.sh`) | `192 × 137` | `4 / 4 / 96 / 4 / 1` (`pd=0.5`) | `1,000` / `18` / `0.95` | `1,875,169` | `196,608` | `2,071,777` |

*(Note: `FMTS/Config/config.yaml:2` contains a double-dot syntax bug `Models.interpretable_diffusion..FMTS.FM_TS` that fails `instantiate_from_config`. All YAMLs set `base_lr: 1.0e-5`, whereas `FMTS/run.sh:17` overrides `hucfg_lr=3e-4` with comment `## default 1e-3`, consumed inside the missing `engine/solver.py`.)*

---

### 2.4 Evaluation Scripts & Committed Log Forensic Audit (`FMTS/run.py`, `FMTS/Utils/*.py`, `FMTS/log.txt`)

1. **`±` Spreads in Tables 1, 2, 4 Are 95% Student-$t$ CIs Over 5 Evaluator Reruns on ONE Synthetic File (`run.py:11, 78–171`, `metric_utils.py:11–17`):**
   * `FMTS/run.py:11, 29–72` loads a **single** `ddpm_fake_{name}_{len}.npy` and a **single** `*_norm_truth_{len}_train.npy`, running each metric **`iterations = 5`** times (unseeded). Zero multi-seed model training variance is measured.
   * `FMTS/Utils/metric_utils.py:11–17` computes `sigma = scipy.stats.sem(results) * scipy.stats.t.ppf((1 + 0.95) / 2., 5 - 1)` (`≈ 1.242 × sample_SD`), a **95% Student-$t$ confidence-interval half-width** with hardcoded `df = 4`, not standard deviation.
2. **Discriminative & Predictive Metrics Are 1-Layer TF1 GRU (NOT 2-Layer LSTM!):**
   * `FMTS/Utils/discriminative_metric.py:74–76, 100–101` & `FMTS/Utils/predictive_metric.py:52–54, 74–75`: Both use a **single-layer `tf1.nn.rnn_cell.GRUCell(num_units=int(dim/2), activation=tf.nn.tanh)`** with `tf1.nn.dynamic_rnn`, contradicting Paper Section 4.1's claim of *"2-layer LSTM"*.
   * `discriminative_metric.py`: `2,000` Adam steps (`bs=128`), unseeded 80/20 `train_test_divide` (`metric_utils.py:20–52`), returns `|0.5 - acc|`; minor copy-paste bug at `line 69` (`extract_time(ori_data)` instead of `generated_data`).
   * `predictive_metric.py`: `5,000` Adam steps (`bs=128`), predicts **only last column `dim-1`** at `t+1` from `0..dim-2` at `t` with `sigmoid` output (assuming `[0, 1]`), evaluated on `ori_data` (`train_data`) via MAE (`lines 103–132`).
3. **Context-FID (`Utils/context_fid.py:7–32`, `Models/ts2vec/ts2vec.py:10–319`):**
   * Correctly passes `(N, T, D)` (no axis-transposition bug), trains a **fresh unseeded `TS2Vec` encoder from scratch on `ori_data` (`train_data`)** on every iteration (`output_dims=320, hidden_dims=64, depth=10, bs=8, lr=0.001, n_iters=200 if size<=100k else 600`), global max-pools (`encoding_window='full_series'`), and computes Gaussian Fréchet distance (`scipy.linalg.sqrtm`, hardcoded `device=0`).
4. **Correlational Score (`Utils/cross_correlation.py:5–52`, `run.py:97–115`):**
   * Calls `cacf_torch(..., max_lag=1)` (`lines 47, 50`) — computes **lag-0 channel cross-correlation ONLY** (no multi-lag temporal correlation despite Paper Sec. 4.1 claiming *"temporal dependencies"*), takes lower-triangular L1 diff **divided by `10.`** (`line 52`), over 5 random subsamples of size `N // 5` (`run.py:101–107`).
5. **Visualization (`Utils/metric_utils.py:74–172`):**
   * Averages across features (`np.mean(..., axis=1)`, `lines 97–103`), fits `PCA(2)` on `prep_data`, fits `TSNE(2, perplexity=40, n_iter=300)` jointly on `concat(prep_data, prep_data_hat)` (`lines 131–135`, confirming our Stage 1 finding that Fig. 8b and Fig. 8e used incompatible separate t-SNE projections!), and calls deprecated `sns.distplot` (`lines 158–159`).
6. **Committed Solar Execution Log & Plot Contradict Paper Table 3 & Figure 6 (`FMTS/log.txt:1`, `FMTS/solar_nips_1.png`):**
   * `FMTS/log.txt:1` records the authors' own `run.sh` output:
     `solar_nips_forecasting hucfg_num_steps=800 hucfg_t_sampling=logitnorm hucfg_attention_rope_use=-1 hucfg_lr=3e-4 hucfg_Kscale=0.03 331.0546215228122`
   * That committed run achieves **`MSE = 331.05`** — **+55.4% worse than Paper Table 3's claimed `213`** — even at `N=800` steps! Direct visual inspection of `FMTS/solar_nips_1.png` confirms it plots the **exact same ground-truth channel** (`idx=1`, channel `-1` of `solar_nips` window `0`) as Paper Figure 6 (`forcast.png`), but with a visibly different red prediction curve (peak `~67` vs. Fig. 6's `~56`), proving Paper Table 3 / Fig. 6 came from an unrecorded, unseeded different run.
7. **Complete Absence of Scripts:** Zero training/driver scripts for Tables 1–2 (calling `main.py`), Table 3 MuJoCo imputation, Table 4 ablation, Figures 4/5/7/8, or any baseline model.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1: Paper Claim (`arXiv:2411.07506v3`) | Stage 2: Verified Repo Reality (`UNITES-Lab/FlowTS @ 1ec35fb1`) | Exact Evidence (`file:line`) & Severity |
| :--- | :--- | :--- | :--- |
| **1. Code Completeness & Runnable Entry Points** | Abstract p. 1: *"The code is available at https://github.com/UNITES-Lab/FlowTS."* | **Entire `engine/` package (`Trainer`, `Logger`) is MISSING** (`ModuleNotFoundError` on both `main.py` and `solar_nips.py` / `run.sh`). `FMTS/README.md:4` admits only solar script was uploaded (*"will release all the experiments code in a week"* — never happened). Zero scripts for Tables 1–2, MuJoCo imputation, Table 4 ablation, Figs. 4–8, or baselines; `main.py:46, 81, 84` crashes if `--long_len` or `results_folder` unset; `config.yaml:2` has `..FMTS` typo. | `FMTS/main.py:6–7, 46, 81, 84`; `FMTS/solar_nips.py:8`; `FMTS/README.md:1–4`; `FMTS/Config/config.yaml:2` — **CRITICAL BLOCKER** |
| **2. Model Architecture (Registers, RoPE, QK-Norm, Backbone)** | Sec. 3.4, Sec. 4.1, Fig. 3, Table 4: Learnable **Attention Registers** (`4` for `w=24`, `128` for `w=256`); **RoPE (50k)** on self-attention; `Masked Multi-Head Attention` in decoder; `Mean` disconnected in Fig. 3; no QK-Norm (commented `experiment.tex:497` says `QK-norm disabled`). | **Attention Registers (`regi_num=128` hardcoded) are 100% COMMENTED OUT in `forward()`** (inert dead params!). **Residual QK-RMSNorm** (`norm(x)+0.1*x`) is unconditionally active in all attention layers. **RoPE is OFF by default in `FullAttention`** (`hucfg_attention_rope_use=-1`, also `-1` in `run.sh:16`) yet **UNCONDITIONALLY ON in `CrossAttention`** (opposite of Fig. 3!). Decoder uses unmasked `FullAttention`; `Mean` IS summed into output. | `FMTS/Models/interpretable_diffusion/transformer.py:171–222, 248–305, 400, 547–551`; `FMTS/run.sh:16` — **CRITICAL CONTRADICTION** |
| **3. Flow Objective & Sampling Schedules (Algs. 1–2 & NFE)** | Eq. 5: $t \sim \text{Logit-Normal}$. Alg. 1: unconditional Euler on power schedule $t_{i+1} = ((i+1)/N)^k$. Alg. 2: conditional loop with no clamping; Abstract/Intro claim *"eliminating iterative steps"*. | `_train_loss` defaults to **`uniform`** (`logitnorm` only via `hucfg_t_sampling=logitnorm`, $\mu=0, \sigma=1$). Unconditional `FMTS.sample()` uses **SD3 hyperbolic shift (`self.alpha = 3`)**, NOT $t^k$! Conditional `fast_sample_infill()` matches Alg. 2's stochastic re-noising + `t=0` step-0 bug + missing final mask re-application, adds **undisclosed `torch.clamp(z1, -1, 1)`** every step, crashes if `hucfg_Kscale` unset, lacks `@torch.no_grad()`, and `run.sh:12` runs **`N = 800` steps** (`k = 0.03`). | `FMTS/Models/interpretable_diffusion/FMTS.py:38–41, 51–69, 86–88, 116–137`; `FMTS/run.sh:12–20` — **CRITICAL CONTRADICTION** |
| **4. Datasets, Splits, Scaling & Leakage** | Sec. 4.1 & 4.3: 6 datasets listed (`Sines` has varying *"amplitudes"*), `Solar` omitted; split topology, preprocessing, dims & sample counts completely undisclosed (deferred to Diffusion-TS / SSSD / CSDI). | All 6 unconditional benchmarks use **`NO_HOLDOUT_POPULATION` (`proportion: 1.0`, `seed: 123`)** with full-series `MinMaxScaler` fit and **100% in-sample evaluation** (`run.py:30–72`); `Energy` retains duplicate **`rv1 == rv2`** leaking `Predictive Score`; `Sines` has **unit amplitude**; `test_dataset` (`proportion: 0.9`) shuffles stride-1 windows *before* split (95–99% overlap + scaler leakage). `Solar` evaluates on **1 SINGLE 24h test window (`data[6985:]`)** with 36 train windows, unseeded. `MuJoCo` imputation has only orphaned `mujoco_test.npy` `(2000, 100, 14)` and no train data/script. | `FMTS/Utils/Data_utils/real_datasets.py:62–70, 110–140, 184–186`; `sine_dataset.py:94–98`; `FMTS/solar_nips.py:17–53`; `FMTS/Config/*.yaml`; `FMTS/Data/datasets/energy_data.csv` — **HIGH (LEAKAGE & 1-WINDOW EVAL)** |
| **5. Evaluation Metrics & Uncertainty (`mean ± SD`)** | Sec. 4.1: Discriminative & Predictive use **2-layer LSTM**; Correlational measures *"temporal dependencies"*; Tables 1, 2, 4 report `mean ± SD` (seed count unstated); Fig. 8 dataset unlabeled. | Discriminative & Predictive use **1-layer TF1 compat `GRUCell`** (`hidden_dim = int(dim/2)`, `tensorflow` omitted from `requirements.txt`); Predictive predicts **only last col `dim-1`** on `train_data`; Correlational computes **lag-0 only (`max_lag=1`)** divided by `10.`; `±` is a **95% Student-$t$ CI (`df=4`) over 5 unseeded evaluator reruns on 1 synthetic file**, NOT multi-seed SD! `visualization()` averages across features and fits separate joint t-SNEs. | `FMTS/run.py:11, 78–171`; `FMTS/Utils/discriminative_metric.py:74–101`; `predictive_metric.py:52–75, 103–105`; `cross_correlation.py:47–52`; `metric_utils.py:11–17, 97–135`; `requirements.txt:1–15` — **CRITICAL CONTRADICTION** |
| **6. Solar & MuJoCo Conditional Benchmarks vs. Committed Log** | Table 3 & Abstract: Solar `MSE = 213` (vs. `375`); MuJoCo 70% `0.07e-3` (falsely claiming `0.27e-3` prev. best vs. `CSDI 0.24e-3`), 80% `0.14e-3`. | Authors' own committed **`FMTS/log.txt:1`** for `run.sh` (`N=800, k=0.03, lr=3e-4, rope=-1`) reports **`MSE = 331.05` (+55.4% worse than claimed `213`)**; committed `solar_nips_1.png` plots the exact same ground-truth channel as Paper Fig. 6 with a different prediction curve. Zero MuJoCo imputation script exists. | `FMTS/log.txt:1`; `FMTS/run.sh:11–24`; `FMTS/solar_nips_1.png`; `FMTS/Config/mujoco_sssd.yaml` — **CRITICAL NON-REPRODUCTION** |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Head-to-Head Fairness on `P01_uncond_ts_w24` and Conditional Solar / MuJoCo

* **Unconditional `P01_uncond_ts_w24` (`Stocks`, `ETTh1`, `Energy`, `fMRI`, `Sines`, `MuJoCo`, `W = 24`) & Long-Window `ETTh1` (`W = 64/128/256`) — YES (Include FlowTS Core as a Controlled Rectified-Flow Baseline Under a Clean `Trainer`):**
  * Despite the missing `engine/` package and commented-out registers, `FM_TS` (`FMTS.py` + `transformer.py`) cleanly exposes a **rectified-flow velocity field (`v = z_1 - z_0`) on the exact Diffusion-TS encoder–decoder Transformer backbone** (`0.23M–1.40M` active parameters across `P01`).
  * Comparing **DISB (`WindowAxial`)** head-to-head against **FlowTS** and **Diffusion-TS** on Paper 4's canonical `P01_uncond_ts_w24` (`NO_HOLDOUT_POPULATION` for exact literature parity on harmonized `Stocks 3,685`, `ETTh1 17,420`, `Energy 19,735`, `fMRI sim4 10,000`, `Sines 10,000`, `MuJoCo 10,000`) isolates the exact generative-paradigm contrast:
    * **Diffusion-TS:** VP-DDPM stochastic denoising + FFT spectral loss on temporal-only Transformer (`TrendBlock` + `FourierLayer`).
    * **FlowTS:** Straight-line rectified-flow ODE (`Logit-Normal(0,1)`, pure MSE velocity loss, SD3 `alpha=3` Euler sampler) on the same temporal-only Transformer (+ Residual QK-RMSNorm + CrossAttention RoPE, optionally testing uncommented Attention Registers).
    * **DISB (`WindowAxial`):** Continuous Schrödinger bridge with **2D axial temporal–feature attention** (modeling cross-channel dependencies directly rather than collapsing channels into 1D `Conv_MLP` projections) and native mixed-type/active-mask support.
  * **Never copy Paper #20 Tables 1–3 numbers directly** (due to missing `engine/`, dead registers, `SD3 alpha=3` vs. Alg. 1 mismatch, 1-layer GRU vs. claimed 2-layer LSTM, and 5-rerun single-model 95% CI). Always re-train FlowTS cleanly inside Paper 4's unified runner.
* **Conditional `Solar (168 -> 24)` & `MuJoCo (70%/80%)` — NO to `solar_nips.py`'s 1-Window Test Split; YES to Clean Multi-Window Benchmarks:**
  * `solar_nips.py:23–24`'s protocol (**36 train windows, 1 single unseeded 24h test window `data[6985:]`, 1 sample draw, `N=800` NFEs**) is statistically degenerate (proved by the authors' own `log.txt` jumping from `213` to `331.05`). DISB must **NOT** adopt a 1-window test set as a primary benchmark.
  * Instead, benchmark DISB (both paired conditional training and training-free Algorithm 11 SMC) against FlowTS (`fast_sample_infill` wrapped in `torch.no_grad()`, at matched NFE budgets $N \in \{50, 100, 200, 800\}$) on: (1) a **proper multi-window chronological rolling GluonTS `solar_nips` test split** (all rolling 24h evaluation windows, reporting multi-sample CRPS + deterministic mean-prediction MSE), and (2) a **trajectory-disjoint `MuJoCo` `W=100` (`8,000 / 2,000`) split** with train-only scaling and reproducible pointwise/block masks at `70%` and `80%` missingness.

### 4.2 Methodological Flaws & Required Clean-Variant Fixes

1. **Supply Clean, Device-Agnostic `Trainer` Replacing Missing `engine/`:** Wrap `FM_TS` in Paper 4's standardized PyTorch `Trainer` (`AdamW`, explicit `lr`, explicit EMA `0.995` / `0.95`, explicit gradient accumulation `2`, explicit `seed_everything`, CPU/CUDA/MPS device routing replacing all 8 hardcoded `.cuda()`/`device=0` calls, and explicit `torch.no_grad()` around `fast_sample_infill`). Fix `FMTS.py:122` (`hucfg_Kscale` default), `FMTS.py:137` (re-apply `z1[partial_mask] = target[partial_mask]` after final step, and evaluate `~partial_mask` cleanly), and `main.py:46, 81` (`--long_len=0` trap).
2. **Disambiguate Shipped-Code vs. Paper-Faithful FlowTS Variants:** Because Attention Registers are commented out (`transformer.py:186, 220, 265, 267, 303`) and `FullAttention` RoPE is off by default (`line 202`), run and explicitly label **FlowTS-Repo** (exact shipped `transformer.py` + SD3 `alpha=3` Euler) and, if ablating, **FlowTS-Paper** (uncommented registers `4` for `w=24` / `128` for `w=256`, `FullAttention` RoPE enabled, Alg. 1 `t^k` schedule).
3. **Clean Leak-Free Chronological Variant Alongside `P01_uncond_ts_w24`:**
   * Keep `P01_uncond_ts_w24` (`NO_HOLDOUT_POPULATION`, `proportion=1.0`) strictly for **matched literature parity** with Diffusion-TS / TimeGAN / ImagenTime.
   * Pair it with a **clean leak-free chronological holdout variant (`P01_clean`)**: split `Stocks`, `ETTh1`, `Energy`, `fMRI` chronologically (`80%` prefix train / `20%` suffix test) **before** stride-1 windowing (zero timestamp overlap!), fit `MinMaxScaler` strictly on the training prefix, **drop duplicate column `rv2` on UCI `Energy` (`27` features)** to eliminate `Predictive Score` leakage, and evaluate all metrics strictly against held-out test windows.
4. **Clean Multi-Seed Evaluation Protocol:** Train **3–5 independent model seeds** per dataset/method (reporting genuine cross-seed `mean ± SD`, never 5 evaluator reruns with 95% Student-$t$ CI on 1 synthetic file). Replace dead TF 1.x `discriminative_metric.py`/`predictive_metric.py` with Paper 4's deterministic PyTorch 1-layer GRU evaluator (plus multi-lag ACF alongside lag-0 `CrossCorrelLoss` and fixed-seed `(N, W, D)` `TS2Vec` Context-FID).

### 4.3 Exact DISB `WindowAxial` Packing Contract (Head-to-Head vs. FlowTS)

| Pipeline & Dataset | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Design `D` | DISB Encoder Choice & Blockwise Recoupling Grouping | Conditioning Mode (vs. FlowTS `sample` / `fast_sample_infill`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P01_uncond_ts_w24`** (`Stocks`, `ETTh1`, `Energy`, `fMRI`, `Sines`, `MuJoCo`) | `NO_HOLDOUT_POPULATION` (matched lit. parity) + **`P01_clean`** (`80/20` chronological prefix/suffix split before windowing; `8k/2k` disjoint trajectories for `Sines`/`MuJoCo`) | `W = 24` (regular); $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = D` continuous channels (`Stocks: 6`, `ETTh1: 7`, `Energy: 28` [`27` clean dropping `rv2`], `fMRI: 50`, `Sines: 5`, `MuJoCo: 14`); `D` = relative step `0..23` | Train-only `MinMaxScaler` (`[0, 1]` / `[-1, 1]`) for matched `P01` (or robust/quantile codec on `P01_clean`). Full-window `WindowAxial` temporal–feature attention (`1` continuous group; optional correlated channel blocks on `Energy 27` / `fMRI 50`). | **Unconditional** joint `(W, D)` continuous bridge sampling (matched NFE sweeps $N \in \{10, 30, 100\}$ vs. FlowTS `FMTS.sample()`). No SMC needed. |
| **`P01_long` (`ETTh1` Long-Term)** | Same (`NO_HOLDOUT_POPULATION` + `80/20` chronological clean variant) | `W ∈ {64, 128, 256}` (regular); $m \equiv \mathbf{1}^W$ | `p = 0`; `q = 7` continuous (`HUFL..OT`); `D` = relative step `0..W-1` (plus optional hour-of-day sin/cos in clean variant) | Train-only `MinMaxScaler` / z-score continuous codec; axial temporal–feature attention scales cleanly without `Conv1d(W, 2W)` quadratic `proj` blowup (`transformer.py:433`). | **Unconditional** joint `(W, 7)` bridge sampling (directly contrasting `WindowAxial` vs. FlowTS Transformer at `W=64, 128, 256`). |
| **Clean `Solar` Forecasting (`168 -> 24`)** | **Chronological multi-window rolling split** on GluonTS `solar_nips` (`137` stations; **NOT** 1-window `data[6985:]`) | `W = 192` (`168` history + `24` horizon); $m \equiv \mathbf{1}^{192}$ | `p = 0`; `q = 137` non-negative continuous solar outputs; `D` = deterministic diurnal hour-of-day `(sin, cos)` over `192h` | Train-only `MinMaxScaler` (`[0, 1]`, non-negative zero-clamping at nighttime avoiding Fig. 6's spurious nighttime oscillations). Groups: correlated spatial station clusters or full axial attention over `(192, 137)`. | Compare **both** (i) **Direct paired conditional DISB** (`x_{1:168} -> x_{169:192}`) and (ii) **Training-free Algorithm 11 SMC** (unconditional model conditioned at test time, direct apples-to-apples counterpart to FlowTS Alg. 2 `fast_sample_infill` at matched NFEs $N \in \{50, 100, 200, 800\}$). |
| **Clean `MuJoCo` Imputation (`70%` / `80%`)** | **Trajectory-disjoint `ENTITY_HOLDOUT`** (`8,000` train / `2,000` held-out test Hopper trajectories, matching `mujoco_test.npy`) | `W = 100` (regular); $m \equiv \mathbf{1}^{100}$ | `p = 0`; `q = 14` continuous physics state `(7 qpos, 7 qvel)`; `D` = step index `0..99` | Train-only `MinMaxScaler` fitted strictly on the `8,000` train trajectories (never test-fit!). Groups: `{qpos[0..6]} \| {qvel[0..6]}`. | **Training-free Algorithm 11 SMC** on observed mask $\mathbf{M}$ (exact apples-to-apples counterpart to FlowTS Alg. 2 `fast_sample_infill` at $N=10, 100$) + optional mask-conditioned DISB upper bound. |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Model, Dataset, Task`) | Verdict | Exact `file:line` Evidence & Blocker / Fix Summary |
| :--- | :---: | :--- |
| **`(FlowTS, Sines / Stocks / ETTh / MuJoCo / Energy / fMRI, Unconditional w=24 — Table 1)`** *(FlowTS model core only, via clean `Trainer`)* | **`ALMOST_SURELY_REPRODUCIBLE`** *(for standalone FlowTS baseline on `P01`; `BLACK_BOX_AVOID` for out-of-the-box repo execution or verbatim Table 1 numbers)* | Core velocity model (`FMTS/Models/interpretable_diffusion/FMTS.py:12–112`, `transformer.py:1–559`, `model_utils.py:1–219`), 4 raw datasets (`FMTS/Data/datasets/{stock_data.csv, ETTh.csv, energy_data.csv, fMRI/sim4.mat}`), 2 simulators (`sine_dataset.py`, `mujoco_dataset.py`), all 6 YAML configs (`FMTS/Config/{sines,stocks,etth,mujoco,energy,fmri}.yaml`), and evaluator code (`FMTS/run.py`, `FMTS/Utils/*.py`) are present and pass `ast.parse` (`23/23`). **Cannot be rated `FULLY_REPRODUCIBLE` because:** (1) `FMTS/main.py:6–7` crashes immediately on missing `engine/` (`Trainer`, `Logger`); (2) Attention Registers are commented out (`transformer.py:186, 220, 265, 267, 303`), `FullAttention` RoPE is off by default (`line 202`), Residual QK-RMSNorm is silently active (`lines 194–195, 278–279`), `FMTS.sample()` uses SD3 `alpha=3` instead of Alg. 1 `t^k` (`FMTS.py:38, 60–62`), and `_train_loss` defaults to `uniform` (`FMTS.py:86–88`); (3) exact `hucfg_lr`/`hucfg_num_steps`/`hucfg_attention_rope_use` for Table 1 are unrecorded, `main.py:46, 81, 84` breaks if `--long_len`/`results_folder` unset, and `run.py` requires missing TF 1.x `tensorflow`. Reproducible as a clean baseline on `P01` once wrapped in Paper 4's PyTorch `Trainer` and evaluator. |
| **`(FlowTS, ETTh, Unconditional Long-Term w=64 / 128 / 256 — Table 2)`** *(FlowTS model core only, via clean `Trainer`)* | **`ALMOST_SURELY_REPRODUCIBLE`** *(same caveats as Table 1)* | `FMTS/Data/datasets/ETTh.csv` (`17,420 × 7`), `FMTS/Config/etth.yaml`, `FMTS/main.py:57–63, 81` (`replace_value_in_dict(config, 24, long_len)`), and `FMTS/run.py:49–72` all support `w ∈ {64, 128, 256}`. Blocked out-of-the-box by missing `engine/`, commented-out registers (`regi_num=128` dead), undisclosed `hucfg_*` settings, and missing TF1 dependency. Note also that the paper omitted commented-out `Energy` long-term rows where FlowTS lost 9/12 cells to Diffusion-TS (`experiment.tex:67–122`). |
| **`(FlowTS, Solar, Conditional Forecasting 168 -> 24 — Table 3 & Fig. 6)`** | **`BLACK_BOX_AVOID`** *(for reproducing Table 3's `MSE = 213`; `FM_TS.fast_sample_infill` itself can be adapted into a clean multi-window Solar runner)* | Four hard blockers: (1) `FMTS/solar_nips.py:8` immediately crashes on missing `engine.solver.Trainer`; (2) **even the authors' own committed `run.sh` output in `FMTS/log.txt:1` yields `MSE = 331.05`** (+55.4% worse than claimed `213`), and committed `FMTS/solar_nips_1.png` differs from Paper Fig. 6 on the exact same channel; (3) `solar_nips.py:23–24` evaluates on **1 single unseeded 24h test window** (`data[6985:]`, 36 train windows) with `hucfg_attention_rope_use=-1` (`run.sh:16`), commented-out registers, and `N = 800` steps (`run.sh:12`); (4) `FMTS.py:116` omits `@torch.no_grad()` on `fast_sample_infill` and adds undisclosed `torch.clamp(z1, -1, 1)` (`line 134`). |
| **`(FlowTS, MuJoCo, Conditional Imputation Missing 70% & 80% — Table 3 & Fig. 7a–b)`** | **`BLACK_BOX_AVOID`** | **Zero training, masking, or imputation evaluation scripts exist anywhere in the repo.** `FMTS/Config/mujoco_sssd.yaml:1–25` has no `dataloader` block; `FMTS/Data/mujoco_test.npy` (`(2000, 100, 14)`) is unreferenced by any file; no `mujoco_train.npy` is provided; `engine/` is missing; and Paper Abstract/Sec. 4.3/Fig. 7a misstate previous SOTA as `0.27e-3` (`Diffusion-TS`) instead of Table 3's `CSDI (0.24e-3)`. |
| **`(FlowTS, ETTh & Energy, RoPE + Attention Register Ablation — Table 4)`** | **`BLACK_BOX_AVOID`** | **Attention Registers are 100% commented out in `transformer.py:186, 220, 265, 267, 303`**; `CrossAttention` unconditionally applies RoPE (`line 285`) while `FullAttention` defaults RoPE off (`line 202`); undisclosed Residual QK-RMSNorm is active (`lines 194–195, 278–279`); zero ablation script exists; sequence length is unspecified; `+Rope +Register` FIDs (`0.1981` ETTh, `0.1173` Energy) match no other table in the paper; and `+Register`-only arm is absent. |
| **`(All Baselines & Figures: Diffusion-TS, TimeGAN, TimeVAE, Diffwave, DiffTime, Cot-GAN, CSDI, SSSD, GP-copula, TransMAF, TLAE, RNN GRU-D, ODE-RNN, NeuralCDE, Latent-ODE, NAOMI, NRTSI; Figs. 4, 5, 7, 8)`** | **`BLACK_BOX_AVOID`** | **Zero baseline implementations, zero timing/efficiency/sweep/embedding scripts** in `UNITES-Lab/FlowTS@1ec35fb1`; `FMTS/run.py` lacks baseline support; `FMTS/Utils/discriminative_metric.py:100` & `predictive_metric.py:74` hardcode 1-layer TF1 GRU (contradicting paper's "2-layer LSTM"); `FMTS/Utils/metric_utils.py:14` computes 95% Student-$t$ CI over 5 evaluator reruns on 1 synthetic file (not multi-seed SD); `Energy` `rv1 == rv2` leaks Predictive Score; and published Tables 1–3 & Figs. 4–8 contain severe paper-internal contradictions (Stage 1 Anomalies #1–#15). Never copy Paper #20 baseline numbers; re-run open baselines cleanly on `P01`. |
