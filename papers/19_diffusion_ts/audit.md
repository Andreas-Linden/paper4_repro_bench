# Paper Audit: Diffusion-TS (`19_diffusion_ts`)

* **Paper ID:** `19_diffusion_ts` (Category C, Roster #19)
* **Title:** *Diffusion-TS: Interpretable Diffusion for General Time Series Generation*
* **arXiv Version Audited:** `arXiv:2403.01742v3` (`cs.LG`, `cs.AI`; v1: `2024-03-04`, v3: `2024-10-21`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repo `https://github.com/Y-debug-sys/Diffusion-TS` (`main`, commit `566307e6cf2d8095e58de4c6e3a6ae965b69b5b5`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2403.01742v3.pdf`, `tex_src/main.tex`, `tex_src/main.bib`, `tex_src/iclr2024_conference.sty`, and `tex_src/Figures/**/*.pdf`). No GitHub repositories, external websites, or network resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `yuan2024diffusionts`).
* **Authors:** Xinyu Yuan, Yan Qiao (`*` Corresponding author).
* **Emails:** `yxy5315@gmail.com`, `qiaoyan@hfut.edu.cn`.
* **Affiliation:** Hefei University of Technology.
* **Venue & Formatting Provenance:**
  * Compiled PDF (`2403.01742v3.pdf`, 30 pages) carries the official camera-ready header **`Published as a conference paper at ICLR 2024`** (enabled via `\iclrfinalcopy` in `main.tex` L52 and `iclr2024_conference.sty` L88) and arXiv margin stamp `arXiv:2403.01742v3 [cs.LG] 21 Oct 2024`.
  * `arxiv_meta.xml` lists categories `cs.LG` (primary) and `cs.AI`, with no `arxiv:comment` or `arxiv:journal_ref` field; its `<summary>` text matches the compiled PDF abstract verbatim (including the typo `"interpretablity"`).
* **Paper-Claimed Code, Baseline & Dataset URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Code (Page 1 Author Footnote, `main.tex` L37):** `https://github.com/Y-debug-sys/Diffusion-TS` (no license stated in paper).
  * **Baseline Repositories (Appendix G.2, p. 24, `main.tex` L1035–1039):**
    * `TimeGAN`: `https://github.com/jsyoon0823/TimeGAN`
    * `TimeVAE`: `https://github.com/abudesai/timeVAE`
    * `Cot-GAN`: `https://github.com/tianlinxu312/cot-gan`
    * `Diffwave`: `https://diffwave-demo.github.io/`
    * `CSDI` / `DiffTime`: `https://github.com/ermongroup/CSDI`
    * *(Note: No URL is listed for `SSSD`, `TLAE`, `GP-copula`, `TransMAF`, `NRTSI`, `NAOMI`, `Latent-ODE`, `NeuralCDE`, `ODE-RNN`, or `RNN GRU-D`, whose Appendix C.3 results are copied from prior publications.)*
  * **Dataset Links (Appendix G.1 Table 11, p. 24, `main.tex` L1019–1024 — noting displayed text vs `\href` target):**
    * `Sines`: `https://github.com/jsyoon0823/TimeGAN`
    * `Stocks`: displayed `https://finance.yahoo.com/quote/GOOG` (hyperlink target: `https://finance.yahoo.com/quote/GOOG/history?p=GOOG`)
    * `ETTh(1)`: `https://github.com/zhouhaoyi/ETDataset`
    * `MuJoCo`: displayed `https://github.com/deepmind/dm_control` (hyperlink target: `https://github.com/google-deepmind/dm_control`)
    * `Energy`: displayed `https://archive.ics.uci.edu/ml/datasets` (hyperlink target: `https://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction`)
    * `fMRI`: displayed `https://www.fmrib.ox.ac.uk/datasets` (hyperlink target: `https://www.fmrib.ox.ac.uk/datasets/netsim/`)
    * `Solar` (Appendix C.3, p. 17): *"collected from GluonTS (Alexandrov et al., 2020)"* — no URL and omitted from Table 11.

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **Diffusion-TS** is a **non-autoregressive, discrete-time Denoising Diffusion Probabilistic Model (DDPM)** for continuous multivariate time series $X_{1:\tau} \in \mathbb{R}^{\tau \times d}$.
  * **Direct clean-signal ($x_0$) parameterization:** Rather than predicting injected Gaussian noise $\epsilon_\theta(x_t, t)$ as in standard DDPM, Diffusion-TS directly predicts the clean time series $\hat{x}_0(x_t, t, \theta)$ at every diffusion step $t$ (Section 3.3, Eq. 7–8) so that additive seasonal-trend decomposition constraints operate directly in data space.
  * **Forward process & noise schedule:** Standard Gaussian Markov chain $q(x_t \mid x_{t-1}) = \mathcal{N}(x_t; \sqrt{1 - \beta_t} x_{t-1}, \beta_t \mathbf{I})$ with **cosine noise schedule** across all experiments (Appendix C.6, p. 21).
* **Backbone Architecture — Encoder-Decoder Transformer with Deep Decomposition (Sections 3.2, Appendix E, Figures 2 & 13):**
  * **Input Projection & Conditioning:** Noisy input $x_t$ passes through a `Conv 1×1` layer, receives sinusoidal positional encodings, and enters both the sequence Encoder and Deep Decomposition Decoder (Figure 13). Diffusion step $t$ is encoded via transformer sinusoidal positional embedding and injected via **Adaptive Layer Normalization (AdaLN)**: $a_t \mathrm{LayerNorm}(w) + b_t$, where $a_t, b_t$ come from a linear projection of the diffusion embedding (Appendix E, p. 23).
  * **Sequence Encoder ($M$ blocks, $M \in \{1, 2, 3, 4\}$):** Each encoder block contains AdaLN + full multi-head self-attention + residual skip + feed-forward network + residual skip.
  * **Deep Decomposition Decoder ($D$ blocks, $D \in \{2, 3, 4\}$):** Each decoder block $i \in \{1, \dots, D\}$ contains:
    1. A Transformer block with AdaLN, full self-attention, and cross-attention attending to the Encoder output.
    2. A residual FFN stream whose block mean $\mathcal{X}_{tr}^{i,t}$ is subtracted before forwarding the demeaned representation to block $i+1$; the demeaned output of the final block $D$ forms the residual component $R$.
    3. A `Conv 1×1` projection feeding two interpretable synthesis layers (inputs $w_{tr}^{i,t}, w_{seas}^{i,t}$):
       * **Trend Synthesis Layer (Eq. 3):** Polynomial basis regression $V_{tr}^t = \sum_{i=1}^D (\mathbf{C} \cdot \mathrm{Linear}(w_{tr}^{i,t}) + \mathcal{X}_{tr}^{i,t})$, where $\mathbf{C} = [1, c, \dots, c^p]$ with $c = [0, 1, \dots, \tau - 1]^T / \tau$ and small polynomial degree $p$ (text cites *"e.g. $p = 3$"*; exact value per dataset not tabulated).
       * **Fourier Seasonal Synthesis Layer (Eqs. 4–6):** Applies discrete Fourier transform $\mathcal{F}(w_{seas}^{i,t})$, extracts amplitudes $A_{i,t}^{(k)} = |\mathcal{F}(w_{seas}^{i,t})_k|$ and phases $\Phi_{i,t}^{(k)} = \phi(\mathcal{F}(w_{seas}^{i,t})_k)$, selects the **Top-$K$** frequencies $\kappa_{i,t}^{(1)}, \dots, \kappa_{i,t}^{(K)}$ over $k \in \{1, \dots, \lfloor \tau / 2 \rfloor + 1\}$, and reconstructs time-domain seasonality $S_{i,t}$ via inverse cosine synthesis (conjugate-symmetric pair sum). Exact $K$ is **never stated** in the paper.
    4. **Additive Reconstruction (Eq. 7):** $\hat{x}_0(x_t, t, \theta) = V_{tr}^t + \sum_{i=1}^D S_{i,t} + R$, aligning with the additive structural model $x_j = \zeta_j + \sum_{i=1}^m s_{i,j} + e_j$ (Eq. 1).
* **Fourier-Based Reweighted Training Objective (Section 3.3, Eqs. 9–10):**
  * Combines time-domain MSE and frequency-domain FFT MSE weighted by a timestep weight $w_t$:
    $$\mathcal{L}_\theta = \mathbb{E}_{t, x_0}\!\left[w_t \left(\lambda_1 \|x_0 - \hat{x}_0(x_t, t, \theta)\|^2 + \lambda_2 \|\mathcal{FFT}(x_0) - \mathcal{FFT}(\hat{x}_0(x_t, t, \theta))\|^2\right)\right], \quad w_t = \frac{\lambda \alpha_t (1 - \bar{\alpha}_t)}{\beta_t^2},$$
    with $\lambda = 0.01$ (down-weighting small $t$ so the network focuses on noisier steps). Exact values of $\lambda_1$ and $\lambda_2$ are **not specified** in the paper.
* **Optimization & Hyperparameters (Appendix C.6 & Table 8, p. 21):**
  * **Optimizer:** Adam with $(\beta_1, \beta_2) = (0.9, 0.96)$.
  * **LR Schedule:** 500 warmup iterations followed by linear decay starting at `0.0008`.
  * **Architecture Width:** Always `4` attention heads; head dim `16` (`d_model = 64`) for Sines, Stocks, ETTh, MuJoCo; head dim `24` (`d_model = 96`) for Energy, fMRI (corroborated by commented-out `% basic dimension & 64 & 64 & 64 & 64 & 96 & 96` in `main.tex` L840).
  * **Depth & Training Steps (Table 8):** Encoder/Decoder layers `(1,2)` Sines (`12k` steps, BS `128`), `(2,2)` Stocks (`10k`, BS `64`), `(3,2)` ETTh (`18k`, BS `128`), `(3,2)` MuJoCo (`14k`, BS `128`), `(4,3)` Energy (`25k`, BS `64`), `(4,4)` fMRI (`15k`, BS `64`).
  * **Omitted hyperparameters:** Polynomial degree $p$, Fourier Top-$K$ value $K$, loss weights $\lambda_1, \lambda_2$, dropout/weight decay, EMA decay (if any), FFN hidden multiplier, `Conv 1×1` specs, conditional guidance scale $\eta$, multi-step schedule $K[t]$, and long-sequence (`W = 64, 128, 256`) / conditional (`W = 48, 100, 192`) model configs.
* **Conditional Generation Mechanism (Section 3.4 Eq. 12, Appendix D, Appendix F Algorithms 1–2):**
  * **Zero-retraining plug-and-play conditioning:** Uses an unconditionally trained Diffusion-TS model for imputation and forecasting given observed subset $x_a$ and target subset $x_b$.
  * **Reconstruction-guided Langevin sampling (`Diffusion-TS-G`):** Combines gradient guidance on reconstruction consistency $\mathcal{L}_1 = \|x_a - \hat{x}_a\|_2^2$ and posterior fluency regularizer $\mathcal{L}_2 = \|x_{t-1} - \mu(\hat{x}_0, x_t)\|_2^2 / \Sigma$ (weighted by $\gamma = 0.05$, step scale $\eta$) with replace-based conditioning `Replace(x_a, x_{t-1}, t)` (replacing observed entries at each reverse step with forward-noised samples from $q(x_t^{\mathrm{ob}} \mid x^{\mathrm{ob}})$ per Song et al., 2020).
  * **Optimized multi-step schedule (Algorithm 2):** Runs $K[t]$ inner gradient iterations per diffusion step $t$ (more updates at large $t$, fewer at small $t$), with conditional inference steps set to **`200`** and $\gamma = 0.05$ (Appendix C.6, p. 21). *(See Anomalies #3 and #11 regarding sign errors and Algorithm 1 vs 2 inconsistencies.)*
  * **Replace-only ablation (`Diffusion-TS-R`):** Drops gradient guidance and applies only `Replace` at each reverse step (Appendix D, p. 22).
* **Parameter Counts (Tables 7 & 8, p. 21):**
  * `Sines`: **`232,177`** (vs TimeGAN `34,026`, Cot-GAN `40,133`, TimeVAE `97,525`, Diffwave `533,592`)
  * `Stocks`: **`291,318`** (vs TimeGAN `48,775`, Cot-GAN `52,675`, TimeVAE `104,412`, Diffwave `599,448`)
  * `ETTh`: **`350,459`**
  * `MuJoCo`: **`357,214`**
  * `Energy`: **`1,135,144`** (vs Cot-GAN `601,539`, TimeVAE `677,418`, TimeGAN `1,043,179`, Diffwave `1,337,752`)
  * `fMRI`: **`1,382,290`**
* **NFE / Sampling Cost (Table 8, p. 21 & Appendix C.6):**
  * **Unconditional sampling:** `timesteps / sampling steps` = **`500` NFE** (`Sines`, `Stocks`, `ETTh`) or **`1,000` NFE** (`MuJoCo`, `Energy`, `fMRI`), taking `23s–72s` per 2,000 generated samples on a single Nvidia RTX 3090 GPU.
  * **Conditional sampling:** Appendix C.6 sets conditional inference steps to **`200`**, multiplied by the unspecified per-step gradient-update schedule $K[t]$ in Algorithm 2 (each gradient update requires a full forward + backward pass through $\hat{x}_0(x_t, t, \theta)$).
* **Sequence Length & Extrapolation Contract:**
  * Operates on fixed-length sliding windows $\tau$ specified at training time (`24`, `48`, `64`, `100`, `128`, `160`, `192`, `256`), using fixed-length polynomial matrix $\mathbf{C} \in \mathbb{R}^{\tau \times (p+1)}$ and length-$\tau$ DFT. No variable-length padding or arbitrary-horizon extrapolation beyond the trained window $\tau$ is described.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (11 Numbered Tables Total: 2 Main Body + 9 Appendix; Plus 1 Uncaptioned Algorithm Table)

All 11 numbered tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (**11 CSV files, 127 total data rows; 775/775 cells verified programmatically against `main.tex` with 0 mismatches**):

| Table # | CSV File | PDF Location | LaTeX Label | Rows | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 4.4, p. 7 | `tab1` | 25 | Main unconditional `W=24` benchmark: 4 metrics (`Context-FID`, `Correlational`, `Discriminative`, `Predictive`) × 6 models + `Original` Predictive row × 6 datasets (`mean±SD`). Contains verbatim typo `0.111±020` (TimeVAE ETTh Correlational). |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 4.6, p. 9 | `tab` | 11 | Main-body `W=24` ablation: `Discriminative` & `Predictive` × 5 variants (`Diffusion-TS`, `w/o FFT`, `w/o Interpretability`, `w/o Transformer`, `ε-prediction`) + `Original` × 6 datasets (header spells `Mujoco`). Identical subset of Table 9. |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | App. C.1, p. 16 | `d_1` | 24 | Long-term unconditional benchmark: `ETTh` & `Energy` × 4 metrics × lengths `64, 128, 256` × 6 models (`mean±SD`). Contains verbatim typo `0.251.±.000` (DiffTime Energy Predictive W=128). |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | App. C.3, p. 17 | `imp` | 9 | MuJoCo (`W=100`) imputation MSE (scale `1e-3`, concise bracketed SD over 5 trials) at `70%, 80%, 90%` missing × 9 models (baselines copied from SSSD). |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | App. C.3, p. 18 | `fore` | 6 | Solar forecasting MSE (claimed `168→24`) × 6 models (`GP-copula`, `TransMAF`, `TLAE`, `CSDI`, `SSSD`, `Diffusion-TS`; baselines copied from SSSD). |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | App. C.6, p. 21 | `imp_tune` | 5 | Guidance trade-off sensitivity on MuJoCo (`70%, 80%, 90%` missing, scale `1e-3` omitted from caption) for `γ ∈ {1., 1e-1, 5e-2, 1e-2, 1e-3}`. |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | App. C.6, p. 21 | `pc` | 5 | Trainable parameter count comparison for 5 models (`TimeVAE`, `TimeGAN`, `Cot-GAN`, `Diffwave`, `Diffusion-TS`; `DiffTime` commented out in LaTeX) on `Sines`, `Stocks`, `Energy`. |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | App. C.6, p. 21 | `hyperparameter` | 10 | Diffusion-TS hyperparameters, parameter count, RTX 3090 training time, and sampling time per 2,000 samples across all 6 core datasets. |
| **Table 9** | [`tables_paper/table_9.csv`](tables_paper/table_9.csv) | App. C.7, p. 22 | `tab_a` | 21 | Full 4-metric `W=24` ablation (adds `Context-FID` & `Correlational` to Table 2; header spells `Mujoco`). |
| **Table 10** | [`tables_paper/table_10.csv`](tables_paper/table_10.csv) | App. C.7, p. 22 | `ab_cond` | 5 | Fine-grained decomposition ablation on MuJoCo (`Residual`, `Residual+Season`, `Residual+Trend`, `Season+Trend`, `Diffusion-TS`) at `70%, 80%, 90%` missing (MSE `1e-3` unit omitted from caption). |
| **Table 11** | [`tables_paper/table_11.csv`](tables_paper/table_11.csv) | App. G.1, p. 24 | `dataset` | 6 | Dataset summary (`# of Samples`, `dim`, displayed link & `\href` target) for the 6 core datasets (omits `Solar`). |
| *(Uncaptioned)* | *(not tabular data)* | App. F, p. 24 | `alg` | — | `\begin{table}` wrapper containing `Algorithm 1` (Reconstruction-guided Sampling) and `Algorithm 2` (Optimized Conditional Sampling). |

* **Boldface (Best) & Underline (Second-Best) Highlights Recorded:**
  * **Table 1:** `Diffusion-TS` is **bold** in 23 of 24 dataset×metric cells; the sole exception is `Stocks Context-FID` (`TimeGAN` bold `0.103±.013`, `Diffusion-TS` underlined `0.147±.025`). On `Sines Context-FID`, `Diffusion-TS` (`0.006±.000`) is bold and `DiffTime` (`0.006±.001`) is underlined. On `Sines Predictive`, `Diffusion-TS` (`0.093±.000`) is bold, `TimeVAE`/`Diffwave`/`DiffTime` (`0.093±.000`) are underlined, and `TimeGAN` (`0.093±.019`) is unmarked.
  * **Table 2 & Table 9:** On `fMRI`, **`w/o Transformer`** is bold (best) on `Context-FID` (`0.100±.010`), `Correlational` (`1.061±.041`), `Discriminative` (`0.123±.064`), and tied bold on `Predictive` (`0.099±.000`). On `Predictive Score`, ties are multi-bolded (`Sines` 4-way tie `0.093`; `Stocks` 2-way tie `0.036`; `ETTh` 2-way tie `0.119`; `Energy` 2-way tie `0.250`; `fMRI` 2-way tie `0.099`).
  * **Table 3:** `Diffusion-TS` is bold in 21 of 24 cells; **`TimeVAE`** is bold on all three `ETTh Correlational Score` lengths (`64`: `0.067` vs `0.082`; `128`: `0.054` vs `0.088`; `256`: `0.046` vs `0.064`), where `Diffusion-TS` is underlined 2nd.
  * **Table 4:** `70% Missing`: `CSDI` bold (`0.24(3)`), `Diffusion-TS` underlined (`0.37(3)`). `80% Missing`: `Diffusion-TS` bold (`0.43(3)`), `CSDI` underlined (`0.61(10)`). `90% Missing`: `Diffusion-TS` bold (`0.73(12)`), `SSSD` underlined (`1.90(3)`).
  * **Table 5:** `Diffusion-TS` bold (`3.75e2±3.6e1`), `SSSD` underlined (`5.03e2±1.06e1`).
  * **Table 6:** `70% Missing`: **both** `1e-1` (`0.37(4)`) and `5e-2` (`0.37(3)`) are bolded; `80%` & `90%`: `5e-2` bold (`0.43(3)`, `0.73(12)`).
  * **Table 10:** `Diffusion-TS` bold across all three columns (`0.37(3)`, `0.43(3)`, `0.73(12)`).

#### Compiled Figures (19 Figures Covering 146 Unique PDFs / 148 Calls + 30 Commented-Out PCA Assets + 11 Unused Assets = 187 PDFs)

Full per-figure audit (separating Caption/Text Claims vs direct `read_file` Plot-Read Observations and vector-calibrated MSE tables for Figure 6) is documented in [`figures_paper.md`](figures_paper.md):
* **Main-Body Figures (Figures 1–6, pp. 3–8):** Forward/reverse schematic (Fig. 1), Decoder schematic (Fig. 2), 3-dataset reconstruction & trend/season decomposition demos (Fig. 3), ETTh & Energy t-SNE/KDE vs TimeGAN (Fig. 4), ETTh & Energy conditional imputation/forecasting vs CSDI (Fig. 5), and **empirical conditional MSE plots on ETTh & Energy** (Fig. 6 — vector-calibrated in `figures_paper.md`).
* **Appendix Figures (Figures 7–19, pp. 16–30):** Long-term ETTh t-SNE & PCA for W=24/64/128/256 (Figs. 7–8), Solar forecasting examples (Fig. 9 — plots 120+72 instead of claimed 168+24!), Stock forecasting examples (Fig. 10), **cold-start & irregular training boxplots** (Fig. 11), synthetic disentanglement validation (Fig. 12), full encoder-decoder architecture overview (Fig. 13), full 6×6 t-SNE & KDE grids (Figs. 14–15), and full 28-feature Energy imputation/forecasting grids vs Diffwave (Figs. 16–19).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (6 Core Datasets + 1 Unlisted Forecasting Dataset + 1 Synthetic Disentanglement Dataset)

| Dataset | Type | `# of Samples` (Table 11) | `dim` ($d$) | Paper Description & Claimed Source | Tasks Evaluated |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Sines** | Synthetic | 10,000 | 5 | Independent sinusoids with varying frequencies and phases (TimeGAN repo) | Uncond. `W=24`, Fig. 3 (`~128`), Ablation |
| **Stocks** | Real | 3,773 | 6 | Daily Google (`GOOG`) stock prices, 2004–2019 (Yahoo Finance) | Uncond. `W=24`, Fig. 3, Cold-start, Fig. 10 forecasting (qualitative only), Ablation |
| **ETTh(1)** | Real | 17,420 | 7 | Electricity transformer load & oil temp, Jul 2016–Jul 2018 (ETDataset; text erroneously says *"every 15 minutes"* instead of hourly) | Uncond. `W=24, 64, 128, 256`, Cond. `W=48`, Fig. 3, Cold-start, Ablation |
| **MuJoCo** | Simulated | 10,000 | 14 | Multivariate physics simulation (`dm_control`) | Uncond. `W=24`, Cond. Imputation `W=100` (`70/80/90%`), Tables 6 & 10, Ablation |
| **Energy** | Real | 19,711 | 28 | UCI Appliances energy prediction dataset | Uncond. `W=24, 64, 128, 256`, Cond. `W=48`, Cold-start, Figs. 16–19, Ablation |
| **fMRI** | Simulated | 10,000 | 50 | Causal-discovery BOLD time series simulation (one 50-feature simulation from FMRIB NetSim) | Uncond. `W=24`, Cold-start, Ablation |
| **Solar** *(omitted from Table 11)* | Real | *Not reported* | *Not reported* | Collected from GluonTS (Alexandrov et al., 2020); Appendix C.3 claims `168` conditional + `24` forecast steps | Cond. Forecasting (Table 5, Fig. 9) |
| **Synthetic Disent.** *(App. C.5)* | Synthetic | 2,000 | 2 *(from Fig. 12)* | 160-step series with additive linear trend + seasonal part (formula not stated) | Disentanglement validation (Fig. 12) |

#### Data Preprocessing, Normalization & Masking

* **Normalization / Scaling:** **Completely undocumented in the paper prose.** No scaling formula (MinMax `[0, 1]`, `[-1, 1]`, or Z-score), fit-split scope (global vs train-only), or inverse-transform protocol is stated anywhere in the paper. Visual inspection reveals contradictory scales across figures: Figure 3 (`Origin`/`Output` for Sines, Stocks, ETTh) and Figure 12 span **`[-1, 1]`**; Figures 4, 5, 15, and 16–19 span **`[0, 1]`**; Figures 9 and 10 plot **raw unnormalized scales** (`0–270`, `2200–2850`, `1e6–4.5e6`).
* **Windowing / Stride:** Never explicitly specified in the paper. Note that `Stocks` (`3,773`), `ETTh(1)` (`17,420`), and `Energy` (`19,711`) are single continuous multivariate series (Table 11 reports raw timestep counts as `# of Samples` for those three, vs trajectory counts `10,000` for `Sines`, `MuJoCo`, `fMRI`), implying sliding-window slicing following TimeGAN (stride unstated).
* **Imputation Masking (Section 4.5, p. 8):** For `W = 48` ETTh/Energy imputation, applies **geometric-distribution contiguous block masking** following Zerveas et al. (2021) controlling both missing-segment length and overall missing ratio $r \in \{10\%, 25\%, 50\%, 75\%, 90\%\}$ (exact mean missing-segment length $l_m$ is not stated). Authors' motivation: *"instead of selecting the missing points randomly, since a single missing time point may often be easily predicted from the immediately preceding and succeeding points."* For MuJoCo `W = 100` imputation (Appendix C.3), authors state they repeat SSSD (Alcaraz & Strodthoff, 2022) at `70%, 80%, 90%` missing (random missingness per SSSD, though not restated).
* **Cold-Start & Irregular Training Masking (Section 4.5, p. 9):** Keeps `10%, 25%, 50%, 75%` of data as clean regular training data, removes `10%–20%` of values from the remaining portion, cold-starts Diffusion-TS on the regular subset, imputes the irregular remainder, and continues training on the combined dataset.

#### Split Topology & Authors' Exact Motivation

The paper spans **six distinct experimental regimes**, with critical under-specification of split boundaries:

1. **Short-Term Unconditional Generation (`W = 24`, Tables 1, 2, 9; Figs. 4, 14, 15):**
   * *Claimed protocol:* Section 4.4 (p. 7) states *"we first replicate the experimental setup in Yoon et al. (2019)"* and *"list the results of the 24-length time series generation used in most of the existing related works."*
   * *Motivation:* Standard legacy benchmark comparability with TimeGAN, TimeVAE, and Cot-GAN.
   * *Split ambiguity:* TimeGAN (Yoon et al., 2019) trains unconditionally on 100% of overlapping sliding windows (with no held-out generator test set), whereas Appendix C.6 (p. 21) contains a single global sentence: *"We use 90% of the dataset for training and the rest for testing."* It is **ambiguous** whether `90/10` applies to unconditional `W = 24` or only to conditional tasks, and whether the split is chronological or random window-level.
2. **Long-Term Unconditional Generation (`W = 64, 128, 256`, Table 3; Figs. 7–8):**
   * *Datasets:* `ETTh` and `Energy` only.
   * *Claimed protocol:* Section 4.4 (p. 7): *"We randomly generate 3000 sequences with various lengths (64, 128, 256), then use aforementioned metrics to assess the generation quality of different methods."*
   * *Authors' exact motivation:* Section 1 (p. 1) argues prior RNN-based diffusion models focus only on univariate or short (`W = 24`) series and suffer error accumulation on long ranges; Section 4.4 & Appendix C.1 state `W = 64, 128, 256` tests *"long-term robustness"* and *"performance stability in producting [sic] long multivariate time-series data."*
   * *Split ambiguity:* Window stride, total real window count, whether train/test windows overlap, and whether `W = 64/128/256` models use Table 8's `W = 24` hyperparameters are all unstated.
3. **Conditional Imputation & Forecasting (`W = 48`, Figs. 5–6, 16–19):**
   * *Datasets:* `ETTh` and `Energy`.
   * *Claimed protocol:* Section 4.5 (p. 8) fixes sequence length to **`48`**; imputation evaluates geometric missingness $r \in \{10\%, 25\%, 50\%, 75\%, 90\%\}$; forecasting conditions on the first $w$ continuous points and forecasts the remaining $48 - w$ points for forecast windows $48 - w \in \{6, 12, 24, 36\}$ (i.e., $w \in \{42, 36, 24, 12\}$).
   * *Authors' motivation:* Tests plug-and-play zero-retraining conditional versatility of an unconditionally trained Diffusion-TS model across increasing difficulty/missingness regimes; Appendix C.6 states *"We use 90% of the dataset for training and the rest for testing"* immediately after stating conditional settings (`inference steps = 200, γ = 0.05`).
   * *Split ambiguity:* Chronological vs random 90/10 window split is unstated (if random on overlapping stride-1 windows of length 48 from continuous `ETTh`/`Energy`, test windows would heavily overlap training windows!).
4. **MuJoCo Long-Sequence Imputation (`W = 100`, Tables 4, 6, 10):**
   * *Claimed protocol:* Appendix C.3 (p. 17) states *"we now repeat imputation and forecasting experiments in Alcaraz & Strodthoff (2022) [SSSD]. All baselines results were collected from the original publications. We first conduct imputation experiments on the MuJoCo sequences of length 100. We report an averaged MSE for a single imputation per sample on the test set over 5 trials"* at `70%, 80%, 90%` missing.
   * *Authors' motivation:* Broaden comparison against strong conditional/state-space/ODE imputation baselines (`SSSD`, `CSDI`, `NRTSI`, `NAOMI`, `Latent-ODE`, `NeuralCDE`, `ODE-RNN`, `RNN GRU-D`).
   * *Split ambiguity:* Exact MuJoCo train/test split size is not stated (implicitly deferred to SSSD, which uses 80/20 on 10,000 sequences vs Appendix C.6's 90/10 claim!).
5. **Solar Long-Horizon Forecasting (`W = 192`: claimed `168 + 24`, Table 5 & Fig. 9):**
   * *Claimed protocol:* Appendix C.3 (p. 17) repeats SSSD's GluonTS Solar forecasting setup, claiming `168` conditional history steps and `24` forecast horizon steps; baseline MSEs are copied from prior publications.
   * *Authors' motivation:* Demonstrate competitiveness on long-horizon probabilistic forecasting against `SSSD`, `CSDI`, `TLAE`, `TransMAF`, `GP-copula`.
   * *Critical mismatch:* Figure 9 plots `120` history + `72` forecast steps instead of `168 + 24`.
6. **Cold-Start & Irregular Training (`10% / 25% / 50% / 75%` clean subsets, Section 4.5 & Fig. 11):**
   * *Datasets:* `Energy`, `fMRI`, `ETTh`, `Stocks` (4 real/realistic datasets; omits `Sines` and `MuJoCo`).
   * *Authors' motivation:* Validate whether Diffusion-TS avoids degradation when clean regular training data are scarce and remaining records have `10%–20%` missing values.

#### Evaluation Protocol (Section 4.2 & Appendix G.3)

* **Discriminative Score (Appendix G.3, p. 25):**
  * Calculated as $|\text{accuracy} - 0.5|$ (lower is better; `0.0` ideal) using a **2-layer GRU** binary classifier distinguishing real vs synthetic sequences, *"reus[ing] the experimental settings of TimeGAN (Yoon et al., 2019)"*. Exact hidden size, learning rate, iterations, train/test split of the post-hoc classifier, and number of evaluation repeats are not explicitly stated.
* **Predictive Score (Appendix G.3, p. 25):**
  * Train-on-Synthetic, Test-on-Real (TSTR) next-step vector prediction **MAE** using a **2-layer GRU** sequence predictor following TimeGAN (Yoon et al., 2019). Exact target feature convention (last feature vs all features, hidden size, iterations) is deferred to TimeGAN without restatement.
* **Context-FID Score (Appendix G.3, p. 25):**
  * Following PSA-GAN (Paul/Jeha et al., 2022), encodes real and synthetic time series via a **"pre-trained TS2Vec model"** (Yue et al., 2022) and computes Fréchet distance between representation distributions (lower is better).
  * **Major omission:** Does NOT specify how/where TS2Vec is pre-trained (same training set? full dataset? separate TS2Vec per dataset and per window length `24/64/128/256`? embedding dimension and epochs?).
* **Correlational Score (Appendix G.3, Eqs. 22–23, p. 25):**
  * Following Sig-WGAN (Ni et al., 2020), computes entrywise absolute error between feature cross-correlation matrices of real ($r$) and synthetic ($f$) data divided by constant **`10`** (unnormalized by $d^2$, causing scores to scale roughly quadratically with feature count $d$). *(See Anomaly #1 for two LaTeX formula bugs in Eqs. 22–23.)*
* **Conditional Evaluation Metric (Section 4.5, Fig. 6, Tables 4–6, 10):**
  * **MSE** on masked/forecasted target entries. Reported as mean ± CI over **5 runs** in Figure 6, averaged MSE for a single imputation per sample over **5 trials** in Table 4 (`1e-3` scale), and `mean±SD` on Solar in Table 5 (trial count unstated).
* **Baselines Configuration (Appendix G.2, pp. 24–25):**
  * GAN baselines (`TimeGAN`, `Cot-GAN`): 3-layer GRU with hidden size `4 × d`.
  * `TimeVAE` & `Diffwave`: modified to have *"roughly the same trainable parameter size as ours"* (yet Table 7 shows `TimeVAE` has ~2.4×–2.8× *fewer* params on Sines/Stocks and `Diffwave` has ~2.1×–2.3× *more* params on Sines/Stocks!).
  * `CSDI` / `DiffTime`: 4 residual layers, 64 residual channels, 8 attention heads; convolutional kernel size modified per DiffTime; diffusion steps matched to Diffusion-TS *"if necessary"*.
* **Hardware, Replicates & Seeds:**
  * **Hardware (Appendix C.6, p. 21):** Single **Nvidia RTX 3090 GPU**.
  * **Replicates:** Explicitly stated as **5** for Figure 6 and Table 4; **unstated** for Tables 1, 2, 3, 5, 6, 9, 10 and Figure 11 (unclear whether `± SD` in Tables 1–3, 9 reflects multiple model trainings, multiple sampling draws, or multiple post-hoc GRU/TS2Vec runs on a single trained generator!).
  * **Random Seeds:** **Zero random seeds** are reported anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **Correlational Score Formula Typos (Appendix G.3, Eqs. 22–23, p. 25):**
   * Eq. (22) computes the cross-moment as $\frac{1}{T}\sum_{t=1}^T X_i^t X_i^t$ (**$X_i^t X_i^t$ instead of $X_i^t X_j^t$**).
   * Eq. (23) places only $\mathrm{cov}_{i,i}$ inside the square root (`\sqrt{\mathrm{cov}_{i,i}}\,\mathrm{cov}_{j,j}` instead of $\sqrt{\mathrm{cov}_{i,i}\mathrm{cov}_{j,j}}$). Additionally, the fixed `1/10` denominator ignores dimensionality $d$, making raw values non-comparable across datasets ($d=5$ vs $d=50$).
2. **DDPM Reverse Sampling Missing Square Root on Noise Standard Deviation (Section 3.3, Eq. 8, p. 4):**
   * Eq. (8) multiplies $z_t \sim \mathcal{N}(0, \mathbf{I})$ by the posterior **variance** $\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$ instead of its square root $\sqrt{\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t}$ (compare with Appendix B Eq. 18, where that expression is correctly the covariance). Appendix B prose above Eq. (18) also swaps conditioning order, writing $q(x_t \mid x_{t-1}, x_0)$ instead of $q(x_{t-1} \mid x_t, x_0)$.
3. **Sign Errors & Algorithm 1 vs Algorithm 2 Mismatch in Conditional Guidance (Section 3.4 Eq. 12 p. 5 & Appendix F p. 24):**
   * Eq. (12) writes $\tilde{x}_0 = \hat{x}_0 + \eta \nabla_{x_t}(\|x_a - \hat{x}_a\|_2^2 + \gamma \log p(x_{t-1}\mid x_t))$, adding (`+`) the gradient of a loss to be *minimized* ($\|x_a - \hat{x}_a\|_2^2$, causing gradient ascent on error) alongside a log-likelihood to be *maximized* ($+\gamma\log p$).
   * Algorithm 1 (line 6–7) switches the second term to $\mathcal{L}_2 = \|x_{t-1} - \mu(\hat{x}_0, x_t)\|_2^2 / \Sigma$ (so both $\mathcal{L}_1, \mathcal{L}_2$ are losses to minimize, and dividing a squared norm by matrix $\Sigma$ is non-standard), yet **still uses `+`** (`x̃_0 = x̂_0 + η ∇(L_1 + γ L_2)`).
   * Algorithm 1 updates $\tilde{x}_0$ (line 7) whereas Algorithm 2 updates $x_t$ in-place (`x_t = x_t + η ∇_{x_t}(L_1 + γ L_2)`, line 8) and never forms $\tilde{x}_0$.
   * Section 3.4 prose states replacing clean-space $\tilde{x}_a := \sqrt{\bar\alpha_t} x_a + \sqrt{1-\bar\alpha_t}\epsilon$ (noised to step $t$), whereas Algorithms 1–2 apply `Replace(x_a, x_{t-1}, t)` to $x_{t-1}$ (still indexing $t$ instead of $t-1$).
4. **Solar Forecasting Horizon Text-vs-Figure Contradiction (Appendix C.3 p. 17 vs Figure 9 p. 18):**
   * Appendix C.3 text states Solar uses **`168` conditional history steps and `24` forecast steps**, yet all 4 panels of Figure 9 plot **`120` history steps (`0–119`) and `72` forecast steps (`120–191`)** (total 192).
5. **Unexplained Flat Plateau Between 75% and 90% Missingness in Figure 6 (p. 8):**
   * Vector-calibrated reads of `ETTh_Imputation_Error.pdf` and `Energy_Imputation_Error.pdf` show **all 4 methods** (`Diffusion-TS-G`, `Diffusion-TS-R`, `CSDI`, `Diffwave`) jump steeply from 50%→75% and then remain virtually flat from 75%→90% (`ΔMSE = 0.0001–0.0007`), unlike MuJoCo Table 4 where MSE rises strongly from 70%→80%→90%.
6. **Undocumented Normalization & Contradictory Value Ranges Across Figures:**
   * No scaling procedure is specified in prose, yet Figure 3 & Figure 12 plot values in **`[-1, 1]`**, Figures 4, 5, 15, and 16–19 plot values in **`[0, 1]`**, and Figures 9–10 plot **raw scales** (with Figure 10 `Stocks` prices at `2200–2850`, post-2020 levels inconsistent with Section 4.1's `2004–2019` Google stock description).
7. **Ambiguous `90%/10%` Split Scope & Potential Sliding-Window Leakage (Appendix C.6 p. 21 vs Section 4.4 p. 7):**
   * Appendix C.6 states *"We use 90% of the dataset for training and the rest for testing"* without specifying whether this applies to unconditional `W=24/64/128/256` (which Section 4.4 claims replicates TimeGAN) or only conditional tasks, nor whether the split is chronological or random window-level (where stride-1 overlapping windows would leak across train/test). Also potentially conflicts with SSSD's 80/20 MuJoCo split claimed to be repeated in Appendix C.3.
8. **Cold-Start Claims vs Figure 11 Boxplots & Table 1 Discrepancies (Section 4.5 p. 9 vs Figure 11 p. 19):**
   * Section 4.5 claims Diffusion-TS *"even at the 10% training threshold ... still has superior results ... compared to baselines in Table 1"*, but Figure 11's 0.1 Cold Start Discriminative medians (`Stocks ~0.303`, `fMRI ~0.388`, `ETTh ~0.117`) are worse than multiple Table 1 baselines (`DiffTime`, `TimeGAN`).
   * Section 4.5 claims *"better discriminative and predictive scores in all cases after restoration"*, yet `Stocks` 0.75 `Irregular training` overlaps/exceeds `Cold start`, and `fMRI` Cold Start is non-monotonic (`0.5` median `~0.276` jumps up to `~0.322` at `0.75`).
   * Figure 11's green `Original` boxes differ slightly from Table 1 Diffusion-TS values (`Stocks` Predictive `~0.0370` vs `0.036±.000`; `fMRI` Discriminative `~0.192` vs `0.167±.023`).
9. **Table Typos & Omitted Metadata/Units:**
   * **Table 1 (p. 7):** `TimeVAE` Correlational Score on `ETTh` printed as **`0.111±020`** (missing decimal point before `020`).
   * **Table 3 (p. 16):** `DiffTime` Predictive Score on `Energy` length `128` printed as **`0.251.±.000`** (stray extra period).
   * **Tables 6 & 10 (pp. 21–22):** Omit the `1e-3` MSE scale factor (and Table 10 omits the metric name "Imputation MSE"; Table 6 omits dataset name "MuJoCo" from its caption and mislabels trade-off coefficient $\gamma$ as *"guidance strength"*, which Section 3.4 defines as $\eta$).
   * **Table 7 (p. 21):** Omits `DiffTime` (commented out in `main.tex` L825) and contradicts Appendix G.2's claim that `TimeVAE` and `Diffwave` were matched to Diffusion-TS's trainable parameter count (off by >2× on Sines and Stocks).
   * **Table 2 & Table 9:** Spell `Mujoco` instead of `MuJoCo`.
10. **Broken / Incorrect Cross-References & Count Errors in Prose:**
    * **Section 4.6 (p. 9):** References `"detailed evaluation in Appendix C.1"` (`\ref{mydl}` = Long-term generation, Table 3) instead of **Appendix C.7** (`\ref{ablation}`, Table 9).
    * **Appendix C.5 (p. 18):** References `"shown in Equation 2"` because `\label{eq__1}` was placed outside `\end{equation}` in Section 2, resolving to Section `2` instead of Equation `1`!
    * **Appendix F (p. 24):** Prints `"left of F"`, `"introduced in D"`, `"right of F"` (missing "Appendix" and `\label{alg}` placed in an uncaptioned table, resolving to section `F`).
    * **Section 4 (p. 5):** Says `"select four previous models"` then lists **five** (`TimeVAE`, `Diffwave`, `TimeGAN`, `Cot-GAN`, `DiffTime`).
    * **Section 4.6 (p. 9) & Appendix C.7 (p. 21):** Say `"three variants"` then list **four** (`w/o FFT`, `w/o Interpretability`, `w/o Transformer`, `ε-prediction`).
    * **Section 3.2 (p. 4):** Swaps definitions right below Eq. (6): writes `"A^{(k)}_{i,t}, \Phi^{(k)}_{i,t} are the phase, amplitude ... respectively"` (`A` is amplitude, $\Phi$ is phase).
    * **Section 1 (p. 1):** Calls conditional imputation/forecasting methods `"task-agnostic generation"` (meaning *task-specific*).
    * **Section 4.1 (p. 6):** Describes `ETTh(1)` (`17,420` hourly samples) as `"recorded every 15 minutes"` (confusing `ETTh` hourly with `ETTm` 15-minute).
    * **Figure 17 caption (p. 28):** Claims `"all 35 features"` on the 28-feature Energy dataset (plotted grid has `7×4 = 28` panels); Figures 18 & 19 forecasting captions copy-paste `"imputation targets"` and `"imputations"`.
11. **Omission of Unfavorable Empirical Findings in Prose:**
    * On long-term `ETTh` (Table 3), **`TimeVAE` beats `Diffusion-TS` on Correlational Score at all three lengths** (`64`, `128`, `256`), unmentioned in Section 4.4 prose.
    * On `fMRI` ablations (Table 9), **`w/o Transformer` (no encoder/self-attention) beats full `Diffusion-TS` on 3 of 4 metrics** (`Context-FID` `0.100` vs `0.105`, `Correlational` `1.061` vs `1.411`, `Discriminative` `0.123` vs `0.167`, tying `Predictive` `0.099`) — and `w/o Interpretability` (`1.340`) & `ε-prediction` (`1.166`) also beat full `Diffusion-TS` (`1.411`) on `fMRI Correlational Score`.
    * On `Sines` and `ETTh` Predictive Score (Table 1), `Diffusion-TS` (`0.093`, `0.119`) numerically beats the `Original` oracle (`0.094`, `0.121`), which warrants verifying TSTR evaluation split/normalization in Stage 2.
12. **Minor Source, Bibliography & Compilation Defects:**
    * 8 active `\includegraphics` paths in `main.tex` have capitalization mismatches vs disk filenames (`energy_*` vs `Energy_*`, `ETTh` vs `Etth`), breaking compilation on case-sensitive Linux filesystems.
    * `main.bib` contains 3 duplicate reference pairs (`r28`/`r60` Jarrett et al. 2021a/b; `r73`/`r78` Shen & Kwok 2023a/b; `r54`/`r74` GluonTS 2019/2020) and inverts author names for PSA-GAN (`r27`, cited as `Paul et al., 2022` instead of `Jeha et al., 2022`).
    * Typos in compiled PDF: `"interpretablity"` (Abstract), `"Diffuision-TS"` (Sec. 4.4), `"ADDTIONAL"` (App. C), `"producting"` (App. C.1), `"hyperparemters"` (App. C.6), `"Laynorm"` (App. E), `"Transfomer"` (Fig. 13), `"Element-wise Substraction"` (Figs. 2 & 13), `"Seaonality"` (Fig. 2).

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, License, File Tree, AST Check & Dependencies

| Attribute | Verified Value (`Y-debug-sys/Diffusion-TS`) |
| :--- | :--- |
| **GitHub URL** | `https://github.com/Y-debug-sys/Diffusion-TS` (`git remote -v`) |
| **Branch** | `main` (`origin/main`) |
| **Verified Commit SHA (`HEAD`)** | `566307e6cf2d8095e58de4c6e3a6ae965b69b5b5` (`2025-02-28`, `"Update README.md"`) |
| **License** | **MIT License** (`LICENSE:1–21`; note placeholder holder `Copyright (c) 2024 XXX` at `LICENSE:3`) |
| **Static AST Check (`python3 -B`)** | **26 / 26 `.py` files pass `ast.parse`, 0 syntax errors** |
| **Custom C++/CUDA Extensions** | **None** (`0` `.cu`/`.cpp`/Cython/`setup.py`/`torch.ops` files; pure PyTorch + NumPy + SciPy) |

* **Complete Repository File Tree (26 `.py`, 11 `.yaml`, 9 `.ipynb`):**
  * **Root:** `main.py`, `requirements.txt`, `LICENSE`, `README.md`, `Tutorial_0.ipynb` (Sines unconditional), `Tutorial_1.ipynb` (Sines imputation), `Tutorial_2.ipynb` (Solar `120 → 72` forecasting).
  * **`Config/` (11 YAMLs):** `sines.yaml`, `stocks.yaml`, `etth.yaml`, `mujoco.yaml`, `energy.yaml`, `fmri.yaml` (all `W=24` unconditional + conditional test blocks); `mujoco_sssd.yaml` (`W=100`); `solar.yaml` (`W=192, d=128`); `solar_update.yaml` (`W=192, d=137`); `config.yaml` (`W=160, d=5`, synthetic disentanglement); `eeg.yaml` (`W=24, d=14`, post-paper classifier guidance).
  * **`Data/`:** `build_dataloader.py`, `readme.md`, `Place the dataset here` (0-byte marker — **zero datasets committed**).
  * **`Models/interpretable_diffusion/`:** `gaussian_diffusion.py`, `transformer.py`, `model_utils.py`, `classifier.py` (post-paper EEG classifier guidance).
  * **`Models/ts2vec/`:** `ts2vec.py`, `utils.py`, `models/{encoder,dilated_conv,losses}.py`.
  * **`engine/`:** `solver.py`, `lr_sch.py`, `logger.py`.
  * **`Utils/`:** `Data_utils/{real_datasets,sine_dataset,mujoco_dataset,eeg_dataset}.py`, `context_fid.py`, `cross_correlation.py`, `discriminative_metric.py`, `predictive_metric.py`, `metric_utils.py`, `masking_utils.py`, `imputation_utils.py`, `io_utils.py`.
  * **`Experiments/` (6 notebooks):** `metric_pytorch.ipynb`, `metric_tensorflow.ipynb`, `mujoco_imputation.ipynb`, `solar_nips_forecasting.ipynb`, `view_interpretability.ipynb`, `eeg_multiple_classes.ipynb`.
* **Dependencies & Build Risk (`requirements.txt:1–15`):**
  * Pinned versions: `torch==2.0.1`, `einops==0.6.0`, `ema-pytorch==0.2.1`, `matplotlib==3.6.0`, `pandas==1.5.0`, `scikit-learn==1.1.2`, `scipy==1.8.1`, `seaborn==0.12.2`, `tqdm==4.64.1`, `dm-control==1.0.12`, `dm-env==1.6`, `dm-tree==0.1.8`, `mujoco==2.3.4`, `gluonts==0.12.6`, `pyyaml==6.0`.
  * **Missing Required Dependencies & Portability Hazards:**
    1. **`tensorflow` is completely omitted from `requirements.txt`**, yet `Utils/discriminative_metric.py:22–23` and `Utils/predictive_metric.py:20–22` hard-import `tensorflow` and `tensorflow._api.v2.compat.v1` (TF1 graph mode).
    2. `tensorboard` is omitted from `requirements.txt` (needed if `--tensorboard` is passed to `engine/logger.py:30`).
    3. **Hardcoded CUDA calls:** `main.py:69` calls `.cuda()` unconditionally (`model = instantiate_from_config(config['model']).cuda()`) and `Utils/context_fid.py:23` hardcodes `device=0` (GPU 0), crashing on CPU/MPS without patching.
    4. **Deprecated NumPy/Seaborn APIs:** `Models/ts2vec/utils.py:62` uses `dtype=np.bool` (removed in NumPy `≥ 1.24`); `Utils/metric_utils.py:157–158` calls `sns.distplot` (removed in Seaborn `≥ 0.14`).

---

### 2.2 Data Acquisition, Loaders, Splits & Leakage Audit (All 7 Datasets + Cold-Start)

* **External Data Hosting (`README.md:23`, `Data/readme.md:3–5`):** Zero raw CSV/MAT datasets or automated download scripts exist in the repository. All four real/simulated files (`stock_data.csv`, `ETTh.csv`, `energy_data.csv`, `sim4.mat`) are distributed only via an external Google Drive archive (`dataset.zip`).
* **Per-Dataset Forensic Verification:**
  1. **`Sines` (`Utils/Data_utils/sine_dataset.py:12–144`, `Config/sines.yaml:42–72`):**
     * Synthesized on the fly via `sine_data_generation` (`lines 70–114`): `num=10000`, `dim=5`, `window=24`, `seed=123`, `freq ~ U(0, 0.1)`, `phase ~ U(0, 0.1)`, `sin(freq * j + phase)` rescaled to `[0, 1]` via `(temp + 1) * 0.5` (`line 104`), saved as `sine_ground_truth_24_train.npy`, then mapped to `[-1, 1]` via `normalize_to_neg_one_to_one` (`line 61`).
     * **Two code bugs:** (i) `Config/sines.yaml:51, 62` pass the **exact same `seed: 123`** to both `train_dataset` (`num=10000`) and `test_dataset` (`num=1000`), so every single sample in `test_dataset` is a **100% duplicate of training samples `0..999`**; (ii) `SineDataset.normalize` (`lines 59–62`) raises `UnboundLocalError` if `neg_one_to_one=False` (`data` unassigned).
  2. **`Stocks` (`Utils/Data_utils/real_datasets.py:13–170`, `Config/stocks.yaml:42–74`):**
     * Loads `./Data/datasets/stock_data.csv` with `pd.read_csv(filepath, header=0)` (`line 133`), keeping all 6 columns verbatim (`Open, High, Low, Close, Adj Close, Volume` from TimeGAN's GOOG CSV; **does not drop duplicate `Close == Adj_Close`**). Exact row count depends on the external Google Drive `dataset.zip` (Paper Table 11 claims `3,773` vs standard TimeGAN's `3,685` rows).
     * **Unconditional `proportion: 1.0` vs Paper App. C.6 `90/10`:** `Config/stocks.yaml:47` sets **`proportion: 1.0`** (`# Set to rate < 1 if training conditional generation`, confirmed by `README.md:45`), training on **100% of overlapping stride-1 windows** (`sample_num_total = len - window + 1`, `real_datasets.py:43, 64–67`).
     * **Global `MinMaxScaler` Leakage (`real_datasets.py:137–138`):** `CustomDataset.read_data` fits `MinMaxScaler().fit(data)` on **100% of raw rows BEFORE `divide(x, proportion)`** (`line 69`), leaking test-period min/max whenever `proportion < 1.0` (e.g., `test_dataset` `proportion: 0.9` at `stocks.yaml:59`).
     * **Chronological Split with `W - 1` Seam Overlap (`real_datasets.py:62–70, 110–127`):** `divide` slices chronologically via `id_rdm = np.arange(size)` (`line 118`; random permutation is commented out at `line 117`), **after** building stride-1 windows (`lines 64–67`), causing `window - 1` consecutive timesteps to overlap across the train/test boundary (`23` steps for `W=24`, `47` steps for `W=48`).
     * **Conditional YAML mismatch:** `stocks.yaml:61` leaves `window: 24` in `test_dataset` (not `48`); no Stock forecasting config/script for Figure 10 exists.
  3. **`ETTh(1)` (`Utils/Data_utils/real_datasets.py:130–139`, `Config/etth.yaml:42–74`):**
     * Loads `./Data/datasets/ETTh.csv`, drops column 0 (`date`) only when `name == 'etth'` (`lines 134–135`), leaving 7 hourly numeric columns (`17,420` rows). Uses `proportion: 1.0` (`etth.yaml:47`), global `MinMaxScaler` fit before split (`real_datasets.py:137–138`), and `window - 1` seam overlap. **Zero YAMLs exist for `W = 48, 64, 128, 256`** (`etth.yaml:4, 49, 61` only define `W = 24`).
  4. **`Energy` (`Utils/Data_utils/real_datasets.py:130–139`, `Config/energy.yaml:42–74`):**
     * Loads `./Data/datasets/energy_data.csv` keeping all **28 numeric columns** (`lines 133–136`), retaining UCI Appliances Energy's two identical synthetic random-noise columns **`rv1` and `rv2`** (`rv1 == rv2`, positioned at columns `26` and `27 = dim - 1`).
     * **Root Cause of Degenerate `0.250` Energy Predictive Score:** Because `Utils/predictive_metric.py:57–59, 103–105` trains a GRU to predict **only the last column (`dim - 1` = `rv2`)** one step ahead in `[0, 1]`, and `rv2(t+1)` is i.i.d. `Uniform(0, 1)` noise independent of history `0..t`, the Bayes-optimal constant prediction `0.5` yields exact theoretical MAE $\mathbb{E}[|U(0,1) - 0.5|] = 0.2500$ — explaining why `Original` (`0.250±.003`), `Diffusion-TS` (`0.250±.000`), `Diffwave` (`0.251`), and `DiffTime` (`0.252`) all collapse onto `0.250` in Table 1!
     * **Row-count vs window-count discrepancy:** Paper Table 11 lists `19,711` samples = `19,735 - 24` (raw UCI Energy has `19,735` rows; `19,711` is one less than `19,735 - 24 + 1 = 19,712` stride-1 windows). Same `proportion: 1.0`, global `MinMaxScaler` leakage, and absence of `W = 48, 64, 128, 256` YAMLs.
  5. **`MuJoCo` (`Utils/Data_utils/mujoco_dataset.py:12–150`, `Config/mujoco.yaml`, `Config/mujoco_sssd.yaml`, `Experiments/mujoco_imputation.ipynb`):**
     * *Unconditional `W = 24` (`mujoco_dataset.py:60–91`, `Config/mujoco.yaml:42–68`):* Simulates `10,000` `hopper/stand` trajectories via `dm_control` (`seed=123`), fits `MinMaxScaler` on `data.reshape(-1, 14)`, scales to `[-1, 1]`. **Bug (`Config/mujoco.yaml:51, 62`):** `test_dataset` uses identical `seed: 123` (duplicating training trajectories `0..999`) AND fits its own independent `MinMaxScaler` (`scalar=None`).
     * *Conditional `W = 100` Imputation (`Experiments/mujoco_imputation.ipynb` Cells 1–9, `Config/mujoco_sssd.yaml`):* Loads NRTSI/SSSD external Dropbox files `mujoco_train.npy` **`(8000, 100, 14)`** and `mujoco_test.npy` **`(2000, 100, 14)`** — an **80/20 split** (contradicting Paper App. C.6's 90/10 claim!). Fits `MinMaxScaler` **cleanly on `train` only** (Cell 6). **Two evaluation discrepancies:** (i) Cell 4 calls `random_mask(data[i], ratio)` (`seed=1984` default) inside a loop over all 2,000 test samples, **resetting `np.random.seed(1984)` on every sample `i`** so all 2,000 test trajectories receive the **exact same missingness mask**; (ii) Cell 9 runs **1 single trial** (not 5) with **`coef=1e-2`** (not `5e-2`), printing raw-scale MSE `0.270e-3` (70%), `0.321e-3` (80%), `0.541e-3` (90%) — all substantially lower than Paper Table 4 (`0.37(3)`, `0.43(3)`, `0.73(12)` × `1e-3`).
  6. **`fMRI` (`Utils/Data_utils/real_datasets.py:172–187`, `Config/fmri.yaml:42–74`):**
     * Loads `./Data/datasets/fMRI/sim4.mat` key `'ts'` (`(10000, 50)`, FMRIB NetSim simulation #4 = **50 independent subjects × 200 time steps**).
     * **Severe Cross-Subject Boundary Leakage:** `fMRIDataset` inherits `CustomDataset.__getsamples` (`real_datasets.py:62–68`) and slices stride-1 windows (`9,977` windows at `W=24`) directly across all 10,000 rows without respecting the 200-step subject boundaries, generating **49 seams × 23 straddling windows = 1,127 corrupted cross-subject windows (11.3% of dataset)**. Also fits `MinMaxScaler` globally (`lines 185–186`) with `proportion: 1.0` (`fmri.yaml:47`).
  7. **`Solar` (`Tutorial_2.ipynb` + `Config/solar.yaml` vs `Experiments/solar_nips_forecasting.ipynb` + `Config/solar_update.yaml`):**
     * **Stage 1 Anomaly #4 100% Solved — Two Conflicting Solar Notebooks Exist:**
       * **`Tutorial_2.ipynb` + `Config/solar.yaml` (matches Paper Figure 9!):** Loads GluonTS `"solar-energy"` (`regenerate=True`), concatenates `train + test`, slices **`data[0:14016, 9:]`** (**arbitrarily dropping the first 9 of 137 series** → `feature_size: 128`!), splits into `73` non-overlapping `192`-step windows (`65` train / `8` test), fits train-only `MinMaxScaler`, and runs **`pred_length = 72`** (`120` history + `72` forecast, **explaining Figure 9's 120+72 plot verbatim!**), outputting single-run MSE **`471.73`** (Cell 9, `coef=1e-2, stepsize=5e-2, sampling_steps=200`).
       * **`Experiments/solar_nips_forecasting.ipynb` + `Config/solar_update.yaml` (matches Paper Table 5's `375±36` range; cites `SSSD/issues/8`):** Loads GluonTS `'solar_nips'` (`137` features), extracts **`dataset.test` ONLY** (Cell 3), slices `train = data[:6912, :]` (`36 × 192`) and **`test = data[6985:, :]`** (only **1 single 192-step test window**, skipping steps `6912..6984` — NOT GluonTS's 7 rolling windows!), uses `attn_pd=0.5, resid_pd=0.5, ema.decay=0.9, max_epochs=1000`, and forecasts **`pred_length = 24`** (`168 → 24`) with **`coef=1e-1, stepsize=5e-2, sampling_steps=200`**, outputting single-run MSE **`384.54`** (Cell 9).
  8. **Cold-Start & Irregular Training (Sec. 4.5, Fig. 11) & Ablations (Tables 2, 9, 10):**
     * **Cold-Start / Irregular Training:** **COMPLETELY ABSENT from repo.** Zero scripts or notebooks implement the 10/25/50/75% regular-ratio cold-start + 10–20% missingness imputation-retraining workflow (only vestigial variable names `regular_data, irregular_data` remain in `CustomDataset.divide`, `real_datasets.py:116–127`, plus unused `random_mask` in `Utils/imputation_utils.py:87–110`).
     * **Ablation Variants:** **COMPLETELY ABSENT from repo** except an unwired constructor flag `use_ff=True` (`gaussian_diffusion.py:54`) not exposed in any YAML or CLI arg; zero switches exist for `w/o Interpretability`, `w/o Transformer`, `ε-prediction`, or Table 10's component subsets.
     * **Synthetic Disentanglement (App. C.5, Fig. 12):** Present in `Experiments/view_interpretability.ipynb` + `Config/config.yaml`, but generates `no=1000, dim=5, seq_len=160` (`seed=123`) vs Paper App. C.5's `2,000` series (and evaluates at `t = num_timesteps // 2 = 100`).
     * **Post-Paper Addition (`2025-02-28`):** `Utils/Data_utils/eeg_dataset.py`, `Models/interpretable_diffusion/classifier.py`, `Config/eeg.yaml`, and `Experiments/eeg_multiple_classes.ipynb` (explicitly marked in notebook Cell 1 as not in the paper).

---

### 2.3 Model Architecture, Loss, Parameter Counts, NFE & Conditional Guidance Code

* **Architecture Implementation (`Models/interpretable_diffusion/transformer.py` & `model_utils.py`):**
  * **Input/Output projections (`transformer.py:399–400`, `model_utils.py:223–233`):** `Conv_MLP` uses `Conv1d(k=3, padding=1)` + `Dropout` (NOT `Conv 1×1` as Figure 13 draws).
  * **Positional Encoding (`transformer.py:416, 420`, `model_utils.py:127–157`):** Uses **`LearnablePositionalEncoding`** (`nn.Parameter` of shape `(1, seq_length, d_model)` for both encoder and decoder), NOT parameter-free sinusoidal positional encodings.
  * **`TrendBlock` (`transformer.py:12–34`):** Hardcodes `trend_poly = 3` (`line 18`), applies `Conv1d(seq_length, 3, k=3, pad=1) -> GELU -> Transpose -> Conv1d(d_model, d, k=3, pad=1)` (NOT a simple `Linear` projection as Paper Eq. 3 states), and multiplies by `poly_space = [c^1, c^2, c^3]` with `c = [1..W] / (W + 1)` (`lines 26–27` — omits $c^0 = 1$ constant basis and shifts normalization denominator from $\tau$ to $\tau + 1$).
  * **`FourierLayer` (`transformer.py:52–97`):** Uses `torch.fft.rfft`, strips DC (`low_freq=1`) and Nyquist (`:-1` when `t` is even, `lines 67–69`), selects **`top_k = int(self.factor * math.log(length))`** with `factor=1` (`line 92` → `K = 2` for `W=24`, `K = 3` for `W=48/64`, `K = 4` for `W=128/256`), and reconstructs in `d_model` space before summing across decoder blocks and projecting to `d` via circular `Conv1d` `combine_s` (`transformer.py:402–411, 432`; `kernel_size=1` if `n_feat < 32 and n_channel < 64` else `kernel_size=5`).
  * **Mean & Residual Aggregation (`transformer.py:331–332, 375–377, 412–413, 430–438`):** Each decoder block projects its temporal mean via `Linear(d_model, d)`, stacks all `n_layer_dec` block means, collapses them with a learned bias-free `Conv1d(n_layer_dec, 1, k=1)` (`combine_m`), and adds `res_m = mean(res)` + `trend` (`line 433`), while `season_error = combine_s(season) + res - res_m` (`line 432`).
* **Exact Analytical Parameter Count Verification vs Paper Tables 7 & 8:**
  * Computing exact trainable parameters from `transformer.py` + `Config/*.yaml` matches Paper Tables 7–8 to **zero discrepancy** once accounting for `LearnablePositionalEncoding` (`+2 × W × d_model`) and `fMRI`'s `combine_s` `kernel_size=5` (`+4 × 96 × 50`):

| Dataset (`Config/*.yaml`) | `W`, `d`, `enc/dec`, `d_model`, `ks` | Shipped Code Params | Paper Table 8 Params | Exact Diff & Verified Code Source |
| :--- | :---: | :---: | :---: | :--- |
| **`Sines`** (`sines.yaml`) | `24, 5, 1/2, 64, 1` | **235,249** | 232,177 | `+3,072` = `2 × 24 × 64` (`LearnablePositionalEncoding`, `transformer.py:416,420`) |
| **`Stocks`** (`stocks.yaml`) | `24, 6, 2/2, 64, 1` | **294,390** | 291,318 | `+3,072` = `2 × 24 × 64` (`LearnablePositionalEncoding`) |
| **`ETTh`** (`etth.yaml`) | `24, 7, 3/2, 64, 1` | **353,531** | 350,459 | `+3,072` = `2 × 24 × 64` (`LearnablePositionalEncoding`) |
| **`MuJoCo`** (`mujoco.yaml`) | `24, 14, 3/2, 64, 1` | **360,286** | 357,214 | `+3,072` = `2 × 24 × 64` (`LearnablePositionalEncoding`) |
| **`Energy`** (`energy.yaml`) | `24, 28, 4/3, 96, 1` | **1,139,752** | 1,135,144 | `+4,608` = `2 × 24 × 96` (`LearnablePositionalEncoding`) |
| **`fMRI`** (`fmri.yaml`) | `24, 50, 4/4, 96, 5` | **1,406,098** | 1,382,290 | `+23,808` = `+4,608` (`LearnablePositionalEncoding`) `+ 19,200` (`combine_s` `ks=5` vs `1`, `fmri.yaml:17`) |
| **`MuJoCo SSSD`** (`mujoco_sssd.yaml`) | `100, 14, 3/3, 64, 1` | **517,234** | *Not reported* | — |
| **`Solar 128` / `137`** (`solar[_update].yaml`) | `192, 128/137, 4/4, 96, 1` | **1,889,776 / 1,909,729** | *Not reported* | — |

* **Training Loss, Reweighting & Optimization (`gaussian_diffusion.py:45, 63, 124, 232–268`; `engine/solver.py:42–122`; `engine/lr_sch.py:6–159`):**
  * **L1 Loss (NOT L2/MSE):** ALL 11 YAMLs and `gaussian_diffusion.py:45, 233–234` use **`loss_type = 'l1'` (`F.l1_loss`)**, contradicting Paper Eqs. (9)–(10) (`\|\cdot\|^2`).
  * **Fourier Loss Weights:** `F.l1_loss(Re(fft1), Re(fft2)) + F.l1_loss(Im(fft1), Im(fft2))` with `norm='forward'` (`lines 258–264`), weighted by **`ff_weight = math.sqrt(seq_length) / 5`** (`line 63`; i.e., $\lambda_1 = 1$, $\lambda_2 = \sqrt{\tau}/5 \in \{0.980, 1.386, 2.000, 2.771, 3.200\}$ for $\tau \in \{24, 48, 100, 192, 256\}$).
  * **Timestep Reweighting (`line 124`):** `loss_weight = torch.sqrt(alphas) * torch.sqrt(1. - alphas_cumprod) / betas / 100` — proportional to the **square root** of Paper Eq. (9)'s $w_t = \frac{0.01 \alpha_t (1 - \bar{\alpha}_t)}{\beta_t^2}$ (consistent with L1 vs L2!).
  * **Undisclosed Optimizer / Scheduler / EMA Details:**
    * `gradient_accumulate_every: 2` in ALL 11 YAMLs (`solver.py:30, 107–112`), doubling effective batch size (`128` for Stocks/Energy/fMRI; `256` for Sines/ETTh/MuJoCo) relative to Table 8.
    * **`EMA`** (`ema-pytorch`, `decay=0.995`, `update_interval=10`; `0.9` on `solar_update.yaml`, `solver.py:47, 122`) is used for ALL inference (`self.ema.ema_model`, `solver.py:154, 176, 179`) — never mentioned in the paper.
    * **LR Scheduler (`solver.py:49–51, 118`; `lr_sch.py:6–159`):** **`ReduceLROnPlateauWithWarmup`** stepped on noisy single-step training `total_loss` (`base_lr=1e-5` warming up to `warmup_lr=8e-4` over `500` steps, `factor=0.5`, `patience=2000–5000`, `threshold=0.1` rel) — NOT *"a linearly decay learning rate"* as Paper App. C.6 claims.
    * `clip_grad_norm_(self.model.parameters(), 1.0)` (`solver.py:116`) — undisclosed in paper.
* **DDPM Reverse Variance, Conditional Guidance Sign & Masking Saturation Bug (`gaussian_diffusion.py:162–181, 285–416`; `Utils/masking_utils.py:119–144`):**
  * **Reverse Sampling (`p_sample`, `gaussian_diffusion.py:165, 180`):** Uses **standard deviation** `(0.5 * model_log_variance).exp() * noise` (**confirming Stage 1 Anomaly #2** that Paper Eq. 8 dropped $\sqrt{\cdot}$) and clamps `x_start` to `[-1, 1]` (`line 165`, undisclosed in paper).
  * **Conditional Sampling (`fast_sample_infill`, `langevin_fn`, `gaussian_diffusion.py:285–416`):**
    * **Sign error confirmed (`lines 395–411`):** Minimizes `loss = logp_term + infill_loss` via **`torch.optim.Adagrad` gradient DESCENT** (`optimizer.step()`), **100% confirming Stage 1 Anomaly #3** that Paper Eq. (12) and Algorithms 1–2 wrote the wrong `+` sign!
    * **Symbol swap confirmed (`Config/*.yaml:68–70`, `main.py:80–82`):** YAMLs pass `coefficient: 1.0e-2` as `coef` ($\gamma$, multiplying `logp_term`) and `step_size: 5.0e-2` as `learning_rate` ($\eta$, Adagrad step size). Paper App. C.6 & Table 6 swapped $\gamma$ and $\eta$ by reporting $\gamma = 0.05$ as *"guidance strength"*. Also `energy.yaml:70`, `fmri.yaml:70`, `mujoco.yaml:68` set `sampling_steps: 250` (not `200`).
    * **Actual conditional NFE & DDIM branch (`lines 285–318, 380–389`):** Since default `eta = 0.` (`line 49`), `fast_sample_infill` runs deterministic DDIM (`sigma = 0.`, hitting `if sigma.mean() == 0:` at `line 400`). Inner `K` schedule (`lines 380–389`): `K=0` (`t < 0.05T`), `K=3` (`t > 0.9T`, `1.0*lr`), `K=2` (`t > 0.75T`, `0.5*lr`), `K=1` (`0.25*lr` otherwise). For `200` conditional steps, total compute is `200` base forwards + `~260` Adagrad forward+backward passes = **`~460` NFE (+ `260` backward passes)**.
    * **Three code bugs in conditional sampling:** (i) A brand-new `Adagrad` instance is created inside `for i in range(K):` (`line 395`), discarding squared-gradient state on every step; (ii) `langevin_fn` evaluates `self.output(input_embs_param, t=time_cond)` and `target_t = self.q_sample(target, t=time_cond)` (`lines 311–314, 398`) using **`t = time_cond` instead of `time_next`** even though `img` already stepped to $x_{\text{next}}$; (iii) `coef_ = 0.` (`line 377`) disables Langevin noise completely (`line 413`).
  * **CRITICAL MASKING SATURATION BUG — STAGE 1 ANOMALY #5 SOLVED (`Utils/masking_utils.py:131–143`):**
    * In `geom_noise_mask_single(L, lm=3, masking_ratio)` (`lm=3` default at `real_datasets.py:29`), transition probabilities are `p_m = 1 / lm = 1/3` and `p_u = p_m * masking_ratio / (1 - masking_ratio)` (`lines 132–133`), checked via `if np.random.rand() < p[state]:` (`line 141`).
    * At `masking_ratio = 0.75`: `p_u = (1/3) * (0.75 / 0.25) = 1.0`. At **`masking_ratio = 0.90`**: `p_u = (1/3) * (0.90 / 0.10) = 3.0`, which is **silently clamped to `1.0`** by `np.random.rand() < p_u`!
    * Consequently, for **both `75%` and `90%`**, the Markov chain has the exact same stationary missingness fraction $p_u / (p_u + p_m) = 1 / (1 + 1/3) = \mathbf{75.0\%}$ (differing only in initial state $t=0$!). This mathematically proves **Figure 6's `90% Missing` curves on ETTh and Energy only masked ~75% of values**, explaining the flat `75% → 90%` plateau across all 4 models (`0.0310` vs `0.0311`, `0.0250` vs `0.0251`, `0.0618` vs `0.0620`, `0.0970` vs `0.0972`)!

---

### 2.4 Evaluation Code Forensic Audit

* **Single Generated Bank × 5 Metric Repeats (`Experiments/metric_pytorch.ipynb`, `Experiments/metric_tensorflow.ipynb`):**
  * Both notebooks load **one single `.npy` bank** (`ddpm_fake_{name}.npy`, generated via `main.py:91` in chunks of `size_every=2001`, then sliced to `fake_data[:ori_data.shape[0]]`) and loop **`iterations = 5`** times over the stochastic evaluator (NOT 5 independent model trainings!).
  * **Normalization space:** `main.py:85–86, 93–94` converts `[-1, 1] → [0, 1]` and **comments out `dataset.scaler.inverse_transform`**, so ALL unconditional metrics (Tables 1, 2, 3, 9) and `main.py` conditional outputs (Figure 6) are scored in **`[0, 1]` MinMax space** (matching `Data/readme.md:25–29`), whereas `mujoco_imputation.ipynb` Cell 9, `Tutorial_2.ipynb` Cell 9, and `solar_nips_forecasting.ipynb` Cell 9 apply `scaler.inverse_transform` and score MSE in **raw physical space**.
* **`display_scores` Reports 95% Student-t CI Half-Width, NOT SD (`Utils/metric_utils.py:11–16`):**
  * Computes `sigma = scipy.stats.sem(results) * scipy.stats.t.ppf((1 + 0.95) / 2., 5 - 1)` (`lines 13–14`), i.e., **`2.7764 × (SD / sqrt(n))` = `1.2417 × SD` for `n = 5`**, with **hardcoded `df = 5 - 1 = 4`** regardless of `len(results)`! Published `mean ± X` numbers in Tables 1, 2, 3, 9 are **95% t-CI half-widths over 5 evaluator runs on 1 generator**, not standard deviations across training seeds.
* **Discriminative & Predictive Evaluators (`Utils/discriminative_metric.py`, `Utils/predictive_metric.py`):**
  * **1-Layer GRU (NOT 2-Layer GRU):** Both `discriminative_metric.py:100` and `predictive_metric.py:74` instantiate a **single 1-layer** `tf1.nn.rnn_cell.GRUCell(num_units=hidden_dim, activation=tf.nn.tanh)` with `hidden_dim = int(dim / 2)` (`discriminative_metric.py:74`, `predictive_metric.py:52` → `hidden_dim = 2` on Sines, `3` on Stocks!), directly contradicting Paper Appendix G.3's *"2-layer GRU"* claim.
  * **Last-Feature-Only Predictor:** `predictive_metric.py:57–59, 78, 103–105` predicts **only column `dim - 1`** one step ahead from columns `0..(dim-2)` through a `sigmoid` head (`iterations=5000, batch_size=128`), NOT full next-step vectors (and requires `[0, 1]` scaling).
  * **Two Latent Indexing Bugs:** Both `discriminative_metric.py:69` and `predictive_metric.py:46` call `extract_time(ori_data)` instead of `extract_time(generated_data)`; `discriminative_metric.py:155` computes `real_acc` using `len(y_pred_fake_curr)` instead of `len(y_pred_real_curr)` (crashing if `len(gen) != len(ori)`).
  * **Zero Seeds:** Neither evaluator sets NumPy or TensorFlow seeds (`train_test_divide` at `metric_utils.py:31, 42` uses unseeded `np.random.permutation`).
* **Context-FID (`Utils/context_fid.py:7–32`, `Models/ts2vec/ts2vec.py:60–160`):**
  * **Trains TS2Vec from scratch inside every call** (`context_fid.py:23–25`: `TS2Vec(input_dims=d, device=0, batch_size=8, lr=0.001, output_dims=320, max_train_length=3000)` + `model.fit(ori_data)` with `n_iters=200` if `ori_data.size <= 100000` else `600`, `ts2vec.py:75`) — NOT a frozen external pre-trained encoder! Encodes with `encoding_window='full_series'` (temporal max-pooling) and aligns lengths via `gen_represenation[idx]` (`idx = np.random.permutation(ori_data.shape[0])`, `lines 28–30`). Zero seeds set.
* **Correlational Score (`Utils/cross_correlation.py:5–52`, `Experiments/metric_pytorch.ipynb` Cell 9):**
  * `cacf_torch(x, 1)` (`lines 5–19`) standardizes over `dim=(0, 1)` (`(x - mean) / std`), computes **lower-triangular (`torch.tril_indices(n, n)`, including diagonal!)** lag-0 products `x_l * x_r`, averages over time (`dim=1`) and batch (`mean(0)[0]`), sums entrywise absolute differences (`torch.abs(x).sum(0)`), and divides by **`10.`** (`line 52`: `return loss / 10.`). Confirming Stage 1 Anomaly #1, the `/ 10.` divisor is real in code, while Paper Eqs. (22)–(23) misprinted the covariance formula and square root. In `metric_pytorch.ipynb` Cell 9, each of 5 iterations subsamples `size = int(N / 5)` windows with replacement via unseeded `np.random.randint`.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2403.01742v3`) | Stage 2 (Verified Repo Reality, `566307e6`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Dataset Acquisition, Row Counts & Ordering** | Table 11: `Stocks` `3,773`, `ETTh(1)` `17,420` (Sec. 4.1 says "15 min"), `Energy` `19,711`, `fMRI` `10,000`, `Solar` omitted from Table 11 (App. C.3 claims `168 → 24`). | Zero datasets committed (`Data/Place the dataset here` 0 B); 4 real datasets hosted on external Google Drive `dataset.zip` (`README.md:23`); `Energy` `19,711` is `W=24` window count (`19,735 - 24`), `ETTh` is hourly (`17,420`); `fMRIDataset` (`real_datasets.py:184`) slices stride-1 windows across 50 concatenated 200-step subjects (**1,127 corrupted cross-subject windows**); `Energy` keeps `rv1 == rv2` and `Stocks` keeps `Close == Adj_Close`. | **CRITICAL** — External Drive dependency, cross-subject fMRI leakage, and degenerate Energy `rv2` predictive target. |
| **Scaler Fit Scope & Normalization Leakage** | Scaling completely undocumented in prose; Figures mix `[-1, 1]`, `[0, 1]`, and raw scales. | `CustomDataset.read_data` & `fMRIDataset.read_data` (`real_datasets.py:137–138, 185–186`) fit **`MinMaxScaler` on 100% of raw data BEFORE `divide()`** (**global scaler leakage** whenever `proportion < 1.0`), then scale to `[-1, 1]` for training and unnormalize to `[0, 1]` for scoring (`main.py:85, 93`). `mujoco_imputation.ipynb` Cell 6 and `Solar` notebooks fit `MinMaxScaler` on train only and evaluate MSE in raw space. | **HIGH (Leakage)** — Global scaler leaks test extrema into conditional `CustomDataset` runs (`ETTh`, `Energy`, `Stocks`). |
| **Split Definition, Seeds & Missing Scripts** | App. C.6: *"We use 90% of the dataset for training and the rest for testing"*; Sec. 4.4 replicates TimeGAN; App. C.3 repeats SSSD MuJoCo (`W=100`, 5 trials) and Solar (`168→24`); Sec. 4.5 Cold-Start (Fig. 11). | All 4 real YAMLs set **`proportion: 1.0`** for unconditional training (`README.md:45`); `divide()` (`real_datasets.py:118`) slices stride-1 windows chronologically, leaking `W - 1` boundary timesteps at train/test seam; `sines.yaml:51,62` & `mujoco.yaml:51,62` reuse `seed=123` so test duplicates train `0..999`; `mujoco_imputation.ipynb` uses **80/20** NRTSI split (1 trial, same mask `seed=1984` repeated across all 2,000 test samples!); **2 conflicting Solar notebooks** (`Tutorial_2.ipynb`: `128` dims dropping 9 series, `120→72`, 8 test blocks, MSE `471.73` → **explains Fig. 9**; `solar_nips_forecasting.ipynb`: `137` dims, `168→24`, **1 single test window**, MSE `384.54`); **zero** Cold-Start, `W=48/64/128/256`, ablation, or baseline scripts exist. | **CRITICAL** — Resolves every Stage 1 split/Solar mystery; Cold-Start & ablations are unimplemented in repo. |
| **Model Architecture, Loss, Optimizer, NFE & Param Counts** | Eqs. (3)–(10): `Linear` trend on `[1, c, ..., c^p]`, sinusoidal pos enc, **L2** time+FFT loss with $w_t = 0.01\alpha_t(1-\bar\alpha_t)/\beta_t^2$, linear LR decay, no EMA, Table 8 param counts & `BS 64/128`, Eq. (8) drops $\sqrt{\tilde\beta_t}$, Eq. (12)/Alg. 1–2 use `+ η ∇`, App. C.6 sets `γ=0.05`, `200` cond steps. | `transformer.py:18–34, 92, 416–420`: 2-layer `Conv1d` `TrendBlock` on `[c^1, c^2, c^3]` (`c=[1..W]/(W+1)`), `FourierLayer` `top_k=int(ln(L))`, **`LearnablePositionalEncoding`** (`+3,072` / `+4,608` params; `+23,808` on `fMRI` w/ `ks=5`); **`loss_type='l1'`** (`gaussian_diffusion.py:45`), `ff_weight = sqrt(W)/5` (`line 63`), `loss_weight = sqrt(α_t(1-ᾱ_t))/(100 β_t)` (`line 124`); **`EMA(0.995)`** + `grad_accum=2` + `clip_grad_norm_(1.0)` + **`ReduceLROnPlateauWithWarmup`** on train loss (`solver.py:47, 107–122`); `p_sample` uses $\sqrt{\tilde\beta_t}$ + `clamp(-1, 1)` (`lines 165, 180`); `langevin_fn` uses **Adagrad descent** (fixing `+` sign!) with `coef=1e-2` ($\gamma$) and `step_size=5e-2` ($\eta$) (**paper swapped $\gamma$/$\eta$**), `sampling_steps=250` on Energy/fMRI/MuJoCo YAMLs, `K ∈ {0,1,2,3}` (`~460` NFE), fresh Adagrad per inner step, and `t` instead of `time_next` in `q_sample`/`output`. | **HIGH** — Code works and param counts reconcile exactly, but loss (L1 vs L2), scheduler, EMA, effective batch size, and guidance formulas diverge substantially from paper equations. |
| **Geometric Masking 75% Saturation Bug** | Sec. 4.5 & Fig. 6 report ETTh & Energy imputation across `10%, 25%, 50%, 75%, 90%` missingness (where `75%` and `90%` appear identically flat). | `Utils/masking_utils.py:132–141` (`lm=3`, `p_m=1/3`): `p_u = p_m * r / (1 - r)` equals `1.0` at `r=0.75` and **`3.0` (clamped to `1.0`) at `r=0.90`**, capping stationary missingness at **`75.0%`** for both `75%` and `90%`! | **CRITICAL (Bug)** — Invalidates Figure 6's `90% Missing` comparison on ETTh and Energy. |
| **Evaluator Architecture, Uncertainty & Missing Dependencies** | App. G.3: **2-layer** GRU Discriminative & Predictive (next-step vectors), "pre-trained" TS2Vec Context-FID, Correlational Eq. (22)–(23) typos, `mean ± SD` reported across tables. | `discriminative_metric.py:74, 100` & `predictive_metric.py:52, 74`: **1-layer** TF1 `GRUCell` (`hidden_dim = int(dim/2)`), predicting **only last feature (`dim-1`)** with `sigmoid` head (**missing `tensorflow` from `requirements.txt`**); `context_fid.py:23–25` trains a **fresh TS2Vec from scratch** per call (`device=0` hardcoded); `cross_correlation.py:5–52` computes lower-triangular (incl. diagonal) error `/ 10.`; `display_scores` (`metric_utils.py:11–16`) prints **95% Student-t CI half-width (`df=4`, `1.2417×SD`)** over **5 evaluator repeats on 1 single generator `.npy`** (unseeded). | **CRITICAL** — Directly governs how Paper #19 Table 1–3 numbers must be interpreted and prevents copying paper uncertainties as multi-seed SDs. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Head-to-Head Fairness on `P01_uncond_ts_w24`

* **YES — `Diffusion-TS` is the canonical upstream template for Paper 4's Shared Pipeline `P01_uncond_ts_w24`** (`Stocks`, `ETTh1`, `Energy`, plus `Sines`, `MuJoCo`, `fMRI` at `W = 24` unconditional).
  * **Exact shared-pipeline rationale:** By matching `Diffusion-TS`'s `NO_HOLDOUT_POPULATION` unconditional regime (`proportion = 1.0`, stride-1 overlapping 24-step windows, `[0, 1]` evaluation bank) and running the unified `P01` evaluator (`Context-FID`, `Correlational Score`, 1-layer GRU Discriminative & Predictive MAE), a **single DISB training run** per dataset yields an apples-to-apples head-to-head benchmark simultaneously against **`Diffusion-TS`, `FlowTS`, `PaD-TS`, `ImagenTime`, `TimeBridge`, `Robust SBTS`, `TimeGAN`, `TimeVAE`, and `KoVAE`**.
  * **Why a paired clean variant (`P01_clean`) is also mandatory:** While `P01_uncond_ts_w24` guarantees exact legacy comparability with published Category C diffusion/flow baselines, Stage 2 proved that the legacy `Diffusion-TS` data and evaluation pipeline carries six severe methodological flaws that mask true generalization and break predictive fidelity on `Energy`, `Stocks`, and `fMRI`.

### 4.2 Q2: Six Upstream Flaws Requiring Paired `P01_clean` (and Clean Conditional Variant)

To report both legacy parity (`P01_uncond_ts_w24`) and leak-free scientific fidelity (`P01_clean`), Paper 4 must pair the legacy pipeline with **`P01_clean`** fixing every verified Stage 2 flaw:

1. **Zero Holdout (`proportion = 1.0`) & `W - 1` Seam Overlap:** `P01_clean` introduces a strict **chronological holdout split** (e.g., 80/20 or 90/10 on raw rows *prior* to windowing, leaving a `W`-step gap so zero timesteps overlap between train and test windows), enabling genuine out-of-sample memorization/generalization checks (holdout Context-FID, holdout Discriminative, holdout TSTR Predictive) alongside legacy `NO_HOLDOUT_POPULATION`.
2. **Global `MinMaxScaler` Leakage (`real_datasets.py:137–138, 185–186`):** Fit `MinMaxScaler` (or robust/quantile codec) **strictly on the training rows** before slicing or transforming test rows, eliminating all test-extrema leakage.
3. **`Energy` Duplicate White-Noise Target (`rv1 == rv2` at `dim - 1`):** Drop UCI Appliances Energy's synthetic random columns `rv1, rv2` (`28 → 26` physical channels, harmonized on `19,735` raw rows) and score **all-channel** next-step MAE (not last-column-only `predictive_metric.py:105`), eliminating the degenerate `0.2500` Bayes-constant trap.
4. **`Stocks` Collinear Duplicate (`Close == Adj_Close`) & Row-Count Harmonization:** Deduplicate `Close == Adj_Close` (`6 → 5` unique OHLCV channels) on canonical `3,685`-row TimeGAN `Stocks` (explicitly logging `3,685` vs Paper Table 11's `3,773`).
5. **`fMRI` Cross-Subject Boundary Leakage (`real_datasets.py:184`):** Slice `W = 24` windows **strictly inside each 200-step subject trajectory** (`50 × 177 = 8,850` clean windows, removing all `1,127` corrupted cross-subject straddling windows) and evaluate subject-disjoint splits (`40 / 10` subjects) in `P01_clean`.
6. **Evaluator, Uncertainty & Conditional Masking Fixes:**
   * Replace `display_scores`'s 1-generator / 5-metric-repeat hardcoded-`df=4` 95% t-CI (`metric_utils.py:14`) with **genuine multi-seed generator `mean ± SD`** (explicitly separating generator seeds from seeded evaluator runs).
   * Pin a **deterministic, frozen TS2Vec** encoder (trained once on canonical train/eval reference with fixed seed, not refitted 5 times per score), normalize Correlational error by pair count $\binom{d}{2}$ alongside legacy `/ 10.`, and replace TF1-only 1-layer GRU with a cleanly seeded PyTorch/TF evaluator (eliminating the `extract_time(ori_data)` & `len(y_pred_fake_curr)` bugs in `discriminative_metric.py:69, 155`).
   * For any conditional imputation benchmark (e.g., `ETTh1` / `Energy` `W = 48`), **fix `geom_noise_mask_single` (`masking_utils.py:132–141`)** by adapting `lm` or using exact Bernoulli/block masks so `90% Missing` actually masks 90% (not 75%!), and fix `mujoco_imputation.ipynb` Cell 4 so each of the 2,000 test trajectories draws an independent mask rather than repeating `seed=1984`.

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (Head-to-Head vs. Diffusion-TS)

*(A **single DISB training run** per dataset on `P01_uncond_ts_w24` benchmarks directly against `Diffusion-TS`, `FlowTS`, `PaD-TS`, `ImagenTime`, `TimeBridge`, `Robust SBTS`, `TimeGAN`, `TimeVAE`, and `KoVAE`; a second run on `P01_clean` reports leak-free, deduplicated, subject-clean, multi-seed fidelity.)*

| Pipeline & Dataset | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Continuous Codec & Blockwise Recoupling Grouping | Conditioning Mode (vs. Diffusion-TS) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P01_uncond_ts_w24` (Legacy Matched): `Sines`, `Stocks`, `ETTh1`, `MuJoCo`, `Energy`, `fMRI`** | `NO_HOLDOUT_POPULATION` (`proportion=1.0`, stride-1 windows; harmonized `3,685` Stocks, `17,420` ETTh1, `19,735` Energy) | `W = 24`; $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = d` continuous (`5, 6, 7, 14, 28, 50`); `D` = relative step index `0..23` | Exact matched `[0, 1]` MinMax (internal `[-1, 1]` or standardized bridge coordinates mapped back to `[0, 1]` physical bank for canonical `P01` evaluator). Groups: `{all q}` on low-`d` (`Sines`, `ETTh1`); `{OHLC} \| {Volume}` (`Stocks`); `{qpos 0..6} \| {qvel 7..13}` (`MuJoCo`); `{appliances/lights} \| {indoor T/RH} \| {outdoor weather} \| {rv1, rv2}` (`Energy`); `{correlated BOLD node clusters}` (`fMRI`). | **Unconditional** joint `WindowAxial` bridge synthesis (1 run compares against all 9 `P01` models). |
| **`P01_clean` (Leak-Free Paired): `Stocks`, `ETTh1`, `Energy`, `fMRI`** | Chronological raw-row holdout (`80/20` or `90/10`, `W`-step seam gap) for `Stocks`/`ETTh1`/`Energy`; **subject-disjoint `40/10` (`W=24` within 200-step blocks)** for `fMRI` | `W = 24`; $m \equiv \mathbf{1}^{24}$ | `p = 0`; deduplicated `q`: `Stocks` `5` (drop `Adj_Close`), `ETTh1` `7`, `Energy` `26` (drop `rv1, rv2`), `fMRI` `50`; `D` = step `0..23` + deterministic hour/weekday Fourier harmonics where timestamps exist (`ETTh1`, `Energy`) | **Train-only** `MinMax`/quantile-normal continuous codec; inverse-mapped to raw physical units for physical + all-channel predictive + multi-seed scoring. Same physical subsystem groups without duplicate/noise groups. | **Unconditional** joint synthesis across ≥3 independent generator seeds (`mean ± SD`). |
| **Long-Horizon Unconditional: `ETTh1`, `Energy`** | `NO_HOLDOUT_POPULATION` (legacy `Table 3`) + chronological holdout (`clean`) | `W ∈ {64, 128, 256}`; $m \equiv \mathbf{1}^W$ | `p = 0`; `q = 7` (`ETTh1`), `q = 28` / `26` (`Energy`); `D` = step `0..W-1` (+ diurnal/weekly harmonics in clean) | Same continuous codec; `WindowAxial` temporal attention scales cleanly across `W = 64..256` without fixed Top-$K$ (`K = 3..4`) Fourier truncation. Groups: `{load} \| {oil temp}` (`ETTh1`); `{appliances} \| {indoor} \| {outdoor}` (`Energy`). | **Unconditional** (3,000 matched draws for legacy Table 3 parity + full holdout bank in clean). |
| **Conditional Imputation & Forecasting: `ETTh1`/`Energy` (`W=48`), `MuJoCo` (`W=100`), `Solar` (`W=192`)** | Strict train-only chronological (`ETTh1`/`Energy`), NRTSI `80/20` (`MuJoCo`), GluonTS rolling 7-window (`Solar`, `168→24`, all `137` dims) | `W = 48 / 100 / 192`; $m \equiv \mathbf{1}^W$ | `p = 0`; `q = 7 / 26(28) / 14 / 137`; `D` = step index (+ diurnal harmonics on `ETTh1`/`Energy`/`Solar`) | Strict **train-only** scaler; evaluated in raw physical units (and `[0, 1]` for legacy Fig. 6 comparison, fixing `90%` masking bug). | Evaluate **both**: (i) **frozen unconditional DISB + Algorithm 11 SMC** (direct plug-and-play analogue of Diffusion-TS Langevin guidance without retraining) and (ii) **direct paired conditional DISB** (fixed mask / horizon training, matching CSDI/SSSD). |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Diffusion-TS, Dataset, Task`) | Verdict | Strict Evidence (`file:line`) & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **`(Diffusion-TS, Sines, W=24 Unconditional — Table 1)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(promotion to `FULLY_REPRODUCIBLE` pending Stage 6 10-min smoke test)* | Self-contained synthetic generator (`Utils/Data_utils/sine_dataset.py:70–114`), `Config/sines.yaml`, `Tutorial_0.ipynb`, pure PyTorch (`0` custom CUDA ops, `26/26` AST pass). Requires 4 minor documented fixes: (1) install `tensorflow` omitted from `requirements.txt:1–15` (or use clean PyTorch GRU evaluator); (2) replace hardcoded `.cuda()` (`main.py:69`) and `device=0` (`Utils/context_fid.py:23`) for device portability; (3) note `LearnablePositionalEncoding` adds `+3,072` params vs Table 8 (`235,249` vs `232,177`, `transformer.py:416,420`); (4) seed evaluators and replace `display_scores`'s 95% t-CI (`metric_utils.py:14`) with multi-seed SD. |
| **`(Diffusion-TS, MuJoCo, W=24 Unconditional — Table 1)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Self-contained via `dm-control==1.0.12` + `mujoco==2.3.4` (`Utils/Data_utils/mujoco_dataset.py:60–91`, `Config/mujoco.yaml`). Same minor fixes as Sines (`tensorflow` dep, CUDA guard, `+3,072` pos-enc params, evaluator seeding; avoid `Config/mujoco.yaml:62` `test_dataset` which duplicates `seed=123` train trajectories). |
| **`(Diffusion-TS, Stocks / ETTh1 / Energy / fMRI, W=24 Unconditional — Table 1)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Complete training/sampling pipeline (`main.py`, `engine/solver.py`, `Utils/Data_utils/real_datasets.py`, `Config/{stocks,etth,energy,fmri}.yaml`) and evaluation notebooks exist and pass AST; raw upstream data are public (TimeGAN `Stocks`, `ETDataset` `ETTh1`, UCI `Energy`, FMRIB NetSim `sim4.mat`). Requires documented fixes: (1) fetch raw datasets directly (not committed; repo points only to Google Drive `dataset.zip` at `README.md:23`); (2) harmonize row counts (`3,685` vs `3,773` Stocks; `19,735` rows vs `19,711` windows Energy); (3) install missing `tensorflow` + device-portable guard + seeded multi-seed evaluation; (4) run paired `P01_clean` fixing `fMRI` cross-subject windows (`real_datasets.py:184`), `Energy` `rv1=rv2`, and `Stocks` `Close=Adj_Close`. |
| **`(Diffusion-TS, ETTh1 & Energy, Long-Term W=64/128/256 Unconditional — Table 3 & Figs. 7–8)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Core model dynamically supports arbitrary `seq_length` (`gaussian_diffusion.py:63` auto-scales `ff_weight = sqrt(W)/5`; `transformer.py:403–406` selects `ks=5` for `W >= 64`). Requires creating explicit `W=64/128/256` YAML overrides (absent from `Config/`), capping evaluation draw count to `3,000` (`main.py:91` draws multiples of `2001`), plus external dataset fetch and evaluator fixes above. |
| **`(Diffusion-TS, ETTh1 & Energy, W=48 Conditional Imputation 10/25/50/75% & Forecasting 6/12/24/36 — Figs. 5–6, 17–19)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | `main.py:70–87` (`--sample 1 --mode infill|predict`), `fast_sample_infill`, `langevin_fn` (`gaussian_diffusion.py:285–416`), and `noise_mask` (`masking_utils.py:79–144`) all exist and run. Requires creating `W=48` YAMLs with `proportion: 0.9` (shipped YAMLs stay at `W=24`, `proportion=1.0`, and `energy.yaml:70` sets `sampling_steps: 250` vs paper's `200`), wrapping a 5-trial MSE loop, and fixing global `MinMaxScaler` + `47`-step seam overlap in `P01_clean`. |
| **`(Diffusion-TS, ETTh1 & Energy, W=48 Conditional Imputation 90% Missing — Fig. 6 & Fig. 16)`** | **`BLACK_BOX_AVOID`** *(Upstream Masking Bug)* | **Irreconcilable paper-vs-code defect:** `Utils/masking_utils.py:132–141` (`lm=3`, `p_m=1/3`) computes `p_u = (1/3) * (0.9 / 0.1) = 3.0`, silently saturated to `1.0` by `np.random.rand() < p_u`, capping actual stationary missingness at **`75.0%`** instead of `90%`! Published Figure 6 `90% Missing` curves do not measure 90% missingness and must never be copied; re-run only under a corrected masking law. |
| **`(Diffusion-TS, MuJoCo, W=100 Imputation 70/80/90% — Table 4 & Table 6)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Dedicated `Experiments/mujoco_imputation.ipynb` + `Config/mujoco_sssd.yaml` exist with clean train-only `MinMaxScaler` and executed cell outputs (`0.270e-3`, `0.321e-3`, `0.541e-3`). Requires: (1) fetching NRTSI `mujoco_{train,test}.npy` (`8000/2000`, 80/20 split); (2) fixing Cell 4's bug that resets `seed=1984` identically for all 2,000 test trajectories; (3) adding a 5-trial loop; (4) harmonizing `coef=1e-2` vs Table 6 `γ=5e-2` symbol swap. |
| **`(Diffusion-TS, Solar, Forecasting — Table 5 & Fig. 9)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(Requires Protocol Harmonization)* | Runnable via `gluonts==0.12.6`, but split across **two conflicting notebooks**: `Tutorial_2.ipynb` + `Config/solar.yaml` (`solar-energy`, drops 9 of 137 series → `d=128`, **`120 → 72`**, 8 test blocks, single-run MSE `471.73`, reproducing Fig. 9) vs `Experiments/solar_nips_forecasting.ipynb` + `Config/solar_update.yaml` (`solar_nips`, `d=137`, `168 → 24`, **1 single test window `data[6985:]`**, single-run MSE `384.54`, matching Table 5's `375±36`). Neither matches SSSD's 7-window rolling GluonTS split or 5-trial averaging; only compare after harmonizing onto a canonical multi-window GluonTS split. |
| **`(Diffusion-TS, Synthetic Disentanglement, W=160 — App. C.5 & Fig. 12)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Self-contained in `Experiments/view_interpretability.ipynb` + `Config/config.yaml` (runs from scratch with zero external data; harmonize `no=1000` vs paper's `2,000` series). |
| **`(Diffusion-TS, Energy / fMRI / ETTh / Stocks, Cold Start & Irregular Training — Sec. 4.5 & Fig. 11)`** | **`BLACK_BOX_AVOID`** | **Zero implementation in repository:** No script, config, or notebook implements the 10/25/50/75% clean subset split, 10–20% irregular missingness corruption, imputation-restoration, and retraining pipeline; Figure 11 boxplot trial counts are undocumented. |
| **`(Diffusion-TS, All 6 Datasets, Ablations: w/o Interpretability / w/o Transformer / ε-prediction / Table 10 Subsets — Tables 2, 9, 10)`** | **`BLACK_BOX_AVOID`** | **Zero ablation switches in repository** for `w/o Interpretability`, `w/o Transformer`, `ε-prediction`, or Table 10's decomposition subsets (only `use_ff=False` exists as an unwired constructor flag at `gaussian_diffusion.py:54`). |
| **`(External Baselines in Paper Tables 1, 3, 4, 5, 7 & Fig. 6: TimeGAN, TimeVAE, Diffwave, DiffTime, Cot-GAN, CSDI, SSSD, etc.)`** | **`BLACK_BOX_AVOID`** *(via Diffusion-TS repo)* | **Zero baseline code or runner scripts** are included in `Y-debug-sys/Diffusion-TS` (and Appendix C.3 baselines were copied from prior publications). Re-run each open baseline from its own audited upstream repo on Paper 4's canonical shared pipelines (`P01`, `P04`, etc.). |
