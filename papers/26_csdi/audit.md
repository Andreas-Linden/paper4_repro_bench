# Paper Audit: CSDI (`26_csdi`)

* **Paper ID:** `26_csdi` (Category C, Roster #26)
* **Title:** *CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation*
* **arXiv Version Audited:** `arXiv:2107.03502v2` (`cs.LG`, `stat.ML`; v1: `2021-07-07`, v2: `2021-10-27`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed strictly from local arXiv paper files before repository inspection; Stages 2–5 forensically verified against official repository `ermongroup/CSDI` (`HEAD = 7f24a436f08d98853a6b43d4f7f04e5a65ecdf27`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2107.03502v2.pdf`, `tex_src/arxiv_main.tex`, `tex_src/arxiv_files/*.tex`, `tex_src/arxiv_main.bib`, `tex_src/mystyle.sty`, `tex_src/neurips_2021.sty`, and `tex_src/img_files/*.png`). No GitHub repositories or external web resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `tashiro2021csdi`).
* **Authors:** Yusuke Tashiro$^{123*}$, Jiaming Song$^1$, Yang Song$^1$, Stefano Ermon$^1$. *(Note: The superscript asterisk `*` on Yusuke Tashiro has no explanatory footnote anywhere in the compiled PDF or LaTeX source.)*
* **Emails:** `{ytashiro,tsong,songyang,ermon}@cs.stanford.edu`.
* **Affiliations:**
  1. Department of Computer Science, Stanford University, Stanford, CA, USA
  2. Mitsubishi UFJ Trust Investment Technology Institute, Tokyo, Japan
  3. Japan Digital Design, Tokyo, Japan
* **Venue & Formatting Provenance:** Compiled PDF (`2107.03502v2.pdf`, 30 pages) loads `\usepackage[final]{neurips_2021}`, carries the page-1 conference footer **`35th Conference on Neural Information Processing Systems (NeurIPS 2021).`**, and bears the arXiv margin stamp `arXiv:2107.03502v2 [cs.LG] 27 Oct 2021`. `arxiv_meta.xml` confirms `<arxiv:comment>NeurIPS 2021</arxiv:comment>`.
* **Funding Acknowledgements (p. 10):** NSF (`#1651565`, `#1522054`, `#1733686`), ONR (`N000141912145`), AFOSR (`FA95501910024`), ARO (`W911NF-21-1-0125`), and Sloan Fellowship.
* **Abstract Provenance Check (`arxiv_meta.xml` vs. `2107.03502v2.pdf`):** Exact word-for-word match (no discrepancies).
* **Paper-Claimed Code, Library & Dataset URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Official CSDI Code (Abstract p. 1 & `arxiv_meta.xml`):** `https://github.com/ermongroup/CSDI`
  * **Linear Attention Dependency (Forecasting only; Ref. [40], p. 12):** `https://github.com/lucidrains/linear-attention-transformer` (Phil Wang, 2020)
  * **GluonTS Forecasting Benchmark Suite (App. E.2.3 fn. 1, p. 18):** `https://github.com/awslabs/gluon-ts` *(also `http://jmlr.org/papers/v21/19-820.html` in `arxiv_main.bib`, omitted by `unsrt.bst` in compiled PDF)*
  * **Forecasting Raw Dataset Footnote URLs (App. E.2.3 fn. 2–4, p. 18):**
    * `electricity`: `https://archive.ics.uci.edu/ml/datasets/ElectricityLoadDiagrams20112014`
    * `traffic`: `https://archive.ics.uci.edu/ml/datasets/PEMS-SF`
    * `taxi`: `https://www1.nyc.gov/site/tlc/about/tlc-trip-record-data` *(contains a stray space after `.gov/` in `9_appendix.tex` L314, stripped by `\url` in compiled PDF)*
  * **Omitted URLs:** No repository or download URLs are cited in the paper for PhysioNet 2012, Beijing Air Quality PM2.5, Solar, Wikipedia, or any baseline implementation (`GP-VAE`, `V-RIN`, `BRITS`, `GLIMA`, `RDIS`, `SSGAN`, `Latent ODE`, `mTANs`, `GP-copula`, `TransMAF`, `TLAE`, `TimeGrad`), though the text states original implementations were used for `GP-VAE`, `V-RIN`, `BRITS`, `Latent ODE`, and `mTANs`, and `GPyTorch` was used for `Multitask GP`.

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * CSDI is a **conditional denoising diffusion probabilistic model (DDPM / rescaled score-based generative model)** formulated for general missing-value imputation and instantiated for multivariate time series $\mathbf{X} \in \mathbb{R}^{K \times L}$ ($K$ features, length $L$, observation mask $\mathbf{M} \in \{0, 1\}^{K \times L}$, timestamps $\mathbf{s} \in \mathbb{R}^L$).
  * **Transported object:** Standardized continuous time-series entries directly in data space $\mathbb{R}^{K \times L}$ (no autoencoder or discrete tokenization).
  * **Key distinction from prior diffusion imputation:** Prior methods (Song et al., 2021; Kadkhodaie & Simoncelli, 2020; Mittal et al., 2021) train an unconditional diffusion prior and approximate conditional sampling by perturbing observed values $\mathbf{x}_0^{\text{co}}$ with forward noise at each reverse step. CSDI directly parameterizes the **exact conditional reverse transition** $p_\theta(\mathbf{x}_{t-1}^{\text{ta}} \mid \mathbf{x}_t^{\text{ta}}, \mathbf{x}_0^{\text{co}})$ using a conditional noise-prediction network $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t^{\text{ta}}, t \mid \mathbf{x}_0^{\text{co}})$ that receives clean observations $\mathbf{x}_0^{\text{co}}$ at every denoising step $t = T, \dots, 1$. When no observations are provided ($\mathbf{x}_0^{\text{co}} = \emptyset$), the model reduces to an unconditional generative diffusion model.
* **Fixed-Shape Tensor Formulation & Missing-Data Masking (Section 5 & Appendix D, Fig. 5):**
  * Because observed and target index sets vary per sample, both $\mathbf{x}_0^{\text{co}}$ and $\mathbf{x}_t^{\text{ta}}$ are **zero-padded** to fixed shape $(K, L)$, paired with an explicit binary conditional mask $\mathbf{m}^{\text{co}} \in \{0, 1\}^{K \times L}$ indicating observed conditioning entries: $\boldsymbol{\epsilon}_\theta : (\mathbb{R}^{K \times L} \times \mathbb{R} \mid \mathbb{R}^{K \times L} \times \{0, 1\}^{K \times L}) \to \mathbb{R}^{K \times L}$.
  * **Sampling (Table 1):** $\mathbf{m}^{\text{co}} = \mathbf{M}$, $\mathbf{x}_0^{\text{co}} = \mathbf{m}^{\text{co}} \odot \mathbf{X}$; all missing entries ($1 - \mathbf{m}^{\text{co}}$) are initialized from $\mathcal{N}(\mathbf{0}, \mathbf{I})$ and denoised for $t = T, \dots, 1$. Output is masked by $(1 - \mathbf{m}^{\text{co}})$.
  * **Training with naturally missing data (Appendix D, Eq. 12 & Fig. 5):** To avoid leaking which unobserved entries are genuinely missing vs. held-out targets, genuinely missing indices ($\mathbf{M} = 0$) are filled with dummy zeros inside extended targets $\mathbf{x}_0^{\widehat{\text{ta}}}$ and perturbed by masked noise $\boldsymbol{\epsilon}^{\widehat{\text{ta}}} = (1 - \mathbf{m}^{\text{co}}) \odot \boldsymbol{\epsilon}$. The denoising loss is computed strictly over the known self-supervised imputation targets via target mask $\mathbf{m}^{\text{ta}} = \mathbf{M} - \mathbf{m}^{\text{co}}$:
    $$\min_{\theta} \mathcal{L}(\theta) := \min_{\theta} \mathbb{E}_{\mathbf{x}_0 \sim q(\mathbf{x}_0),\,\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),\,t} \left\| \bigl(\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t^{\widehat{\text{ta}}}, t \mid \mathbf{x}_0^{\text{co}}, \mathbf{m}^{\text{co}})\bigr) \odot \mathbf{m}^{\text{ta}} \right\|_2^2.$$
* **Self-Supervised Masking (Target Choice) Strategies (Section 4.3 & Appendix B.2, Algs. 3–4):**
  1. **Random (Alg. 3):** Samples a target ratio $r \sim \text{Uniform}(0, 100)\%$ per sample and selects $r\%$ of observed values as $\mathbf{x}_0^{\text{ta}}$ (remaining as $\mathbf{x}_0^{\text{co}}$). Used for **Healthcare imputation**; adapted for **Healthcare interpolation** to sample $r\%$ of observed **time points** (masking all features at chosen timestamps).
  2. **Historical (Alg. 4):** Draws another series $\tilde{\mathbf{x}}_0$ from a missing-pattern pool $D_{\text{miss}}$ (default: training set) and sets targets $\mathbf{x}_0^{\text{ta}}$ to the intersection of observed indices of $\mathbf{x}_0$ and missing indices of $\tilde{\mathbf{x}}_0$ (captures consecutive/structured real-world missingness).
  3. **Mix:** Randomly picks *Random* or *Historical* with a **1:1 ratio** per training sample. Used for **Beijing Air Quality PM2.5 imputation** (with months 1, 4, 7, 10 excluded from $D_{\text{miss}}$ to prevent test-mask leakage).
  4. **Test pattern:** Applies the known fixed test missingness pattern directly during training. Used for all five **Forecasting** datasets (last $L_2$ steps of an $L_1 + L_2$ contiguous window masked as targets).
* **Backbone Architecture — 2D Attention DiffWave Residual Network (Section 5 & Appendix E.1, Figs. 3 & 6):**
  * Based on DiffWave (Kong et al., 2021) with **4 residual layers**, **residual channels $C = 64$**, and **8 attention heads** (App. E.2.1, p. 17).
  * **Input projection:** Concatenates $(\mathbf{x}_0^{\text{co}}, \mathbf{x}_t^{\text{ta}})$ of shape $(K, L, 2)$ → `Conv1x1 + ReLU` → $(K, L, 64)$.
  * **Diffusion step embedding:** 128-d sinusoidal embedding (Eq. 13: $\sin/\cos(10^{4i/63} t)$ for $i = 0, \dots, 63$) → `FC + SiLU` → per-layer `Conv1x1 + expand` → $(K, L, 64)$, added to each residual layer's input.
  * **Side information (145 channels total):** Concatenates expanded (i) **128-d sinusoidal timestamp embedding** of $\mathbf{s}$ (Eq. 14: $\sin/\cos(s_l / \tau^{i/64})$ with $\tau = 10000$, $i=0,\dots,63$), (ii) **16-d learnable categorical feature embedding** for each of $K$ features, and (iii) **1-d conditional mask $\mathbf{m}^{\text{co}}$** → per-layer `Conv1x1` → $(K, L, 128)$, added before gated activation.
  * **2D Factorized Attention (Fig. 3):** Inside each residual layer, replaces 1D dilated convolutions with two sequential 1-layer Transformer encoders:
    1. *Temporal Transformer layer:* Reshapes to $(1, L, C) \times K$ and applies self-attention across time length $L$ independently per feature.
    2. *Feature Transformer layer:* Reshapes to $(K, 1, C) \times L$ and applies self-attention across all $K$ features independently per time step.
    * Uses PyTorch `TransformerEncoder` (1 layer, multi-head attention, feed-forward layers, layer normalization) for imputation and interpolation.
    * **Forecasting modification (App. E.1 & E.2.3):** Substitutes `linear-attention-transformer` (global efficient attention of Shen et al., 2021) for computational efficiency on high-$K$ / long-$L$ forecasting datasets, paired with **random feature subset sampling of size 64** per training batch.
  * **Gating, Residual/Skip Wiring & Output Head (Fig. 6):** Post-attention `Conv1x1` ($C \to 2C$) + projected side info → `Gated activation unit` ($2C \to C$) → split into residual `Conv1x1` (added to next layer's input) and skip `Conv1x1`. Summed skip outputs → `Conv1x1 + ReLU` → `Conv1x1` ($C \to 1$) → element-wise multiplication by $(1 - \mathbf{m}^{\text{co}})$.
* **Diffusion Noise Schedule & Optimization (Appendix E.2.1 & E.2.3):**
  * **Diffusion steps:** $T = 50$.
  * **Noise schedule (Eq. 15):** **Quadratic schedule** from $\beta_1 = 0.0001$ to $\beta_T = 0.5$:
    $$\beta_t = \left(\frac{T - t}{T - 1}\sqrt{\beta_1} + \frac{t - 1}{T - 1}\sqrt{\beta_T}\right)^2.$$
  * **Optimizer & LR schedule:** Adam, initial $\text{lr} = 0.001$, decayed to $0.0001$ at **75%** of total epochs and $0.00001$ at **90%** of total epochs.
  * **Batch size & Epochs:** Imputation & interpolation: batch size `16`, `200` epochs. Forecasting: batch size `8`, epochs per Table 6 (`solar: 50`, `electricity: 100`, `traffic: 200`, `taxi: 300`, `wiki: 300`).
  * **Omitted hyperparameters:** Transformer FFN hidden dimension, dropout rate, weight decay, gradient clipping, checkpoint selection rule (best validation loss vs. final epoch), and random seeds are not specified.
* **Sequence Length, Irregularity & Extrapolation Contract:**
  * Supports variable sequence lengths and irregular observation timestamps via continuous sinusoidal timestamp embeddings $\mathbf{s}$ (Eq. 14) and batch zero-padding with attention padding masks (used on irregular minute-rounded PhysioNet interpolation, up to $48 \times 60 = 2880$ possible time slots; App. E.2.2).
  * For forecasting, generates all $L_2$ future steps across all $K$ features jointly in one conditional reverse diffusion trajectory (non-autoregressive across the forecast horizon), conditioned on the preceding $L_1$ observed steps.
* **Parameter Count & NFE:**
  * **Parameter count:** **~415,000** parameters for the standard 4-layer, 64-channel, 8-head imputation/interpolation model (App. E.2.1, p. 17). Forecasting parameter counts are not reported (depend on $K$ via $16K$ feature embeddings and linear attention modules).
  * **NFE (Number of Function Evaluations):**
    * *Training:* **1** forward pass of $\boldsymbol{\epsilon}_\theta$ per mini-batch (random $t \sim \text{Uniform}\{1, \dots, 50\}$).
    * *Sampling:* **$T = 50$ NFE per generated sample**; all main experiments generate **100 independent samples** per test time series (`Section 6.1`, `App. E.3`), yielding **$50 \times 100 = 5{,}000$ NFE per test series** (Appendix F.4 Fig. 7 explores 5–100 samples, i.e., 250–5,000 NFE).

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (13 Tables Total: 5 in Main Body + 8 in Appendix)

All 13 compiled tables (1 conceptual summary Table 1, 1 dataset specification Table 6, and 11 empirical result tables Tables 2–5 & 7–13; 60 data rows total, 53 empirical data rows) have been extracted verbatim into RFC-4180 CSV files under `tables_paper/`:

| Table # | CSV File | PDF Location | LaTeX Label | Rows | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 4.1, p. 5 | `tab:summaryinput` | 2 | Conceptual summary of $\mathbf{x}_0^{\text{ta}}$ and $\mathbf{x}_0^{\text{co}}$ at sampling vs. training. |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 6.1, p. 7 | `tab:result_prob` | 5 | **Probabilistic imputation CRPS** (mean & SE, 5 trials): Healthcare (10/50/90% missing) & Air Quality; 5 methods. |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 6.1, p. 8 | `tab:result_det` | 7 | **Deterministic imputation MAE** (mean & SE, 5 trials): Healthcare (10/50/90%) & Air Quality; 7 rows incl. cited `BRITS (*)` & `GLIMA (*)`. |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | Sec. 6.2, p. 9 | `tab:result_interp` | 3 | **Irregular interpolation CRPS** (mean & SE, 5 trials): Healthcare (10/50/90% missing time points); 3 methods. |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | Sec. 6.3, p. 9 | `tab:result_forecast` | 5 | **Probabilistic forecasting CRPS-sum** (mean & SE, 3 trials): Solar, Electricity, Traffic, Taxi, Wiki; 5 methods (baselines cited). |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | App. E.2.3, p. 17 | `tab:data_forecasting` | 5 | Forecasting dataset specs ($K$, total time steps, $L_1$, $L_2$, test samples, training epochs) for all 5 datasets. |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | App. F.1, p. 19 | `tab:ablation` | 6 | **2D attention architecture ablation** (MAE & CRPS; 3 trials for ablations): Healthcare (10%) & Air Quality; 6 variants. |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | App. F.2, p. 20 | `tab:NLL` | 4 | **Noise schedule NLL (ELBO upper bound) & CRPS** (mean, 3 trials): Healthcare (10%) & Air Quality; GP-VAE + 3 CSDI schedules. |
| **Table 9** | [`tables_paper/table_9.csv`](tables_paper/table_9.csv) | App. F.3, p. 21 | `tab:result_det_rmse` | 6 | **Deterministic imputation RMSE** (mean & SE, 5 trials): Healthcare (10/50/90%) & Air Quality; adds cited `SSGAN (*)`. |
| **Table 10** | [`tables_paper/table_10.csv`](tables_paper/table_10.csv) | App. F.3, p. 21 | `tab:result_interp_rmse` | 6 | **Irregular interpolation MAE & RMSE** (mean & SE, 5 trials): Healthcare (10/50/90%); 3 methods × 2 metrics. |
| **Table 11** | [`tables_paper/table_11.csv`](tables_paper/table_11.csv) | App. F.3, p. 21 | `tab:result_forecast_CRPS` | 4 | **Probabilistic forecasting CRPS** (mean & SE, 3 trials): Solar, Electricity, Traffic, Taxi, Wiki (omits `TimeGrad`; baselines cited). |
| **Table 12** | [`tables_paper/table_12.csv`](tables_paper/table_12.csv) | App. F.3, p. 21 | `tab:result_forecast_MAE` *[sic]* | 4 | **Probabilistic forecasting MSE** (mean & SE, 3 trials): Solar, Electricity, Traffic, Taxi, Wiki (omits `TimeGrad`; `TransMAF` lacks SE). |
| **Table 13** | [`tables_paper/table_13.csv`](tables_paper/table_13.csv) | App. F.5, p. 21 | `tab:result_choicestrategy` | 3 | **Target choice strategy ablation** (CRPS & MAE, 5 trials): Air Quality (`random`, `historical`, `mix`). |

* **Boldface Highlight Audit (All 11 Empirical Tables Verified — Zero Bolding Arithmetic Errors):**
  * **Table 2 (CRPS):** `CSDI` bolded in all 4 columns (`0.238`, `0.330`, `0.522`, `0.108`).
  * **Table 3 (MAE):** `CSDI` bolded in all 4 columns (`0.217`, `0.301`, `0.481`, `9.60`).
  * **Table 4 (Interpolation CRPS):** `CSDI` bolded in all 3 columns (`0.380`, `0.418`, `0.556`).
  * **Table 5 (Forecasting CRPS-sum):** `TLAE` on `solar` (`0.124`), `CSDI` on `electricity` (`0.017`), `traffic` (`0.020`), and `wiki` (`0.047`), `TimeGrad` on `taxi` (`0.114`).
  * **Table 7 (2D Attention Ablation):** `2D attention (proposed)` bolded in all 4 columns (`0.217`, `0.238`, `9.60`, `0.108`).
  * **Table 8 (NLL & CRPS):** `proposed quad. (large min. noise)` bolded for NLL (`<0.07`, `<-0.70`); `proposed quad. (in paper)` bolded for CRPS (`0.238`, `0.108`).
  * **Table 9 (Imputation RMSE):** `CSDI` bolded in all 4 columns (`0.498`, `0.614`, `0.803`, `19.30`).
  * **Table 10 (Interpolation MAE & RMSE):** `CSDI` bolded on all 3 MAE columns (`0.362`, `0.394`, `0.518`) and 10%/50% RMSE (`0.722`, `0.700`); **`mTANs` bolded on 90% RMSE (`0.836` vs. CSDI `0.839`)**.
  * **Table 11 (Forecasting CRPS):** `TLAE` on `solar` (`0.335`); `CSDI` on `electricity` (`0.041`), `traffic` (`0.073`), `taxi` (`0.271`), `wiki` (`0.207`).
  * **Table 12 (Forecasting MSE):** `TLAE` on `solar` (`6.8e2`); `CSDI` on `electricity` (`1.1e5`), `traffic` (`3.5e-4`), `taxi` (`1.7e1`); `TransMAF` on `wiki` (`3.1e7`).
  * **Table 13 (Target Strategy):** `random` and `mix` tied and both bolded on CRPS (`0.108(0.001)`); `random` bolded on MAE (`9.58(0.08)` vs. `mix` `9.60(0.04)`).

#### Figures (15 Compiled Figures Covering All 16 Image Assets; 0 Unused Images)

Full visual inspection, caption/text vs. plot-read separation, and pixel-calibrated Figure 7 readings are documented in [`figures_paper.md`](figures_paper.md):
* **Figures 1–3, 5–6** (`keyvisual_ta.png`, `training_ta.png`, `2Dattention2.png`, `training_extend3.png`, `architecture_ta2.png`; pp. 2, 5, 6, 15, 16): Conceptual, training/masking, 2D attention, and full $\boldsymbol{\epsilon}_\theta$ architecture schematics.
* **Figure 4** (`sample_physio_3_21_rev.png`, `sample_pm25_10_8_rev.png`; p. 8): Main-body single-feature imputation comparisons (CSDI vs. GP-VAE on Healthcare 50% and Air Quality).
* **Figure 7** (`numsumples_change_rev.png`; p. 22): Empirical CRPS & MAE sensitivity to sample count $N \in [5, 100]$ across Healthcare (10/50/90%) and Air Quality.
* **Figures 8–11** (`example_rev_missing{01,05,09}_id{3,03}.png`, `example_rev_pm25_id10.png`; pp. 23–26): All-feature imputation grids comparing CSDI vs. GP-VAE (35 features Healthcare, 36 stations Air Quality).
* **Figures 12–15** (`example_rev_condVSuncond_{01,05,09,pm25}.png`; pp. 27–30): All-feature imputation grids comparing CSDI vs. Unconditional diffusion model.

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (7 Distinct Real-World Datasets Across 3 Task Families)

| Dataset | Task(s) | Paper Citation & Source | Features ($K$) | Sequence Length ($L$) / Horizon | Volume / Time Span | Missingness & Ground-Truth Source |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Healthcare (PhysioNet 2012)** | Imputation (Sec. 6.1) | Silva et al. (2012); processed per Cao et al. (2018), Che et al. (2018) | `35` clinical variables | `48` (hourly over 48 h) | `4,000` ICU patient series | ~80% naturally missing; no true missing GT → randomly mask `10% / 50% / 90%` of observed values on test set |
| **Healthcare (PhysioNet 2012, irregular)** | Interpolation (Sec. 6.2) | Silva et al. (2012); processed per Shukla & Marlin (2021), Rubanova et al. (2019) | `35` clinical variables | Variable (timestamps rounded to nearest minute; up to $48 \times 60 = 2880$ possible slots) | `4,000` ICU patient series | Irregular timestamps; randomly mask `10% / 50% / 90%` of **time points** (all observed features at those timestamps) on test set |
| **Air Quality (Beijing PM2.5)** | Imputation (Sec. 6.1) | Yi et al. (2016) [ST-MVL]; processed per Cao et al. (2018), Suo et al. (2020) | `36` monitoring stations | `36` consecutive hourly steps | 12 months (`2014/05/01`–`2015/04/30`) | ~13% structured (non-random) missing values + artificial ground truth whose structured masks mirror the *next* month's missingness |
| **Solar** | Forecasting (Sec. 6.3) | Lai et al. (2018); GluonTS / Salinas et al. (2019) | `137` stations (Alabama) | $L_1 = 168$, $L_2 = 24$ (hourly) | `10,392` total steps; `7` test samples | Complete / seldom missing; future $L_2$ horizon targets |
| **Electricity** | Forecasting (Sec. 6.3) | UCI ElectricityLoadDiagrams20112014; GluonTS / Salinas et al. (2019) | `370` customers | $L_1 = 168$, $L_2 = 24$ (hourly) | `5,833` total steps; `7` test samples | Complete / seldom missing; future $L_2$ horizon targets |
| **Traffic** | Forecasting (Sec. 6.3) | UCI PEMS-SF (San Francisco freeways); GluonTS / Salinas et al. (2019) | `963` car lanes | $L_1 = 168$, $L_2 = 24$ (hourly) | `7,009` total steps; `7` test samples | Complete / seldom missing; future $L_2$ horizon targets |
| **Taxi** | Forecasting (Sec. 6.3) | NYC TLC Trip Record Data; GluonTS / Salinas et al. (2019) | `1,214` NYC locations | $L_1 = 48$, $L_2 = 24$ (half-hourly) | `1,488` total steps (Jan 2015 train / Jan 2016 test); `56` test samples | Complete / seldom missing; future $L_2$ horizon targets |
| **Wiki** | Forecasting (Sec. 6.3) | GluonTS / Salinas et al. (2019) | `2,000` Wikipedia pages | $L_1 = 90$, $L_2 = 30$ (daily) | `792` total steps; `5` test samples | Complete / seldom missing; future $L_2$ horizon targets |

#### Data Preprocessing & Scaling
* **Training normalization (all tasks, App. E.2.1 p. 17):** *"For training of all tasks, we normalize each feature to have zero mean and unit variance."* Whether normalization statistics (mean, std) are computed exclusively on the training split or across the full dataset is **not stated** in the paper.
* **Evaluation scale (dataset-dependent):**
  * **Healthcare (PhysioNet 2012 — Imputation & Interpolation):** Evaluated on **normalized data** (*"On the healthcare dataset, due to the different scales of features, we evaluate the performance on normalized data following previous studies [BRITS]"*; App. E.2.1 p. 17). Confirmed by standardized-scale MAE (`0.217–0.481`), RMSE (`0.498–0.839`), and Figures 4 (left), 8–10, 12–14.
  * **Air Quality (Beijing PM2.5):** Evaluated on **unnormalized (raw PM2.5) scale** (MAE `9.60`, RMSE `19.30`, and raw y-axes `50–450` in Figs. 4 right, 11, 15). Note: CRPS (Eq. 18) is normalized by $\sum |x_{k,l}|$, which is sensitive to whether mean-centering is inverted prior to CRPS computation; the paper does not explicitly confirm whether Air Quality CRPS and Table 8 NLL are computed on raw or normalized values (Table 8 Air Quality NLL `<-0.70` strongly indicates normalized scale).
  * **Forecasting (Solar, Electricity, Traffic, Taxi, Wiki):** Preprocessed via Salinas et al. (2019) / GluonTS; normalized per feature for CSDI training, and evaluated on **original raw scale** (confirmed by Table 12 MSE magnitudes matching raw GluonTS units: `1.1e5` Electricity, `3.5e-4` Traffic, `3.5e7` Wiki).
* **Irregular timestamp handling (PhysioNet Interpolation, App. E.2.2 p. 17):** Observation times rounded to nearest minute ($48 \times 60 = 2880$ possible time points); variable-length series are zero-padded within each mini-batch with attention padding masks preventing padded tokens from influencing outputs.
* **Unspecified preprocessing details:** Hourly aggregation operator (mean vs. last value) for PhysioNet imputation; handling of static descriptors or completely missing features during normalization; training sliding-window stride/construction on Air Quality (non-overlapping is stated only for test months).

#### Split Topologies & Authors' Exact Motivations

1. **Healthcare Imputation & Interpolation (PhysioNet 2012) — `5-FOLD RANDOM ENTITY CV` + Synthetic Test Masking (`10% / 50% / 90%`):**
   * **Topology (App. E.2.1, p. 16):** Randomly partitions the 4,000 ICU time series into 5 equal folds (`800` patients each). Across 5 runs, each fold serves once as test data (`20%`); the remaining 4 folds (`3,200` patients, `80%`) are randomly split into training and validation at a **`7:1` ratio** (`70%` = 2,800 train, `10%` = 400 val).
   * **Test target construction:** Randomly holds out `10%`, `50%`, or `90%` of observed **entries** (imputation, Sec. 6.1) or observed **time points** across all features (interpolation, Sec. 6.2) as test ground truth.
   * **Authors' exact motivation:**
     * *Synthetic test masking:* Section 6.1 (p. 7): *"Since the dataset has no ground-truth, we randomly choose 10/50/90% of observed values as ground-truth on the test data."* Section 6.2 (p. 9): *"Since the dataset has no ground-truth, we randomly choose 10/50/90% of time points and use observed values at these time points as ground-truth on the test data."*
     * *Training strategy alignment:* Section 6.1 (p. 7): Adopts the *Random* target choice strategy for Healthcare *"based on the missing patterns of each dataset"* (since test missingness is synthetic random masking).
     * *5-fold protocol:* Enables 5-trial mean and standard error estimation over the 4,000-patient cohort while aligning with prior PhysioNet benchmarks (`BRITS`, `GRU-D`, `mTANs`, `Latent ODE`).

2. **Air Quality Imputation (Beijing PM2.5) — `FIXED PERIODIC MONTHLY TEST HOLDOUT` (Months 3, 6, 9, 12) + Rolling Single-Month Validation (`5` Runs) + Leakage-Filtered Mask Pool:**
   * **Topology (App. E.2.1, p. 16):**
     * *Test set (fixed across runs):* **3rd, 6th, 9th, and 12th months** of the 12-month series (`2014/05/01`–`2015/04/30`), segmented into **non-overlapping 36-step sequences**. When a month's length is not divisible by 36, the final 36-step window overlaps the preceding window, and overlapping steps are **excluded from metric aggregation**.
     * *Train / Validation splits (5 runs):* From the remaining 8 months (`1, 2, 4, 5, 7, 8, 10, 11`), each run selects **1 month as validation** and uses the remaining **7 months as training**. *(Which 5 of the 8 months were used as validation across the 5 trials is not specified.)*
     * *Historical mask pool ($D_{\text{miss}}$) filtering:* **Excludes months 4, 7, 10, and 1** from $D_{\text{miss}}$ (they remain in training/validation data for values, but their missingness masks are excluded from the *Historical* target-sampling pool).
   * **Authors' exact motivations:**
     * *Periodic quarterly test months:* Follows `Yi et al. (2016) [ST-MVL]` (capturing seasonal variation across all 4 quarters of the year).
     * *Non-overlapping 36-step test chunking:* App. E.2.1 (p. 16): *"To avoid evaluating imputation for each missing value multiple times, we separated the test data of each month every 36 consecutive time steps without overlap."*
     * *Excluding months 4, 7, 10, and 1 from $D_{\text{miss}}$ (explicit anti-leakage design):* App. E.2.1 (p. 16): *"We note that we excluded the 4th, 7th, 10th, and 1st months from missing pattern dataset for the historical strategy, because these months were used for creating missing patterns of the artificial ground-truth."*
     * *Mix target strategy:* Chosen to combine structured missing-pattern learning with random generalization (*"based on the missing patterns of each dataset"*, Sec. 6.1 p. 7), though Appendix F.5 (Table 13) subsequently reveals *Random* (`0.108` CRPS, `9.58` MAE) slightly beats or ties *Mix* (`0.108`, `9.60`) and outperforms *Historical* (`0.113`, `10.12`) due to train–test missing-pattern shift.

3. **Probabilistic Forecasting (`solar`, `electricity`, `traffic`, `taxi`, `wiki`) — `CHRONOLOGICAL ROLLING-WINDOW HOLDOUT` (GluonTS Splits) + Tail-5 Validation:**
   * **Topology (App. E.2.3, p. 18 & Table 6, p. 17):** Uses the standard chronological train/test splits from Salinas et al. (2019) / GluonTS (e.g., `taxi`: January 2015 train, January 2016 test; `5` to `56` chronological test forecast windows per Table 6). Holds out the **last 5 samples of training data** as the validation set. During training, randomly samples contiguous $(L_1 + L_2)$ time windows and sets the final $L_2$ steps as targets (*Test pattern* strategy), subsampling `64` features per batch. Evaluated over **3 runs** with different random seeds.
   * **Authors' exact motivations:**
     * *Direct comparability with published forecasting baselines:* Section 6.3 (p. 9) & App. E.2.3 (p. 18) follow the exact GluonTS splits and horizon settings ($L_1, L_2$) of Salinas et al. (2019) and Nguyen & Quanz (2021) so baseline scores (`GP-copula`, `TransMAF`, `TLAE`, `TimeGrad`) can be cited verbatim from original papers.
     * *Feature subset sampling (`64` features) & dataset-specific epochs (`50–300`):* App. E.2.3 (p. 18): *"Since the number of features $K$ is large, we adopted subset sampling of features for training... Due to the subset sampling, we need large epochs when the number of features $K$ is large. Therefore, we set training epochs based on the number of features and the validation loss."*

#### Evaluation Protocol (Section 6 & Appendix E.3)
* **Sample Approximation:** Generates **`100` independent samples** per test time series to approximate the predictive distribution $F$ over each missing/forecast target (`Section 6.1`, `App. E.3`).
* **CRPS (Probabilistic Imputation, Interpolation, and Forecasting App. F.3; Eqs. 16–18):**
  * Pinball / quantile loss $\Lambda_\alpha(q, z) := (\alpha - \mathbb{I}_{z < q})(z - q)$, integrated via **19 discrete quantile ticks** at step `0.05` ($\alpha_i = 0.05i$, $i = 1, \dots, 19$):
    $$\textrm{CRPS}(F^{-1}, x) \simeq \frac{1}{19}\sum_{i=1}^{19} 2\Lambda_{0.05i}\bigl(F^{-1}(0.05i), x\bigr).$$
  * Reported as the **globally magnitude-normalized average** over all target indices $(k, l)$:
    $$\frac{\sum_{k, l} \textrm{CRPS}(F_{k,l}^{-1}, x_{k,l})}{\sum_{k, l} |x_{k,l}|}.$$
* **CRPS-sum (Probabilistic Forecasting Primary Metric, Table 5; Eq. 19):**
  * Evaluates CRPS on the empirical distribution $F$ of the **sum across all $K$ features** at each forecast time step $l$ (capturing cross-feature joint dependencies), normalized by $\sum_{k, l} |x_{k,l}|$:
    $$\frac{\sum_{l} \textrm{CRPS}\bigl(F^{-1}, \sum_{k} x_{k,l}\bigr)}{\sum_{k, l} |x_{k,l}|}.$$
* **Deterministic Metrics (MAE, RMSE, MSE — Tables 3, 7, 9, 10, 12, 13):**
  * Section 6.1 (p. 8) defines CSDI deterministic imputations as the **median of 100 generated samples** (evaluated by MAE in Table 3; corresponding RMSE in Table 9, interpolation MAE/RMSE in Table 10, and forecasting MSE in Table 12 do not explicitly state whether the median or mean of the 100 samples is used for L2 metrics).
* **Negative Log-Likelihood / ELBO (Table 8, App. F.2):** Reported as variational upper bounds (`<val`) across 3 noise schedules vs. GP-VAE, solely to argue that ELBO is hypersensitive to $\beta_{\min}$ and poorly correlated with sample quality/CRPS.
* **Replicates, Uncertainty & Baseline Sourcing:**
  * Reports **mean and standard error (SE)** over **5 trials** (Tables 2, 3, 4, 9, 10, 13) or **3 trials** (Tables 5, 7, 8, 11, 12).
  * Re-executed baselines (with original implementations/hyperparameters; App. E.2 p. 16 also mentions running equal-parameter-count baselines without publishing numbers, claiming performance did not improve in >50% of cases and never beat CSDI): `Multitask GP` (GPyTorch: RBF time kernel + rank-10 IndexKernel feature kernel), `GP-VAE`, `V-RIN`, `BRITS`, `RDIS` (custom settings: 8 models, 108 hidden units, 30% drop rate, threshold 0.1, update epoch 200, 1000 epochs), `Latent ODE`, `mTANs`, and `unconditional` diffusion.
  * Literature-cited baselines (not re-run): `BRITS (*)` & `GLIMA (*)` (Table 3), `SSGAN (*)` (Table 9), and **all** forecasting baselines (`GP-copula`, `TransMAF`, `TLAE`, `TimeGrad` in Tables 5, 11, 12).
* **Hardware, Runtime & Seeds:** **Completely omitted** — no GPU model, wall-clock training/sampling duration, or random seeds are reported anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **Systematic Missing Square Root in Forward Diffusion Equations (10 Locations Across Main Body & Appendix):**
   * Immediately after writing the correct Gaussian distribution $q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\alpha_t}\mathbf{x}_0, (1 - \alpha_t)\mathbf{I})$ (Sec. 3.2, p. 3), the paper writes $\mathbf{x}_t = \sqrt{\alpha_t}\mathbf{x}_0 + (1 - \alpha_t)\boldsymbol{\epsilon}$ — **omitting the square root on $(1 - \alpha_t)$** — in **10 distinct locations**: Sec. 3.2 prose & Eq. (4) (p. 3), Sec. 4.2 prose (p. 5), App. A Eqs. (9)–(10) (p. 13), App. B Algorithm 1 line 7 (p. 13), App. C.1 prose & App. C.2 prose + Eq. (11) (p. 14), and App. D prose (p. 15). Because $(1 - \alpha_t)$ is the variance, the standard deviation multiplier must be $\sqrt{1 - \alpha_t}$.
2. **Incorrect Reverse-Process DDPM Parameterization in Eqs. (2), (3), and (5) (Sec. 3.2–3.3, pp. 3–4):**
   * Eq. (3) writes $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = \frac{1}{\alpha_t}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \alpha_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right)$, where $\alpha_t := \prod_{i=1}^t \hat{\alpha}_i$ and $\hat{\alpha}_t := 1 - \beta_t$. In Ho et al. (2020), the leading factor is $\frac{1}{\sqrt{\hat{\alpha}_t}} = \frac{1}{\sqrt{1 - \beta_t}}$, **not** $\frac{1}{\alpha_t}$ (which diverges exponentially as $\alpha_t \to 0$).
   * Eqs. (2) and (5) write the Gaussian covariance as $\sigma_\theta(\cdot)\mathbf{I}$ (missing the exponent `2`), while Eq. (3) defines $\sigma_\theta = \tilde{\beta}_t^{1/2}$, making the written covariance $\tilde{\beta}_t^{1/2}\mathbf{I}$ instead of $\tilde{\beta}_t\mathbf{I}$.
3. **Table 12 Extreme Standard-Error Anomaly (`GP-copula` on `wiki`):**
   * Table 12 (p. 21) reports `GP-copula` MSE on `wiki` as **`4.0e7(1.6e9)`**, where the stated standard error (`1.6e9`) is **40× larger** than the mean (`4.0e7`), almost certainly a transcription/exponent typo carried from or introduced while copying prior results. Similarly, `GP-copula` on `taxi` exhibits huge standard errors near the mean (`0.208(0.183)` in Table 5; `0.360(0.201)` in Table 11).
4. **Section 6.3 Prose Omits CSDI's Win on `wiki` in Table 5:**
   * Section 6.3 (p. 9) states *"In Table 5, CSDI outperforms the baselines for **electricity and traffic** datasets"*, neglecting to mention **`wiki`**, where Table 5 bolds CSDI (`0.047(0.003)`) ahead of `TimeGrad` (`0.049(0.002)`).
5. **Appendix F.3 Prose Overstates Consistency Between Table 10 and Table 4:**
   * Appendix F.3 (p. 20) states *"Table 10 evaluates MAE and RMSE for interpolation methods. The result is consistent with Table 4."* In Table 4 (CRPS), CSDI wins at all three missingness ratios (10%, 50%, 90%); in Table 10 (RMSE), **`mTANs` (`0.836(0.018)`, bolded)** actually edges out `CSDI` (`0.839(0.009)`) at 90% missing.
6. **Appendix F.4 Prose Overstates `N = 5` Performance vs. Pixel-Calibrated Figure 7:**
   * Appendix F.4 (p. 20) claims *"five or ten samples are enough to estimate good distributions and outperform the baselines."* Pixel calibration of Figure 7 (`numsumples_change_rev.png`, reproducing all `N=100` Table 2–3 entries to `≤ 0.0008` / `0.002`) shows that at **`N = 5`**, CSDI's Healthcare 90% MAE is **`~0.533`**, which is **worse** than `BRITS` (`0.517(0.002)` in Table 3); **`N = 10`** (`~0.511`) is needed to beat BRITS.
7. **Unexplained `2.55` MAE Gap Between Re-Run `BRITS` and Cited `BRITS (*)` on Air Quality (Table 3):**
   * Table 3 (p. 8) reports re-run `BRITS` at `14.11(0.26)` vs. cited `BRITS (*)` at `11.56` on Air Quality (and `0.284(0.001)` vs. `0.278` on Healthcare 10%) without explaining why the authors' re-run of BRITS's original codebase degraded by `+2.55` MAE (+22%) on Air Quality (plausibly caused by non-overlapping 36-step test chunking or withholding 1 training month for validation).
8. **Mixed Trial Counts Inside Tables 7 & 8:**
   * Table 7 caption (p. 19) specifies 3 trials for ablations and Table 8 caption (p. 20) specifies 3 trials, yet the `2D attention (proposed)` row in Table 7 (`0.217(0.001)`, `0.238(0.001)`, `9.60(0.04)`, `0.108(0.001)`) and the `GP-VAE` / `proposed quad. (in paper)` CRPS cells in Table 8 (`0.574`, `0.397`, `0.238`, `0.108`) reproduce the 5-trial numbers from Tables 2 & 3 verbatim rather than fresh 3-trial runs.
9. **Underspecified Split, Normalization & Metric Details:**
   * On Air Quality, 5 trials each select 1 validation month out of 8 non-test months, without stating which 5 months are selected.
   * Normalization statistics scope (training fold only vs. global dataset) is unstated; whether Air Quality CRPS and Table 8 NLL use normalized or raw scale is unstated (Table 8 `<-0.70` implies normalized scale and nats/dim, unit unstated); whether RMSE/MSE use the sample median (as specified for MAE) or sample mean is unstated.
   * All forecasting baselines (Tables 5, 11, 12) and `BRITS (*)` / `GLIMA (*)` / `SSGAN (*)` are cited from external papers rather than re-evaluated under CSDI's exact 19-tick `0.05` quantile discretization and preprocessing pipeline.
10. **Copy-Paste, Provenance & LaTeX/Formatting Defects:**
    * Section 5 (p. 6): *"the feature Transformer layer takes tensors for each time point as inputs to learn **temporal** dependency"* (should be *feature* dependency, as correctly stated in Fig. 3 caption).
    * Page 1 author block prints an unexplained asterisk on `Yusuke Tashiro^{123*}` with no footnote.
    * Table 12 reports **MSE** yet carries the LaTeX label `\label{tab:result_forecast_MAE}`.
    * Table 9 declares 6 columns (`{lccccc}`) for a 5-column table; Table 3 `V-RIN` Air Quality prints 1 decimal on the mean (`25.4(0.62)`) vs. 2 decimals for all other models; Figure 2 omits `_2^2` on `||·||`.
    * Minor typos: `freuquently` (Sec. 6.1 p. 7), `San Fancisco` (App. E.2.3 p. 18), stray space inside Taxi `\url` in `9_appendix.tex` L314, image filename `numsumples_change_rev.png`, and `.bbl`/`.bib` mismatch for Refs. [25] & [42] (`arXiv` in compiled PDF vs. `ICML 2021` in `arxiv_main.bib`).
11. **Zero Compute, Hardware, Runtime, or Seed Disclosure:**
    * Neither GPU hardware, training/sampling wall-clock time, nor random seeds are reported anywhere in the paper—an important reproducibility gap given CSDI's `5,000` NFE per test instance (`T = 50` steps × `100` samples) and quadratic-complexity attention over `48 × 60`-resolution irregular time series.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Licensing, File Tree, Dependencies & AST Verification

The official repository claimed in Paper Abstract (p. 1) was audited locally (read-only) across all 10 Python files, 2 YAML configs, notebook, and pretrained checkpoint:

| Field | Verified Value | Exact Source (`file:line` / Git Metadata) |
| :--- | :--- | :--- |
| **GitHub URL** | `https://github.com/ermongroup/CSDI` | Matches Paper Abstract p. 1 & `README.md:1–2` |
| **Branch & Commit SHA** | `main`, `HEAD = 7f24a436f08d98853a6b43d4f7f04e5a65ecdf27` | `git log`: `2024-03-15`, *"Update exe_forecasting.py"* |
| **License** | **MIT License** | `LICENSE:1–21` (*Copyright (c) 2021 Yusuke Tashiro*) |
| **Static AST Check (`python3 -B`)** | **10 / 10 `.py` files pass `ast.parse`, 0 syntax errors** | 1,460 total lines across 10 Python modules |
| **Custom C++/CUDA Ops** | **None** (pure PyTorch + NumPy/Pandas) | `requirements.txt:1–8`, `diff_models.py`, `main_model.py` |
| **Pretrained Checkpoint** | `save/pretrained/model.pth` (`1,716,818` bytes; `139` float32 tensors) | **`414,065` parameters** (`embed_layer.weight = 560 = 35×16` → `CSDI_Physio`) |

* **Complete Tracked File Tree (18 files):**
  * Root scripts (`10` `.py` files): `download.py` (40 lines), `dataset_physio.py` (177), `dataset_pm25.py` (157), `dataset_forecasting.py` (75), `diff_models.py` (180), `main_model.py` (417), `utils.py` (213), `exe_physio.py` (63), `exe_pm25.py` (70), `exe_forecasting.py` (68).
  * Configs & docs: `config/base.yaml` (26 lines), `config/base_forecasting.yaml` (26 lines), `requirements.txt` (8 lines), `README.md` (60 lines), `LICENSE` (21 lines), `visualize_examples.ipynb`, `data/.gitkeep`, `save/pretrained/model.pth`.
* **Dependency & Runtime Compatibility Audit (`requirements.txt:1–8`):**
  * Lists 8 completely **unpinned** packages: `torch`, `pandas`, `numpy`, `tqdm`, `pyyaml`, `matplotlib`, `wget`, `linear_attention_transformer`.
  * **Missing dependency (`download.py:6, 19`):** `download.py` imports `requests` to fetch PM2.5, yet `requests` is **omitted** from `requirements.txt`.
  * **Unconditional `linear_attention_transformer` coupling (`diff_models.py:5`):** `from linear_attention_transformer import LinearAttentionTransformer` executes unconditionally at module import time even when `is_linear: False` (`config/base.yaml:20`, PhysioNet & PM2.5). Because `linear_attention_transformer` (lucidrains, 2020) is legacy/unmaintained, this blocks clean PhysioNet/PM2.5 execution unless installed or lazily guarded.
  * **Hardcoded CUDA assumptions:** All three entry scripts default `--device cuda:0` (`exe_physio.py:14`, `exe_pm25.py:14`, `exe_forecasting.py:15` — retaining copy-pasted help string `'Device for Attack'`), call `torch.load(...)` **without `map_location=args.device`** (`exe_physio.py:61`, `exe_pm25.py:61`, `exe_forecasting.py:59` — crashing on CPU/macOS when loading CUDA-saved `save/pretrained/model.pth`), and `visualize_examples.ipynb` Cell 2 hardcodes `.cuda()` for Air Quality rescaling.
  * **Zero PyTorch seeding across all 3 entry scripts:** `exe_pm25.py` has **no `--seed` CLI flag at all**; `exe_forecasting.py:16` declares `--seed` (`default=1`) and **never references `args.seed` anywhere in the script**; `exe_physio.py:44` passes `args.seed` solely to `dataset_physio.get_dataloader` (NumPy split & masking) and never calls `torch.manual_seed` for weights, training diffusion steps, or sampling noise.
* **Major Paper Experiment Suites Completely Absent from the Repository:**
  1. **Irregular Healthcare Interpolation (Paper Sec. 6.2, Tables 4 & 10):** Zero minute-rounded (`48×60`) loader, zero variable-length batch padding or `src_key_padding_mask` in `diff_models.py:8–12, 129–140`, and zero timestamp-level random masking (`main_model.py:56–65` masks element-wise across flattened `K*L` only).
  2. **Four of Five Forecasting Datasets (`solar`, `traffic`, `taxi`, `wiki`; Tables 5, 6, 11, 12):** Completely absent from `dataset_forecasting.py:12–15` and `exe_forecasting.py:28–29`.
  3. **2D Attention Ablation Backbones (Table 7) & Schedule NLL/ELBO Evaluation (Table 8):** Completely absent from `diff_models.py`, `main_model.py`, and `utils.py` (only the `quad` vs. `linear` beta schedule branch exists at `main_model.py:33–40`).
  4. **All Paper Baselines (`Multitask GP`, `GP-VAE`, `V-RIN`, `BRITS`, `GLIMA`, `RDIS`, `SSGAN`, `Latent ODE`, `mTANs`, `GP-copula`, `TransMAF`, `TLAE`, `TimeGrad`):** Zero baseline scripts exist anywhere in the repo (only `--unconditional` diffusion is supported via `exe_*.py`).

---

### 2.2 Data Loaders, Acquisition & Scaler-Leakage Forensic Audit

#### Suite 1: PhysioNet 2012 Hourly Imputation (`download.py:11–15`, `dataset_physio.py:1–177`, `exe_physio.py:1–63`)
* **Acquisition (`download.py:11–15`):** Programmatically fetches official PhysioNet Challenge 2012 Set A (`https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz?download`) and extracts to `data/physio`.
* **Hourly Aggregation (`dataset_physio.py:10–45`):** Hardcodes the 35 clinical attributes (`lines 10–13`), truncates `HH:MM` via `extract_hour` (`lines 16–18`), iterates `for h in range(48)` (`line 42`, dropping any `48:00` timestamp), and keeps the **last observed value per hour** (`x.set_index("Parameter").to_dict()["Value"]`, `lines 21–23`).
* **CRITICAL GLOBAL FULL-DATASET SCALER LEAKAGE (`dataset_physio.py:73–119`):**
  * `Physio_Dataset.__init__` processes all 4,000 patients into a single cached file `./data/physio_missing{r}_seed{seed}.pk` **prior to any train/val/test split**, and computes per-feature `mean[k]` and `std[k]` over **all observed entries across all 4,000 patients (train + validation + test combined)** (`lines 104–114`, comment attributing this to `BRITS` `caow13/BRITS`), standardizing the entire dataset at `lines 112–114`.
* **5-Fold Split & Target Masking (`dataset_physio.py:48–54, 144–177`):**
  * `get_dataloader` shuffles `indlist` with `np.random.seed(seed)` (`lines 150–151`), slices 20% fold `nfold` as `test_index` (`lines 154–156`), re-seeds and shuffles `remain_index` (`lines 159–160`), and splits `int(len(dataset) * 0.7)` = 70% train / 10% validation (`lines 161–163`), matching Paper App. E.2.1.
  * `parse_id` (`lines 48–54`) draws `gt_masks` by masking `int(len(obs_indices) * missing_ratio)` observed entries per patient. During training (`main_model.py:198–205`), `CSDI_base.forward(is_train=1)` ignores `gt_mask` and invokes `get_randmask(observed_mask)`; during **validation (`is_train=0`, `line 198–199`)** and **test (`evaluate`, `lines 224–225`)**, it conditions on `gt_mask` and scores `observed_mask - gt_mask`.
* **Evaluation Scale (`exe_physio.py:63`, `utils.py:120`):** Calls `evaluate(..., scaler=1)` (default `mean_scaler=0`), confirming all PhysioNet metrics (CRPS, MAE, RMSE) are evaluated on globally z-scored data.

#### Suite 2: Beijing Air Quality PM2.5 (`download.py:17–40`, `dataset_pm25.py:1–157`, `exe_pm25.py:1–70`)
* **Acquisition (`download.py:17–24`):** Downloads `STMVL-Release.zip` from `https://www.microsoft.com/en-us/research/wp-content/uploads/2016/06/STMVL-Release.zip`, reading `pm25_ground.txt` (ground truth) and `pm25_missing.txt` (artificial masked input; `dataset_pm25.py:39–48`).
* **VALIDATION-MONTH SCALER LEAKAGE (`download.py:26–40`, `dataset_pm25.py:13–27, 65–67`):**
  * `create_normalizer_pm25()` (`download.py:26–39`) excludes test months `[3, 6, 9, 12]` (`lines 32–34`), then computes per-station `mean` and `std` via `df.describe().loc["mean"]` / `loc["std"]` (Pandas sample `ddof=1` std) across **all 8 non-test months `[1, 2, 4, 5, 7, 8, 10, 11]` combined** and caches `./data/pm25/pm25_meanstd.pk`. Every run (`validindex ∈ 0..7`) loads this same scaler (`dataset_pm25.py:13–15`), **leaking the held-out validation month into normalization** (while cleanly excluding test months `[3, 6, 9, 12]`).
* **Exact Calendar Months, Non-Overlapping Test Chunking & Leakage-Excluded `hist_mask` (`dataset_pm25.py:16–106`, `main_model.py:67–80, 231–232`):**
  * Filters by **calendar month** (`df.index.month == month_list[i]`, `line 50`): test = `[3, 6, 9, 12]` (March, June, September, December), train/val pool = `[1, 2, 4, 5, 7, 8, 10, 11]` (`lines 17–26`). `validindex` (`0..7`, default `0` = January at `exe_pm25.py:20`) pops one month for validation (`lines 20–24`).
  * Train & valid generate **stride-1 overlapping 36-step windows** within each month (`current_length = len(current_df) - 36 + 1`, `lines 52–56, 85–87`). Test generates **non-overlapping stride-36 windows** (`lines 73–80`), appending one overlapping tail window if `len(current_df) % 36 != 0` with `cut_length = 36 - len(current_df) % 36` (`lines 81–83`), zeroed out in `target_mask[i, ..., 0:cut_length[i]] = 0` (`main_model.py:231–232`) so no test timestamp is double-counted.
  * `flag_for_histmask = [0, 1, 0, 1, 0, 1, 0, 1]` (`line 19`) cleanly excludes calendar months `[1, 4, 7, 10]` from `index_month_histmask` (`lines 91–106`). Inside `get_hist_mask` (`main_model.py:70–80`), under `mix` (`exe_pm25.py:17`), each batch item draws `mask_choice = np.random.rand()`: `> 0.5` uses `rand_mask[i]`, else multiplies `cond_mask[i] * for_pattern_mask[i - 1]` (wrapping `i = 0` to `-1` in the shuffled batch).
* **Evaluation Scale (`exe_pm25.py:63–70`, `dataset_pm25.py:154–155`):** Passes `scaler = train_std` and `mean_scaler = train_mean`, confirming **PM2.5 CRPS, MAE, and RMSE are all computed on raw unnormalized PM2.5 units**.

#### Suite 3: Probabilistic Forecasting — `electricity` ONLY (`dataset_forecasting.py:1–75`, `exe_forecasting.py:1–68`)
* **Single-Dataset Hardcoding (`dataset_forecasting.py:9–16`, `exe_forecasting.py:28–29`):**
  * Hardcodes `self.history_length = 168`, `self.pred_length = 24`, and ONLY implements `if datatype == 'electricity': datafolder = './data/electricity_nips'; self.test_length = 24*7; self.valid_length = 24*5`. Any other `--datatype` (`solar`, `traffic`, `taxi`, `wiki`) immediately crashes with `UnboundLocalError` (`dataset_forecasting.py:19`) and `NameError` on `target_dim` (`exe_forecasting.py:28–29, 48`).
* **Opaque External Acquisition & VALIDATION-PERIOD SCALER LEAKAGE (`README.md:18–19`, `dataset_forecasting.py:19–44`):**
  * **Zero GluonTS download or preprocessing script** exists in the repo. `README.md:18–19` instructs users to manually download pre-pickled `data.pkl` and `meanstd.pkl` from an external Google Drive folder (`https://drive.google.com/drive/folders/1krZQofLdeQrzunuKkLXy8L_kMzQrVFI_?usp=drive_link`).
  * `dataset_forecasting.py:22–28` blindly loads `(main_data, mask_data)` from `data.pkl` and `(mean_data, std_data)` from `meanstd.pkl`, standardizing the entire sequence via `(main_data - mean_data) / std_data` (`line 28`) without ever fitting scalers on the training split.
  * **Exact Split Index Arithmetic (`dataset_forecasting.py:31–43`):** With `seq_length = 192` (`168 + 24`), `valid_length = 120` (`24 * 5`), `test_length = 168` (`24 * 7`), and GluonTS `electricity_nips` concatenated train+test length `total_length = 5833 + 168 = 6001` (Paper Table 6's `total time step = 5833` is the **GluonTS training-split length**, NOT `len(main_data)`!):
    * **`train` (`lines 32–35`):** `use_index = np.arange(0, total_length - 192 - 120 - 168 + 1, 1) = np.arange(0, 5522, 1)` → `5,522` stride-1 windows spanning indices **`[0, 5713)`** (`last_start = 5521`, `5521 + 192 = 5713`).
    * **`valid` (`lines 36–39`):** `start = total_length - 192 - 120 - 168 + 24 = 5545`, `end = total_length - 192 - 168 + 24 = 5665`, `step = 24` → `use_index = [5545, 5569, 5593, 5617, 5641]` (5 windows whose 24h forecast targets `index+168 : index+192` cover **`[5713, 5833)`**).
    * **`test` (`lines 40–43`):** `start = total_length - 192 - 168 + 24 = 5665`, `end = total_length - 192 + 24 = 5833`, `step = 24` → `use_index = [5665, 5689, 5713, 5737, 5761, 5785, 5809]` (7 rolling daily windows whose 24h forecast targets cover **`[5833, 6001)`**).
  * **Scaler Leakage Analysis:** GluonTS `electricity_nips` provides the training series `[0, 5833)` (`5,833` hours); computing `meanstd.pkl` on the GluonTS training split `[0, 5833)` — matching the repository's identical non-test scaling convention in `download.py:32–36` — **leaks CSDI's 5-day validation period `[5713, 5833)` into the normalization statistics** instead of fitting strictly on `[0, 5713)`. Furthermore, because no script builds `meanstd.pkl`, the repository itself provides zero programmatic guarantee against `[5713, 5833)` (or even `[0, 6001)`) leakage.

---

### 2.3 Model Architecture, Diffusion Math & Code Bugs (`main_model.py`, `diff_models.py`)

* **Stage 1 Paper Math Typos 100% Confirmed as LaTeX Errors (Code Implements Correct DDPM):**
  * **Forward noising (`main_model.py:126`):** `noisy_data = (current_alpha ** 0.5) * observed_data + (1.0 - current_alpha) ** 0.5 * noise` — uses the **correct** $\sqrt{1 - \alpha_t}$ (proving Paper's 10 occurrences of $(1 - \alpha_t)\boldsymbol{\epsilon}$ are LaTeX typos).
  * **Reverse transition (`main_model.py:175–184`):** `coeff1 = 1 / self.alpha_hat[t] ** 0.5`, `coeff2 = (1 - self.alpha_hat[t]) / (1 - self.alpha[t]) ** 0.5`, and for `t > 0`, `sigma = ((1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]) ** 0.5` — uses the **correct** $\frac{1}{\sqrt{\hat{\alpha}_t}}$ prefactor and $\sqrt{\tilde{\beta}_t}$ standard deviation (proving Paper Eqs. 2, 3, 5 are LaTeX typos; note `t = 0` adds zero noise vs. Paper Eq. 3's $\tilde{\beta}_1 = \beta_1$).
  * **Unconditional noisy conditioning (`main_model.py:155–161`):** Uses step-by-step `(alpha_hat[t]**0.5) * noisy_obs + (beta[t]**0.5) * noise` (also fixing Paper App. C.1's missing square root).
  * **Quadratic / Linear schedule (`main_model.py:32–44`):** `np.linspace(beta_start**0.5, beta_end**0.5, 50)**2` (`0.0001` to `0.5`), matching Paper Eq. (15) and `config/base*.yaml:16–19` exactly.
* **Confirmed Bugs & Structural Hazards in `CSDI_Forecasting` & `diff_models.py`:**
  1. **`CSDI_Forecasting` `self.target_dim` Mutation & `feature_id=None` Crash Bug (`main_model.py:322–324, 344–356, 376–381, 398–417`):**
     * During training (`forward(is_train=1)` when `target_dim_base > 64`), `sample_features()` mutates `self.target_dim = 64` (`line 324`).
     * In `evaluate()` (`lines 398–417`), `feature_id` is unpacked (`line 406`) and **never passed** to `self.get_side_info(observed_tp, cond_mask)` (`line 413`, defaulting `feature_id=None`), AND `self.target_dim` is **never restored** to `self.target_dim_base`.
     * Calling `model.evaluate()` directly after training causes `get_side_info` (`line 350`) to take the `else` branch (`self.target_dim == 64 != 370`) and execute `self.embed_layer(None)` (`line 356`) → **`TypeError` crash**! Commit `7f24a436` (*"Update exe_forecasting.py"*) merely applied an external workaround **`model.target_dim = target_dim`** at `exe_forecasting.py:60` without fixing `CSDI_Forecasting.evaluate` itself.
  2. **Hardcoded `max_seq_len = 256` in `get_linear_trans` (`diff_models.py:14–23`):**
     * `LinearAttentionTransformer(..., max_seq_len=256, n_local_attn_heads=0, local_attn_window_size=0)` (`line 20`) is instantiated for **both** `self.time_layer` and `self.feature_layer` when `is_linear=True` (`diff_models.py:121–123`).
     * At evaluation time on `electricity`, `forward_feature` (`diff_models.py:147–149`) passes sequence length **`K = 370 > 256`** into `self.feature_layer` (and `traffic`/`taxi`/`wiki` would pass `963`/`1214`/`2000 > 256`), creating a silent positional-embedding / version-dependent `max_seq_len` overflow hazard.
  3. **Missing Output Mask `(1 - m^co)` vs. Paper Fig. 6 & App. E.1 (`diff_models.py:88–109`):**
     * `diff_CSDI.forward` returns raw `output_projection2` (`lines 107–109`) **without multiplying by `(1 - cond_mask)`** as drawn in Paper Fig. 6 and stated in App. E.1 (p. 16). Masking occurs only in training loss (`* target_mask`, `main_model.py:133`) and input separation (`main_model.py:142–144, 170–172`); `impute()` (`lines 148–187`) returns un-clamped outputs at observed coordinates (later masked out by `eval_points` in `utils.py`, and explicitly overwritten with ground truth in `visualize_examples.ipynb` Cell 3).
* **Undisclosed Architecture & Training Details Verified in Code:**
  * **Transformer FFN width & activation (`diff_models.py:8–12`):** `nn.TransformerEncoderLayer(d_model=64, nhead=8, dim_feedforward=64, activation="gelu")` (tiny `dim_feedforward=64`, `GELU`, default `dropout=0.1` — omitted from paper).
  * **DiffusionEmbedding MLP & Scaling (`diff_models.py:25–57, 73, 103, 180`):** Two `Linear(128, 128) + SiLU` projections (`lines 41–50`, vs. single box in Fig. 6), Kaiming normal `Conv1d` init (`line 27`), zero-initialized `output_projection2.weight` (`line 73`), residual factor `/ math.sqrt(2.0)` (`line 180`), skip factor `/ math.sqrt(4)` (`line 103`).
  * **Timestamp Embedding Order & Values (`main_model.py:46–54`, `dataset_*.py`):** Interleaves `sin`/`cos` (`0::2` / `1::2`) rather than Paper Eq. (14)'s concatenated `[sin, cos]`; all 3 loaders pass simple integer step indices `np.arange(L)` (`dataset_physio.py:136`, `dataset_pm25.py:130`, `dataset_forecasting.py:53`), never calendar/clock timestamps.
  * **Loss Normalization (`main_model.py:134–135`):** Mean squared error per evaluated target entry (`(residual**2).sum() / max(num_eval, 1)`), not raw sum (Paper Eq. 12).
  * **Parameter Count & NFE:** Confirmed **`414,065` parameters** in `save/pretrained/model.pth` for `CSDI_Physio` (`K=35`; matches paper's *"about 415,000"*); **`T = 50`** reverse steps × `n_samples = 100` looped sequentially (`for i in range(n_samples)` at `main_model.py:153`) = **`5,000` NFE per test series**.

---

### 2.4 Training Loop & Evaluation Code Forensic Audit (`utils.py:1–213`)

* **Optimizer & Undisclosed Weight Decay (`utils.py:16–24, 48`):** `Adam(lr=1e-3, weight_decay=1e-6)` with `MultiStepLR(milestones=[int(0.75*epochs), int(0.9*epochs)], gamma=0.1)` (paper omits `weight_decay=1e-6`).
* **DEAD CHECKPOINT SELECTION — VALIDATION NEVER SAVES BEST MODEL (`utils.py:49–74`):**
  * Every `valid_epoch_interval = 20` epochs, `train()` evaluates `valid_loader` across all 50 diffusion steps (`calc_loss_valid`, `main_model.py:105–114`), updates `best_valid_loss`, and **only prints a console message** (`lines 64–71`) — **without saving `model.state_dict()`**! After the loop ends, `line 74` unconditionally saves the **final-epoch weights** to `output_path` and evaluates those final weights (`exe_*.py:61–63`).
* **Exact CRPS Implementation (`utils.py:77–102`):**
  * Unnormalizes `target` and `forecast` via `* scaler + mean_scaler` (`lines 89–90`), computes `torch.quantile(..., q, dim=1)` over `np.arange(0.05, 1.0, 0.05)` (19 ticks, `lines 92–99`), evaluates `2 * sum(abs((forecast - target) * eval_points * ((target <= forecast)*1.0 - q)))` (`lines 77–80`), and divides by `sum(abs(target * eval_points))` (`lines 83–84`) — algebraically matching Paper Eqs. (16)–(18).
* **`CRPS_sum` Denominator Discrepancy vs. Paper Eq. (19) (`utils.py:104–118`):**
  * `calc_quantile_CRPS_sum` sums features first (`target = target.sum(-1)`, `line 108`) and computes `denom = sum(abs(target * eval_points))` (`line 112`) = **$\sum_l |\sum_k x_{k,l}|$** (whereas Paper Eq. 19 writes $\sum_{k,l} |x_{k,l}|$). Equivalent for non-negative domains (`electricity`, `pm25`), but diverges if features have mixed signs (`physio`); also sums all $K$ features unmasked weighted by `eval_points.mean(-1)` (`line 106`), valid only when all features are evaluated simultaneously at target steps. Also printed (`line 213`) but **omitted from `result_nsample{N}.pk`** (`lines 202–209`).
* **Median Used for BOTH MAE and RMSE/MSE (`utils.py:143, 150–159, 204–211`):**
  * Both `mae_total` and `mse_total` evaluate **`samples.median(dim=1).values`** (`line 143` — PyTorch's lower-order median for even `nsample=100`, not the sample mean!) scaled by `scaler` / `scaler**2`. Prints and saves `RMSE = np.sqrt(mse_total / evalpoints_total)` (`lines 204, 210`; raw MSE for Table 12 is not directly printed/saved).
* **No Non-Negativity Clamping (`main_model.py:148–187`, `utils.py:87–160`):**
  * Zero post-sampling clamping (`clamp(min=0)`) exists anywhere in `impute()` or `evaluate()`, permitting negative predicted values on strictly non-negative domains (`Electricity` load, `PM2.5` concentration).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2107.03502v2`) | Stage 2 (Verified Repo Reality, `ermongroup/CSDI @ 7f24a436`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **1. Diffusion Equations (Forward Noise & Reverse Mean/Var)** | 10 locations write $\mathbf{x}_t = \sqrt{\alpha_t}\mathbf{x}_0 + (1-\alpha_t)\boldsymbol{\epsilon}$; Eq. (3) writes $\frac{1}{\alpha_t}$ and $\tilde{\beta}_1=\beta_1$; Eqs. (2), (5) write $\sigma_\theta\mathbf{I}$. | `main_model.py:126, 155–161, 175–184`: exact standard DDPM — **`(1 - alpha)**0.5`**, **`1 / alpha_hat**0.5`**, **`sigma = ((1-alpha[t-1])/(1-alpha[t])*beta[t])**0.5`** for `t > 0` (zero noise at `t=0`). | **HIGH (Paper Typos Confirmed)** — Code is mathematically valid; naive re-implementation from paper equations fails completely. |
| **2. Experiment & Dataset Coverage** | Evaluates 7 datasets across 3 tasks (PhysioNet hourly imputation, PhysioNet irregular `48×60` interpolation, PM2.5 imputation, 5 forecasting datasets: `solar`, `electricity`, `traffic`, `taxi`, `wiki`), 5 attention ablations (Table 7), NLL/ELBO (Table 8), and 13 baselines. | Repo implements **only 3 tasks**: PhysioNet hourly imputation, PM2.5 imputation, and **`electricity` forecasting ONLY** (`dataset_forecasting.py:12–15`, `exe_forecasting.py:28–29`). **Zero code** for irregular interpolation (`src_key_padding_mask` absent), `solar`/`traffic`/`taxi`/`wiki`, Table 7 ablations, Table 8 NLL/ELBO, or any non-diffusion baseline. | **CRITICAL** — Over half of the paper's experiments (Tables 4, 7, 8, 10 and 4/5 of Tables 5, 11, 12) have zero official code. |
| **3. Data Normalization & Scaler Leakage** | App. E.2.1 (p. 17): *"For training of all tasks, we normalize each feature to have zero mean and unit variance."* Does not disclose normalization split scope; Table 6 calls `5833` `"total time step"` for `electricity`. | **Systemic scaler leakage across all 3 loaders:** (a) `dataset_physio.py:104–114` normalizes globally across **all 4,000 patients (train+val+test)**; (b) `download.py:26–39` computes `pm25_meanstd.pk` over all 8 non-test months (**leaking validation month**); (c) `dataset_forecasting.py:24–28` loads opaque Google Drive `meanstd.pkl` (no generation script; `5833` is GluonTS train length `[0, 5833)` including validation `[5713, 5833)`, whereas `data.pkl` must have length `6001` to index test targets `[5833, 6001)` at `lines 40–43`). | **CRITICAL (Leakage & Opacity)** — Violates strict train-only scaling on all 3 suites; `electricity` relies on opaque external Google Drive `.pkl` blobs. |
| **4. Architecture, Output Mask & Linear Attention Bugs** | App. E.1 & Fig. 6: output multiplied by `(1 - m^co)`; single FC+SiLU diffusion block; omits FFN width/dropout; linear attention scales to $K \le 2000$; concatenated `[sin, cos]` time embedding (Eq. 14). | `diff_models.py:8–23, 41–50, 73, 103–109, 180`: **no `(1 - cond_mask)` output multiplication**; two FC+SiLU layers; tiny `dim_feedforward=64` + `GELU`; **`max_seq_len=256`** hardcoded in `get_linear_trans` while `electricity` eval passes **`K = 370 > 256`** (`line 149`); unconditional top-level `linear_attention_transformer` import (`line 5`); `CSDI_Forecasting.evaluate` (`main_model.py:324, 356, 413`) crashes with `feature_id=None` unless `model.target_dim` is reset externally (`exe_forecasting.py:60`); interleaved `sin/cos` on integer `0..L-1`. | **HIGH** — Hidden architectural choices, latent `max_seq_len=256` & `feature_id=None` API bugs, and legacy dependency coupling. |
| **5. Training Loop, Checkpointing & Seeding** | App. E.2.1–E.2.3: Adam `lr=1e-3`, 75%/90% decay; 5 trials (Physio/PM2.5) / *"three times with different random seeds"* (Forecasting); validation set used to tune/monitor models. | `utils.py:16, 49–74`: adds undisclosed `weight_decay=1e-6`; computes `valid_loader` loss every 20 epochs **only to print** — **never saves best-validation checkpoint** (always saves final epoch, `line 74`); **`exe_forecasting.py:16` ignores `--seed`**; `exe_pm25.py` has **no `--seed`**; `exe_physio.py` never seeds PyTorch; `torch.load` omits `map_location` (`exe_*.py:59–61`). | **MEDIUM–HIGH** — Runs are non-deterministic in PyTorch; validation split has zero effect on saved weights. |
| **6. Evaluation Metrics & Post-Processing** | App. E.3 Eq. (19) defines `CRPS-sum` denominator $\sum_{k,l}|x_{k,l}|$; Sec. 6.1 specifies sample median for MAE (leaves RMSE/MSE unspecified); omits negative clamping discussion. | `utils.py:106–118, 143–159, 204–213`: `calc_quantile_CRPS_sum` uses denominator $\sum_l|\sum_k x_{k,l}|$ (`lines 108, 112`, identical only for non-negative data) and is **not pickled** into `result_nsample*.pk`; **lower median** (`samples.median(dim=1)`) used for **both MAE and RMSE** (`lines 143–155`); `MSE` not directly saved; **zero non-negativity clamping** on `Electricity` or `PM2.5`. | **LOW–MEDIUM** — Exact on non-negative `Electricity`/`PM2.5` CRPS/CRPS-sum, but median-for-RMSE/MSE is suboptimal for L2 and negative samples are unclamped. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Head-to-Head Fairness on `P04_electricity_forecast` & `P05_airquality_cond_w96`

* **`P04_electricity_forecast` (`Electricity`, $K = 370$ customers, $168 \to 24$ rolling forecast, 7 test starts covering `[5833, 6001)`): YES — CSDI is the primary Tier-1 baseline.**
  * `ermongroup/CSDI` natively implements `electricity` (`168 -> 24`, 7 rolling 24h test starts) in `dataset_forecasting.py`, `exe_forecasting.py`, and `config/base_forecasting.yaml`, directly defining the `P04` horizon geometry.
  * **Mandatory clean-protocol adapter fixes for CSDI on `P04`:**
    1. Replace opaque Google Drive `data.pkl` / `meanstd.pkl` (`README.md:19`) with Paper 4's deterministic `protocol/prepare.py` loading GluonTS `electricity_nips` (`6,001 × 370`) and fitting per-customer `(mean, std)` **strictly on `[0, 5713)`** (eliminating validation-period leakage; see §4.2).
    2. Patch the 4 confirmed repo defects without altering CSDI's algorithm: (i) fix `CSDI_Forecasting.evaluate` (`main_model.py:398–417`) to restore `self.target_dim = self.target_dim_base` and pass `feature_id`; (ii) raise `max_seq_len = max(256, K, L)` (`>= 370`) in `get_linear_trans` (`diff_models.py:20`) or replace legacy `linear_attention_transformer` with mathematically equivalent PyTorch/linear attention; (iii) wire explicit seeds (`torch`, `numpy`, `random`) and `map_location=device` in `torch.load`; (iv) align checkpoint selection (best validation loss vs. final epoch) and non-negativity post-processing (`raw` vs. `clamp(min=0)`) identically across CSDI and DISB.
    3. Score both models with identical `100`-sample `CRPS`, `CRPS-sum`, `MAE` (median), `RMSE`/`MSE` (both median and mean point estimators), negative-load violation rate, and wall-clock sampling time / NFE (`5,000` NFE for CSDI).
* **`P05_airquality_cond_w96` (Beijing Air Quality PM2.5, $K = 36$ stations, conditional imputation on `W = 96`-hour windows): YES — CSDI is a primary Tier-1 baseline (with `W = 36` ST-MVL parity as an optional secondary anchor).**
  * **Why `P05` upgrades `dataset_pm25.py` to `W = 96` clean protocol:** `dataset_pm25.py` suffers from validation-month scaler leakage (`download.py:26–39`), unseeded runs (`exe_pm25.py`), short 36-hour context windows (`1.5` days, often shorter than multi-day Beijing smog episodes — see Fig. 11), and unclamped negative PM2.5 predictions. Extending to **`W = 96`** (4-day windows) challenges both models on longer synoptic pollution cycles while keeping `(K=36, L=96)` completely native to CSDI's exact PyTorch 2D Transformer (`is_linear=False`, zero subsampling, zero architectural hacks).
  * **Clean-protocol alignment on `P05`:** Retain ST-MVL's seasonally balanced quarterly test months `[3, 6, 9, 12]` with non-overlapping evaluation (zeroing overlap tails via `cut_length`), fit per-station scalers **strictly on the 7 training months** (excluding BOTH test months `[3, 6, 9, 12]` AND the held-out validation month), keep CSDI's anti-leakage exclusion of `[1, 4, 7, 10]` from any historical mask pool, wire explicit seeds and best-validation checkpointing symmetrically, and report both raw and non-negativity-clamped `CRPS`, `MAE`, and `RMSE`.
* **Core Scientific Contrast Isolated on `P04` and `P05`:**
  * **CSDI:** 50-step discrete DDPM in standardized continuous space with DiffWave gated residual blocks, sequential 2D `(temporal → feature)` attention (`64`-feature random train subsampling + linear attention on `P04`; full attention on `P05`), integer-only positional encoding `0..L-1`, and unconstrained Gaussian noise tails (permitting negative loads/PM2.5).
  * **DISB (`WindowAxial`):** Continuous-time / low-NFE Schrödinger Bridge over full `(K, W)` axial windows with deterministic calendar design covariates `D` (hour-of-day, day-of-week, seasonality), train-only non-negative `log1p`/quantile continuous codecs, and direct paired conditional forecasting (`P04`) / masked conditional imputation & Algorithm 11 SMC (`P05`).

### 4.2 CSDI's Validation-Period Scaler Leakage (`[0, 5833)` vs. `[0, 5713)`) & Why `P04` Fits Strictly on `[0, 5713)`

* **Exact `dataset_forecasting.py:9–43` Split Geometry on `electricity_nips` (`len(main_data) = 6,001` = `5,833` GluonTS train + `168` test):**
  * `history_length = 168`, `pred_length = 24`, `seq_length = 192`, `valid_length = 120` (5 days), `test_length = 168` (7 days).
  * **Train windows (`lines 32–35`):** `use_index = 0..5521` → every training observation and target lies strictly inside **`[0, 5713)`** (`5521 + 192 = 5713`).
  * **Validation windows (`lines 36–39`):** `use_index = [5545, 5569, 5593, 5617, 5641]` → 5 rolling 24h forecast targets strictly covering **`[5713, 5833)`**.
  * **Test windows (`lines 40–43`):** `use_index = [5665, 5689, 5713, 5737, 5761, 5785, 5809]` → 7 rolling 24h forecast targets strictly covering **`[5833, 6001)`**.
* **Mechanism of Leakage in CSDI:**
  * `dataset_forecasting.py:24–28` loads pre-pickled `meanstd.pkl` (distributed externally via Google Drive without a generation script) and standardizes all 6,001 steps with it. Under standard GluonTS `electricity_nips` preprocessing — and matching CSDI's verified non-test scaling code in `download.py:32–36` (which includes the PM2.5 validation month in `pm25_meanstd.pk`) and `dataset_physio.py:104–114` (which includes both val and test patients) — `meanstd.pkl` is fit across the entire GluonTS training series **`[0, 5833)`**, **leaking the 5-day validation period `[5713, 5833)`** into the mean and standard deviation before training/validation even begins.
* **Why `P04_electricity_forecast` MUST Fit Scalers Strictly on `[0, 5713)`:**
  1. **Zero temporal look-ahead into validation:** Electricity consumption exhibits strong multi-week seasonal drift and late-period demand shifts; fitting per-customer means, stds, or quantile-codec knots on `[0, 5833)` leaks future amplitude/level statistics from `[5713, 5833)` into model inputs and invalidates validation loss as an unbiased early-stopping/hyperparameter criterion.
  2. **Strict causal parity across architectures:** For quantile/Box-Cox/log1p codecs (such as DISB's continuous bridge encoder), boundary quantiles are even more sensitive to tail observations than z-scores; pinning every method's preprocessing fit strictly to **`[0, 5713)`** guarantees zero validation contamination and identical raw-to-normalized transforms for DISB, CSDI, and all forecasting baselines without relying on opaque third-party `.pkl` artifacts.

### 4.3 Exact DISB `WindowAxial` Packing Contract (`P04_electricity_forecast` & `P05_airquality_cond_w96`)

| Pipeline & Dataset | Split Topology & Strict Scaler Scope | Window `W` & Active / Target Masks | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Encoder Choice & Blockwise Recoupling | Conditioning Mode (vs. CSDI) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P04_electricity_forecast`** (`Electricity`, `370` customers) | `CHRONOLOGICAL_ROLLING_HOLDOUT`: Train `[0, 5713)` (`5,522` stride-1 windows); Val = 5 rolling 24h windows `[5713, 5833)`; Test = 7 rolling 24h windows `[5833, 6001)`. **Scalers fit strictly on `[0, 5713)`** (zero val/test leakage). | `W = 192` (`168` history + `24` horizon); active mask $m \equiv \mathbf{1}^{192}$; conditioning mask $m^{\text{co}} = [\mathbf{1}^{168}, \mathbf{0}^{24}]$ across all `370` channels | `p = 0` (learned per-customer channel embeddings, `370` channels); `q = 370` continuous non-negative hourly loads; `D` = deterministic calendar Fourier basis `(hour-of-day, day-of-week, seasonal phase)` across all `192` steps *(plus matched-input ablation using integer step `0..191` to mirror CSDI)* | Train-only (`[0, 5713)`) per-customer `log1p` + robust/quantile continuous codec guaranteeing non-negative load decoding ($\ge 0$, avoiding CSDI negative-load tails). Axial `(temporal 192 × feature 370)` attention (or blockwise customer-cluster recoupling if VRAM-bound, avoiding CSDI's 64-feature random subsampling train/test mismatch). | **Direct paired conditional forecasting** on `[0:168]` → `[168:192]` (`Test pattern` conditioning matching CSDI; no SMC needed). |
| **`P05_airquality_cond_w96`** (`Beijing PM2.5`, `36` stations) | `FIXED_PERIODIC_MONTHLY_HOLDOUT`: Test = calendar months `[3, 6, 9, 12]` (non-overlapping `W=96` test evaluation; tail overlaps excluded via `cut_length`); Val = 1 held-out month from `[1,2,4,5,7,8,10,11]`; Train = remaining 7 months. **Scalers fit strictly on the 7 training months**; months `[1, 4, 7, 10]` excluded from any historical mask pool. *(Optional `W=36` ST-MVL parity check.)* | `W = 96` (4-day hourly window); observation mask $m^{\text{obs}} \in \{0,1\}^{36 \times 96}$ (~13% natural missingness); conditional mask $m^{\text{co}} \le m^{\text{obs}}$; eval target mask $m^{\text{ta}} = m^{\text{obs}} - m^{\text{co}}$ | `p = 0` (learned 36-station embeddings; optional shared static station coords); `q = 36` continuous non-negative hourly PM2.5 concentrations; `D` = deterministic `(hour-of-day, day-of-week, season)` + relative step `0..95` | Train-only (7 training months) per-station `log1p` + standardization/quantile codec preserving strict PM2.5 $\ge 0$ support; full exact `(36 × 96)` 2D axial temporal–spatial attention without feature subsampling (all 36 stations coupled jointly). | **Direct masked conditional training** (self-supervised *Random* / leakage-filtered *Mix* masking matching CSDI) for primary in-distribution imputation, plus **Algorithm 11 SMC** option for zero-shot arbitrary-mask / long-blackout imputation without retraining. |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Model, Dataset, Task`) | Verdict | Exact `file:line` Evidence & Blocker / Fix Summary |
| :--- | :--- | :--- |
| **`(CSDI, PhysioNet 2012, Hourly Imputation — 10%/50%/90% missing, CRPS/MAE/RMSE; Tables 2, 3, 9)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Complete MIT-licensed pipeline (`download.py:11–15`, `dataset_physio.py:1–177`, `main_model.py:1–288`, `diff_models.py:1–180`, `utils.py:1–213`, `exe_physio.py:1–63`, `config/base.yaml`, plus `save/pretrained/model.pth` with verified `414,065` params); `10/10` `.py` files pass `ast.parse`; correct DDPM math (`main_model.py:126, 175–184`). **Not `FULLY_REPRODUCIBLE`** due to: (1) unpinned `requirements.txt:1–8` omitting `requests` (`download.py:6`) and unconditional legacy `linear_attention_transformer` import (`diff_models.py:5`) even with `is_linear=False`; (2) **global full-dataset scaler leakage** across all 4,000 patients (`dataset_physio.py:104–114`); (3) no PyTorch seeding (`exe_physio.py:15, 44`), missing `map_location` (`exe_physio.py:61`), and final-epoch-only saving (`utils.py:64–74`); (4) all non-diffusion baselines absent. Cleanly runnable with trivial patches. |
| **`(CSDI, Beijing Air Quality PM2.5, 36-step Imputation — CRPS/MAE/RMSE & Target Strategy; Tables 2, 3, 9, 13)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Complete MIT-licensed pipeline (`download.py:17–40`, `dataset_pm25.py:1–157`, `exe_pm25.py:1–70`, `config/base.yaml`), working Microsoft Research downloader, verified non-overlapping `cut_length` masking (`dataset_pm25.py:73–83`, `main_model.py:231–232`), verified anti-leakage `flag_for_histmask` excluding months `[1,4,7,10]` (`dataset_pm25.py:19, 91–106`), and `--targetstrategy {mix,random,historical}` (`exe_pm25.py:17`). **Not `FULLY_REPRODUCIBLE`** due to: (1) **validation-month scaler leakage** in `download.py:26–39` (`pm25_meanstd.pk` fit on all 8 non-test months); (2) zero `--seed` argument in `exe_pm25.py`, unspecified 5-of-8 `validindex` selection, missing `map_location` (`exe_pm25.py:61`), final-epoch-only saving (`utils.py:74`); (3) missing `requests` in `requirements.txt` & unconditional `linear_attention_transformer` import (`diff_models.py:5`); (4) no baselines. Easily patched for `P05_airquality_cond_w96`. |
| **`(CSDI, Electricity, Probabilistic Forecasting 168→24 — CRPS-sum/CRPS/MSE; Tables 5, 11, 12)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Core model (`CSDI_Forecasting`, `main_model.py:291–417`), loader (`dataset_forecasting.py:1–75`), config (`config/base_forecasting.yaml`), and runner (`exe_forecasting.py:1–68`) exist and parse cleanly. **Not `FULLY_REPRODUCIBLE`** due to: (1) **zero GluonTS preprocessing script** — relies on manual Google Drive download of opaque `data.pkl` & `meanstd.pkl` (`README.md:19`, `dataset_forecasting.py:19–26`) with validation-period `[5713, 5833)` scaler leakage risk; (2) legacy `linear_attention_transformer` dependency (`diff_models.py:5, 14–23`) with hardcoded **`max_seq_len=256` < `K=370`** (`diff_models.py:20, 149`); (3) **`CSDI_Forecasting.evaluate` `feature_id=None` / `self.target_dim` state bug** (`main_model.py:324, 356, 413`, patched externally at `exe_forecasting.py:60`), **unused `--seed` flag** (`exe_forecasting.py:16`), missing `map_location` (`exe_forecasting.py:59`), and final-epoch-only saving (`utils.py:74`). Cleanly runnable on `P04_electricity_forecast` once patched and fed raw GluonTS data scaled strictly on `[0, 5713)`. |
| **`(CSDI, Solar / Traffic / Taxi / Wiki, Probabilistic Forecasting — Tables 5, 6, 11, 12)`** | **`BLACK_BOX_AVOID`** | **Zero implementation in repo:** `dataset_forecasting.py:9–16` hardcodes `history_length=168, pred_length=24` and supports ONLY `datatype == 'electricity'` (raises `UnboundLocalError` for any other dataset at `line 19`); `exe_forecasting.py:28–29, 48` raises `NameError` on `target_dim`; zero data/download scripts or Google Drive links exist for `solar`, `traffic`, `taxi`, or `wiki`; `diff_models.py:20` hardcodes `max_seq_len=256` vs. `K = 963 / 1214 / 2000`; all baseline numbers are copied from prior papers (including Table 12 `GP-copula` `wiki` `4.0e7(1.6e9)` SE anomaly). |
| **`(CSDI, PhysioNet 2012, Irregular Minute-Level Interpolation — Tables 4 & 10)`** | **`BLACK_BOX_AVOID`** | **Completely absent from repo:** zero minute-rounded (`48×60`) irregular PhysioNet preprocessor, zero batch sequence padding or `src_key_padding_mask` in `diff_models.py:8–12, 129–140`, zero timestamp-level random target masking (`main_model.py:56–65` masks individual entries only), and zero `Latent ODE` / `mTANs` baseline code. |
| **`(CSDI, 2D Attention Architecture Ablations & Noise-Schedule NLL/ELBO — Tables 7 & 8)`** | **`BLACK_BOX_AVOID`** | **Completely absent from repo:** zero code for `no-temporal`, `no-feature`, `flatten`, `Bi-RNN`, or `dilated conv` ablation backbones in `diff_models.py`, and zero ELBO/NLL evaluation code in `main_model.py` or `utils.py` (only `quad`/`linear` beta schedule toggle at `main_model.py:33–40`). |
| **`(All 13 Non-Diffusion Paper Baselines — Tables 2–5, 9–12)`** | **`BLACK_BOX_AVOID`** | Zero code, configs, or split scripts exist in `ermongroup/CSDI @ 7f24a436` for `Multitask GP`, `GP-VAE`, `V-RIN`, `BRITS`, `GLIMA`, `RDIS`, `SSGAN`, `Latent ODE`, `mTANs`, `GP-copula`, `TransMAF`, `TLAE`, or `TimeGrad` (and Table 3 re-run `BRITS` diverges by `+2.55` MAE from cited `BRITS (*)` without explanation). Never copy published baseline numbers directly; evaluate all baselines on shared clean pipelines `P04`/`P05`. |
