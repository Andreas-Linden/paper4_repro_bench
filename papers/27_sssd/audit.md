# Paper Audit: SSSD (`27_sssd`)

* **Paper ID:** `27_sssd` (Category C, Roster #27)
* **Title:** *Diffusion-based Time Series Imputation and Forecasting with Structured State Space Models*
* **arXiv Version Audited:** `arXiv:2208.09399v3` (`cs.LG`, `stat.ML`; v1: `2022-08-19`, v3: `2023-05-06`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed strictly from local arXiv sources prior to GitHub inspection; Stages 2–5 verified against official repository `AI4HealthUOL/SSSD` (`main`, commit `4d3b7a51c54b658945c0ba0bbb26e5ee1f763bed`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2208.09399v3.pdf`, `tex_src/main.tex`, `tex_src/main.bib`, `tex_src/tmlr.sty`, and `tex_src/figures/**/*.pdf`). No GitHub repositories, web searches, or external resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `alcaraz2022diffusion`).
* **Authors:** Juan Miguel Lopez Alcaraz (`juan.lopez.alcaraz@uol.de`), Nils Strodthoff (`nils.strodthoff@uol.de`).
* **Affiliation:** Division AI4Health, Oldenburg University.
* **Venue, Version & Formatting Provenance:**
  * `arxiv_meta.xml` `journal_ref` & `comment`: *"V3: Updated results for the solar dataset. 36 pages, 13 figures. Version published by Transactions on Machine Learning Research in 2022 (TMLR ISSN 2835-8856) https://openreview.net/forum?id=hHiIbk7ApW. Source code under https://github.com/AI4HealthUOL/SSSD"*.
  * **Publication-year / formatting discrepancy:** `tex_src/main.tex` loads `\usepackage[preprint]{tmlr}` (L7), so the compiled 36-page PDF (`2208.09399v3.pdf`) displays **neither** the TMLR banner **nor** the OpenReview URL — only the arXiv margin stamp `arXiv:2208.09399v3 [cs.LG] 6 May 2023`. Furthermore, `main.tex` L38–40 define camera-ready TMLR macros `\def\month{02}` and `\def\year{2023}` (02/2023), conflicting with `arxiv_meta.xml`'s *"published ... in 2022"*.
  * **v3 Revision Note (`arxiv_meta.xml`):** Explicitly notes **"V3: Updated results for the solar dataset."** In `2208.09399v3.pdf`, Table 4 (p. 11) reports `SSSD^S4` Solar MSE = **`5.03e2 ± 1.06e1`** (`503 ± 10.6`), with Table 22 (p. 28) describing `Train size = 72`, `Test size = 2`, `Sample features = 70` (channel-split factor 2 with 3 padded extra dimensions), and standard scaling using training-set statistics.
  * **Abstract Provenance Check:** `arxiv_meta.xml` summary matches `tex_src/main.tex` / `2208.09399v3.pdf` abstract verbatim.
* **Paper-Claimed Code & External URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Official Source Code (Compiled PDF, Section 5 Conclusion p. 12 & `arxiv_meta.xml` comment):** `https://github.com/AI4HealthUOL/SSSD` (no license stated in paper).
  * **OpenReview Forum (`arxiv_meta.xml` `journal_ref`/`comment` & `tex_src/main.tex` L40 `\def\openreview`, not rendered in `[preprint]` PDF):** `https://openreview.net/forum?id=hHiIbk7ApW`.
  * **LaTeX Math Notation Macro Comment (`tex_src/main.tex` L9, not rendered in PDF):** `https://github.com/goodfeli/dlbook_notation`.
  * **No baseline GitHub URLs** are printed in the compiled PDF; only standard citations/DOIs appear in References (`main.bib`).

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **SSSD (Structured State Space Diffusion)** is a **conditional denoising diffusion probabilistic model (DDPM)** for continuous multivariate time series imputation and forecasting (treating forecasting as a trailing blackout-missing special case).
  * **Transported object:** Continuous real-valued multivariate sequences $x_0 \in \mathbb{R}^{L \times K}$ ($L$ time steps, $K$ channels/features), processed internally as **3D tensors `(B, C, L)`** by projecting the $K$ input channels directly into the $C$-channel diffusion hidden dimension and running diffusion **only along the temporal axis** (inspired by DiffWave for audio).
  * **Contrast with CSDI (Appendix A.1, p. 17):** Unlike CSDI — which introduces an explicit 4D representation `(B, D, K, L)` and alternates temporal and feature self-attention — SSSD maps channels implicitly into `(B, C, L)`. The authors argue this 3D design excels at capturing long-range temporal structure (especially BM/TF) when $K \lesssim 100$, but causes **training convergence issues for $K > 100$** (requiring ad-hoc channel splitting in Appendix A.2).
* **Conditioning Mechanism & Diffusion Modes ($D_0$, $D_1$, RePaint):**
  * Given imputation mask $m_{\text{imp}} \in \{0, 1\}^{L \times K}$ (`1` = observed/conditioned, `0` = target to impute) and natural missing-value mask $m_{\text{mvi}} \in \{0, 1\}^{L \times K}$ (`1` = present in input, `0` = inherently missing), the combined conditioning mask is $M = m_{\text{imp}} \odot m_{\text{mvi}}$.
  * Conditioning tensor passed to $\epsilon_\theta(x_t, t, c)$: $c = \text{Concat}(x_0 \odot M, M)$ (shape `(B, 2*K, L)` in Figure 2).
  * **Two conditional diffusion setups:**
    * **$D_0$:** Forward diffusion noise added to the **entire signal** (loss acts as reconstruction loss on $M=1$ plus imputation loss on $m_{\text{imp}}=0, m_{\text{mvi}}=1$).
    * **$D_1$ (default for all main benchmarks):** Forward noise applied **only to regions to be imputed** ($1 - M$), while observed values ($M = 1$) remain unnoised; loss is evaluated only on target imputed entries where ground truth exists (reconstruction loss vanishes by construction). *(Note: Algorithm 1 & Algorithm 2 pseudocode contain severe bugs reversing/corrupting $D_1$; see Anomaly #2 below.)*
  * **Unconditional baseline (`RePaint`, Setting D):** Unconditionally trained `SSSD^S4` conditioned only at inference time following Lugmayr et al. (2022).
* **Model Variants & Hyperparameters (Section 2.4 & Appendix C Tables 11–16):**
  1. **`SSSD^S4` (primary proposed architecture — Figure 2, Table 15, Table 16):**
     * Modified DiffWave backbone: **`36` residual layers**, **`256` residual channels**, **`256` skip channels**.
     * **Diffusion step embedding:** 3-layer MLP (`T-Emb` → `FC` → `Swish` → `FC` → `Swish`, plus per-layer `FC` to `(B, C, 1)`) of widths **`128, 512, 512`** per Table 15, Figure 2, and Appendix C tuning notes (contradicted by `SSSD^S4` prose on p. 24 writing `128, 256, 256`).
     * **Dual bidirectional S4 layers per residual block:** After adding diffusion embedding, a `1D Conv` doubles channels (`C → 2*C`) → **first bidirectional S4 layer** → `+=` adds `1D Conv`-projected conditioning `(B, 2*K, L) → (B, 2*C, L)` → **second bidirectional S4 layer** → channel split into `Sigmoid` and `Tanh` (gated tanh activation) → residual `1D Conv` (`C → C`) + skip `1D Conv` (`C → Skip C`).
     * **S4 configuration (Table 16):** `1` S4 layer per module, internal state dimension **`N = 64`**, **bidirectional = Yes**, **layer normalization = Yes**, **dropout = `0.0`**, HiPPO-LegS initialization + bilinear discretization + FFT convolution.
     * **Diffusion & optimization (Table 15):** Linear schedule, **`T = 200`** steps, `β_0 = 0.0001`, `β_1 = 0.02` *(contradicted by tuning prose on p. 25 writing `0.001` and `0.5`)*; **Adam**, `lr = 2e-4`, **MSE** loss.
  2. **`SSSD^SA` (SaShiMi-based diffusion imputer — Table 14):**
     * Non-autoregressive **SaShiMi** U-Net (`128`-dim, **`6` residual layers**, pooling factor **`[2, 2]`**, feature expansion **`2`**) using bidirectional S4 (`N = 64`, layer norm, dropout `0.0`) with gated linear units (GLU). Same diffusion embedding (`128, 512, 512`), linear schedule (`T = 200`, `0.0001 → 0.02`), Adam `lr = 2e-4`, MSE loss. Because of `[2, 2]` pooling, sequence length must be divisible by 4 (e.g., `248` instead of `250` on PTB-XL).
  3. **`DiffWave` (adapted baseline — Table 13):**
     * Identical depth/width/diffusion/optimizer to `SSSD^S4` (`36` residual layers, `256` residual/skip channels, `T = 200`, linear `0.0001 → 0.02`, Adam `lr = 2e-4`), retaining bidirectional dilated convolutions instead of S4 layers, paired with SSSD's conditioning and $D_1$ setup.
  4. **`CSDI` & `CSDI^S4` (Table 12):**
     * Official CSDI default config: **`4` residual layers**, **`64` residual channels**, diffusion embedding `128`, feature embedding `128`, time embedding `16`, **quadratic schedule**, **`T = 50`** steps, `β_0 = 0.0001`, `β_1 = 0.5`, `1` temporal self-attention layer (`8` heads) + `1` feature self-attention layer (`8` heads), Adam, `lr = 1e-3`, `weight_decay = 1e-6`, MSE loss.
     * `CSDI^S4` replaces only the temporal self-attention layer with a bidirectional S4 layer (`N = 64`, layer norm, dropout `0.0`), keeping feature self-attention and 4D tensor layout.
* **High-Dimensional Channel-Splitting Workaround ($K > 100$, Appendix A.2, p. 17):**
  * Splits `(B, K, L)` along consecutive channel order into $G$ chunks of size $K/G$ treated as independent samples in the same network (no channel-identity embedding): Electricity `370 → 10 × 37`, PEMS-Bay `325 → 5 × 65`, METR-LA `207 → first 200 → 5 × 40` (drops 7 channels!), Solar `137 + 3 padded → 2 × 70` (evaluates original 137).
* **Bidirectional Context & Downstream Leakage Caveat (Section 2.4, p. 6):**
  * All proposed models are **bidirectional** by default (bidirectional S4). Authors explicitly caution that bidirectional imputation can cause **data leakage** if imputed outputs are fed into a downstream forecasting task (noting causal S4 layers could avoid this, though untested).
* **Parameter Count:** **Not reported anywhere in `2208.09399v3.pdf` or `tex_src/main.tex`** for any model (`SSSD^S4`, `SSSD^SA`, `DiffWave`, `CSDI`, `CSDI^S4`).
* **NFE (Number of Function Evaluations) & Compute:**
  * **Training:** **1 forward pass** per mini-batch at a randomly sampled diffusion step $t \sim \mathcal{U}(1, T)$.
  * **Sampling:** **$T = 200$ sequential reverse-diffusion NFE per generated sample** for `SSSD^S4`, `SSSD^SA`, and `DiffWave` (vs. **`T = 50` NFE** for `CSDI` and `CSDI^S4`). For 100-sample probabilistic tasks (PTB-XL imputation/forecasting, Solar forecasting), this requires **`200 × 100 = 20,000` NFE per test instance**.
  * **Empirical Runtime (Table 8, PTB-XL 50% BM on single NVIDIA A30):** `SSSD^S4` at `T = 200` takes **`36 hours`** training and **`3,740 seconds`** (~62.3 min) sampling vs. **`31 hours`** training and **`627 seconds`** (~10.5 min) sampling at `T = 50` (at a 66% MAE degradation: `0.116 → 0.193`). No runtimes are reported for any other dataset or baseline.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (29 Tables Total: 5 Main Body + 24 Appendix)

All 29 compiled tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (`table_1.csv` through `table_29.csv`, **311 total data rows**: **160 empirical rows across 13 empirical tables** + **151 reference/config rows across 16 hyperparameter, dataset-detail, and training-schedule tables**):

**Part A — Empirical Results Tables (13 Tables, 160 Data Rows):**

| Table # | CSV File | PDF Page | LaTeX Label | Rows | Contents & Key Notes |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **Table 1** | [`table_1.csv`](tables_paper/table_1.csv) | Main, p. 8 | `tab: ptb-xl metrics` | 18 | PTB-XL 20% RM, RBM, BM (`MAE`, `RMSE`); 6 models (`LAMC`, `CSDI`, `DiffWave`, `CSDI^S4`, `SSSD^SA`, `SSSD^S4`); extracts of Table 24 ($D_1$). |
| **Table 2** | [`table_2.csv`](tables_paper/table_2.csv) | Main, p. 9 | `tab: nrtsi metrics` | 9 | MuJoCo 70%, 80%, 90% RM (`MSE × 1e-3`, bracket uncertainty); **contains duplicate `ODE-RNN` row**. |
| **Table 3** | [`table_3.csv`](tables_paper/table_3.csv) | Main, p. 10 | `tab: electricity_main` | 24 | Electricity 10%, 30%, 50% RM (`MAE`, `RMSE`, `MRE`); 8 models. **Caption erroneously names `CSDI^S4`** (absent from table!) and claims all baselines from Du et al. (2022) despite authors training CSDI. |
| **Table 4** | [`table_4.csv`](tables_paper/table_4.csv) | Main, p. 11 | `tab: csdi benchmark` | 5 | **Solar TF (v3 updated!)** (`MSE`); 5 models (`GP-copula`, `TransMAF`, `TLAE`, `CSDI`, `SSSD^S4 = 5.03e2 ± 1.06e1`). |
| **Table 5** | [`table_5.csv`](tables_paper/table_5.csv) | Main, p. 12 | `tab: informer metrics` | 18 | ETTm1 TF across 5 horizons (`24, 48, 96, 288, 672`; `MAE` & `MSE`); 9 models (`LSTNet`..`Autoformer`, `CSDI`, `SSSD^S4`). |
| **Table 6** | [`table_6.csv`](tables_paper/table_6.csv) | App. B.1, p. 20 | `tab: ablation study` | 12 | Architecture ablation (`A: Diffwave`, `B: SSSD^S4 single S4`, `C: SSSD^S4`, `D: RePaint`) on PTB-XL 20% & 50% RM/RBM/BM. **Contains copy-paste error on 20% BM Diffwave (`SSSD^SA` values!) & `1.40-e1` typo.** |
| **Table 7** | [`table_7.csv`](tables_paper/table_7.csv) | App. B.2, p. 21 | `tab: ptb-xl 50` | 9 | PTB-XL 50% RM, RBM, BM (`CSDI`, `DiffWave`, `SSSD^S4`; `MAE`, `RMSE`); retains `1.40-e1` typo. |
| **Table 8** | [`table_8.csv`](tables_paper/table_8.csv) | App. B.3, p. 21 | `tab: ptb-xl diffusion steps` | 2 | Diffusion-step ablation (`T = 50` vs `200`) on PTB-XL 50% BM (`Training time`, `Sampling time`, `MAE`, `RMSE`); `RMSE = 0.267` vs `0.266` in Tables 6/7/9/10. |
| **Table 9** | [`table_9.csv`](tables_paper/table_9.csv) | App. B.4, p. 21 | `tab: ptb-xl generalization benchmarks ratios` | 2 | Train/test missingness-ratio mismatch (`Train 20% BM` vs `Train 50% BM` × `Test 20%` vs `Test 50%`; `MAE`, `RMSE`). |
| **Table 10** | [`table_10.csv`](tables_paper/table_10.csv) | App. B.4, p. 22 | `tab: ptb-xl generalization benchmarks scenarios` | 6 | Train/test scenario mismatch (`RM`, `RBM`, `BM` at 50%; `MAE`, `RMSE`); column-1 header misprinted `MAE` across both sections. |
| **Table 24** | [`table_24.csv`](tables_paper/table_24.csv) | App. E.3, p. 30 | `tab: app_full_ptb` | 30 | Full PTB-XL 20% RM, RBM, BM (`Median`, `LAMC`, `DiffWave D0/D1`, `CSDI`, `CSDI^S4`, `SSSD^SA D0/D1`, `SSSD^S4 D0/D1`). **Third block mislabeled `20% RM on PTB-XL` instead of `20% BM on PTB-XL`!** |
| **Table 25** | [`table_25.csv`](tables_paper/table_25.csv) | App. E.3, p. 31 | `tab: app_all_grin` | 20 | PEMS-Bay & METR-LA 25% RM (`MAE`, `MSE`, `MRE`; 10 models, baselines from Cini et al., 2022). **Second block mislabeled `25% RM on PEMS-Bay` instead of `25% RM on METR-LA`!** |
| **Table 26** | [`table_26.csv`](tables_paper/table_26.csv) | App. E.3, p. 31 | `tab: app_all_ptbxl_pamap2_forecast` | 5 | PTB-XL TF (`MAE`, `RMSE`; `Median`, `CSDI`, `CSDI^S4`, `SSSD^SA`, `SSSD^S4`). LaTeX label preserves dropped `pamap2`. |

**Part B — Hyperparameter, Dataset-Detail & Training-Schedule Tables (16 Tables, 151 Data Rows):**

| Table # | CSV File | PDF Page | LaTeX Label | Rows | Contents |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **Table 11** | [`table_11.csv`](tables_paper/table_11.csv) | App. C, p. 22 | `tab: lamc hyperparameters` | 5 | LAMC grid-search hyperparameter ranges. |
| **Table 12** | [`table_12.csv`](tables_paper/table_12.csv) | App. C, p. 23 | `tab: csdi hyperparameters` | 17 | CSDI / `CSDI^S4` architecture & training hyperparameters. |
| **Table 13** | [`table_13.csv`](tables_paper/table_13.csv) | App. C, p. 23 | `tab: diffwave hyperparameters` | 13 | DiffWave imputer hyperparameters. |
| **Table 14** | [`table_14.csv`](tables_paper/table_14.csv) | App. C, p. 24 | `tab: sssdsa hyperparameters` | 13 | `SSSD^SA` hyperparameters. |
| **Table 15** | [`table_15.csv`](tables_paper/table_15.csv) | App. C, p. 24 | `tab: sssds4 hyperparameters` | 13 | `SSSD^S4` hyperparameters. |
| **Table 16** | [`table_16.csv`](tables_paper/table_16.csv) | App. C, p. 25 | `tab: s4 hyperparameters` | 6 | Shared S4 layer hyperparameters. |
| **Table 17** | [`table_17.csv`](tables_paper/table_17.csv) | App. D, p. 25 | `tab: ptb-xl details` | 8 | PTB-XL 248 & 1000 split/shape details (`198 + 52 = 250 != 248`). |
| **Table 18** | [`table_18.csv`](tables_paper/table_18.csv) | App. D, p. 26 | `tab: electricity details` | 8 | Electricity split/shape details (`Test size 921 > Train size 817`). |
| **Table 19** | [`table_19.csv`](tables_paper/table_19.csv) | App. D, p. 26 | `tab: MuJoCo details` | 7 | MuJoCo split/shape details (lists `50%` missingness never tabulated). |
| **Table 20** | [`table_20.csv`](tables_paper/table_20.csv) | App. D, p. 27 | `tab: pems-bay details` | 8 | PEMS-Bay split/shape & channel-splitting details. |
| **Table 21** | [`table_21.csv`](tables_paper/table_21.csv) | App. D, p. 27 | `tab: metr-la details` | 8 | METR-LA split/shape & channel-splitting details (`207` dataset features → `200` kept). |
| **Table 22** | [`table_22.csv`](tables_paper/table_22.csv) | App. D, p. 28 | `tab: solar details` | 8 | Solar split/shape & channel-splitting details (`Train 72`, `Test 2`, `70` padded features). |
| **Table 23** | [`table_23.csv`](tables_paper/table_23.csv) | App. D, p. 28 | `tab: ettm1 details` | 7 | ETTm1 5-horizon split/shape details (`384 + 672 = 1,056 != 1,052`). |
| **Table 27** | [`table_27.csv`](tables_paper/table_27.csv) | App. E.3, p. 31 | `tab: training proposed` | 5 | Training epochs (`CSDI`/`CSDI^S4`: 200e) vs iterations (`DiffWave`/`SSSD^SA`/`SSSD^S4`: 150k i) on PTB-XL 248 & 1000. |
| **Table 28** | [`table_28.csv`](tables_paper/table_28.csv) | App. E.3, p. 32 | `tab: training epochs csdi` | 11 | CSDI training epochs (`200 (e)`) on Electricity, MuJoCo, and ETTm1. |
| **Table 29** | [`table_29.csv`](tables_paper/table_29.csv) | App. E.3, p. 32 | `tab: training benchmarks` | 14 | `SSSD^S4` training iterations (`150k–350k (i)`) across all 6 external benchmark datasets. |

* **Boldface Highlights Audit (Tables 1–10 & 24–26):**
  * **Table 1 & Table 24:** 20% RM bolds `CSDI^S4` MAE (`0.0031±1e-7`) and `SSSD^S4` (`D_1`) RMSE (`0.0119±1e-4`); 20% RBM & 20% BM bold `SSSD^S4` (`D_1`) on both MAE and RMSE (all numerically best).
  * **Table 2:** 70% & 80% RM bold `CSDI` (`0.24(3)`, `0.61(10)`); 90% RM bolds `SSSD^S4` (`1.90(3)`) (all numerically best).
  * **Table 3:** 10% & 30% RM bold `SSSD^S4` on all 3 metrics; 50% RM bolds `CSDI` on MAE (`0.278±4e-3`) & MRE (`14.93%±1e-3`) and `SSSD^S4` on RMSE (`0.821±1e-4`) (all numerically best, contradicting Table 3's caption claim that `CSDI^S4` outperformed everything).
  * **Table 4:** Bolds `SSSD^S4` (`5.03e2 ± 1.06e1`) (numerically best).
  * **Table 5:** MAE bolds `SSSD^S4` at horizon 24 (`0.361(6)`) and `Autoformer` at 48/96/288/672; MSE bolds `Informer†` at 24 (`0.306`), `Autoformer` at 48/96/672, and `CSDI` at 288 (`0.608(35)`) (all numerically best).
  * **Tables 6, 7, 10, 25, 26:** All bolded values correspond to the column minima (`C: SSSD^S4` in Tables 6–7; `Train RM` for Test RM and `Train RBM` for Test RBM & Test BM in Table 10; `GRIN` in Table 25; `SSSD^SA` MAE `0.087` and `SSSD^S4` RMSE `0.219` in Table 26). Tables 8 & 9 use no bolding.

#### Compiled Figures (13 Compiled Figures Covering 56 PDF Panels + 17 Unused PDF Assets)

Full caption/text separation and visual plot-read observations are documented in [`figures_paper.md`](figures_paper.md):
* **Figure 1** (`rmg.pdf`, `nrmg.pdf`, `bmg.pdf`, `foreg.pdf`, p. 2): Color-scheme and RM/RBM/BM/TF overview.
* **Figure 2** (`sssd_drawio_02_01_2023.pdf`, p. 5): `SSSD^S4` architecture schematic.
* **Figure 3** (`fig3_*.pdf`, p. 8, 6 panels): PTB-XL BM on lead V5 (includes unmentioned `RePaint` panel; gray window ~34%).
* **Figure 4** (`fig4_*.pdf`, p. 11, 4 panels): PTB-XL TF on lead V1 (`L = 248`, ~30% forecast window, contradicting `L = 1000` prose).
* **Figure 5** (`uncond1..4.pdf`, p. 20, 4 panels): PTB-XL BM `RePaint` unconditional training on leads I, V1, V4, aVF (~30% left-edge window).
* **Figures 6–10** (`fig5..fig9_*.pdf`, pp. 33–35, 20 panels): Appendix PTB-XL qualitative comparisons for 50% RM, 50% RBM, 30% BM (V2 & V6), and TF (V3, caption erroneously says "50% BM").
* **Figure 11** (`fig10_1..5.pdf`, p. 35, 5 panels): Appendix ETTm1 TF across horizons 24, 48, 96, 288, 672 (caption typo `384`; exposes severe right-edge & periodic green uncertainty spikes up to `+2.3` on horizons 288 and 672).
* **Figures 12–13** (`fig11_1..6.pdf`, `fig12_1..6.pdf`, p. 36, 12 panels): Appendix Solar TF on 6 channels (full 192-step view & 32-step zoomed view including 8 conditioned steps despite caption claiming "imputed area only"; narrow/under-dispersed bands).
* **17 Unused Assets in `tex_src/figures/`:** Includes dropped `macroauc.pdf` (downstream PTB-XL Macro AUROC bar chart) and `solarwiki.pdf` (dropped Wikipedia forecast panel), plus earlier multi-panel figure drafts.

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets & Preprocessing Overview (7 Compiled Benchmark Datasets — Appendix D, Tables 17–23)

| Dataset | Citation & Claimed Source | Channels ($K$) → Input Chunks | Sequence Length ($L$) | Train / Val / Test Samples | Scaling / Preprocessing Claimed | Tasks & Missingness / Horizons Evaluated |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **PTB-XL** | Wagner et al. (2020), PhysioNet | `12` (no split) | `248` *(imp.; prose also writes `250`)*; `1000` *(TF)* | `248`: `69,764 / 8,772 / 8,812`; `1000`: `17,441 / 2,193 / 2,203` | 100 Hz PhysioNet ECGs (21,837 10s records, 18,885 patients); `248` setting uses 4 crops/record. No amplitude scaling stated. | Imputation: `20%` & `50%` RM, RBM, BM; train/test ratio & scenario mismatch. Forecasting: `800 → 200` (`L=1000`). |
| **MuJoCo** | Rubanova et al. (2019); preprocessed from NRTSI (Shan et al., 2021) | `14` (no split) | `100` | `8,000 / — / 2,000` | Preprocessed trajectories directly from NRTSI (DeepMind Control Suite Hopper, 10,000 trajectories). | Imputation: `70%`, `80%`, `90%` RM *(Table 19 also lists `50%`, never reported)*. |
| **Electricity** | UCI (Dua & Graff, 2017); preprocessed from SAITS (Du et al., 2022) | `370` → **`10 × 37`** | `100` | `817 / (val left out) / 921` *(see Anomaly #9)* | Already normalized per SAITS (15-min kWh usage); consecutive channel splitting into 10 chunks of 37 features; mini-batch `43`. | Imputation: `10%`, `30%`, `50%` RM. |
| **PEMS-Bay** | CalTrans PeMS (Huang et al., 2019 / Li et al., 2018); data from GRIN (Cini et al., 2022) | `325` → **`5 × 65`** | `200` | `1,200 / — / 50` *(240 & 10 windows × 5 chunks)* | First 50,000 of 52,116 5-min steps → 250 windows; **StandardScaler fit on train** applied to train & test; factor-5 channel split; batch `40`. | Imputation: `25%` RM (`150` cond / `50` target). |
| **METR-LA** | LA loop detectors (Li et al., 2018); data from GRIN (Cini et al., 2022) | `207` → **first `200`** → **`5 × 40`** *(7 sensors dropped!)* | `200` | `750 / — / 100` *(150 & 20 windows × 5 chunks)* | First 34,000 steps and first 200 features → 170 windows; factor-5 channel split; batch `50` *(scaling not explicitly restated, says "similar to PEMS-Bay")*. | Imputation: `25%` RM (`150` cond / `50` target). |
| **Solar** *(v3 updated)* | Lai et al. (2018); hourly version from GluonTS (Alexandrov et al., 2020) | `137` + **3 padded** → **`2 × 70`** *(eval on 137)* | `192` | `72 / — / 2` *(36 & 1 windows × 2 chunks)* | **StandardScaler fit on train** applied to train & test (v3 plots/MSE back on original raw scale `0..150`); factor-2 channel split with 3 extra padded dims; batch `36`. | Forecasting: `168 → 24` (`TF`). |
| **ETTm1** | Informer (Zhou et al., 2021) | `7` (no split) | `120, 96, 480, 576, 1,052` *(576/1,056?)* | Train: `33,865`–`34,417`; Test: `11,490, 10,000, 11,420, 10,000, 10,000` | Collected & preprocessed directly from Informer (15-min Chinese county transformer data: oil temp + 6 power loads); batch sizes `65, 127, 17, 14, 4`; **test set subsetted for batching**. | Forecasting: `96→24`, `48→48`, `384→96`, `288→288`, `384→672`. |

#### Split Topologies & Authors' Exact Motivations

1. **PTB-XL — `PATIENT_STRATIFIED_10FOLD_SPLIT` (Official PhysioNet Split, 8 / 1 / 1 folds):**
   * **Topology:** `17,441` train / `2,193` val / `2,203` test (`= 21,837` 10-second ECGs from `18,885` patients) for `PTB-XL 1000`, multiplied exactly 4× via cropping to `69,764 / 8,772 / 8,812` for `PTB-XL 248`. Validation split (`PTB-XL 248`) is used for `SSSD^S4` hyperparameter tuning (Appendix C, p. 25); **all other benchmarks reuse those PTB-XL hyperparameters without dataset-specific retuning**.
   * **Authors' Motivation:** Section 4.2 (p. 7) & Appendix D (p. 25): Follow the official PhysioNet preprocessing/split of Wagner et al. (2020); ECG provides a strong clinical periodic-signal testbed where realistic BM/TF imputation requires capturing consistent multi-beat morphology, and fixing hyperparameters from PTB-XL validation serves *"as a hint for the robustness of the proposed method."*
2. **MuJoCo — `RANDOM_TRAJECTORY_SPLIT` (80 / 20):**
   * **Topology:** `8,000` train / `2,000` test independent simulated Hopper trajectories (`100 × 14`), no validation split stated.
   * **Authors' Motivation:** Section 4.1 (p. 7) & Appendix D (p. 26): *"By convention, there is a 80/20 random split for training and testing. Both data sets were already preprocessed by the NRTSI authors in Shan et al. (2021) to ensure a fair comparison"* so baseline scores can be quoted directly from NRTSI without risk of suboptimal baseline retuning.
3. **Electricity — `REVERSE_CHRONOLOGICAL_SPLIT` (Early-Period Test, Mid-Period Val Dropped, Late-Period Train):**
   * **Topology:** Following SAITS (Du et al., 2022), first 10 months (`2011/01–2011/10`) = **test**, next 10 months (`2011/11–2012/08`) = **validation (explicitly left out)**, final 28 months (`2012/09–2014/12`) = **train** (split into 10 chunks of 37 channels).
   * **Authors' Motivation:** Appendix D (p. 26): Adopted directly from SAITS for baseline comparability, explicitly noting: *"We directly utilize the training and test set leaving the validation set out. We consider this a challenging task due to the fact that the test set contains many clients that were not present in the training set."* Channel splitting (`370 → 10 × 37`) with mini-batch `43` is motivated by faster convergence and *"to ensure that we do not drop any data during training."*
4. **PEMS-Bay & METR-LA — `CHRONOLOGICAL_TAIL_WINDOW_SPLIT` + `FACTOR_5_CHANNEL_SPLIT`:**
   * **Topology:**
     * **PEMS-Bay:** Truncates 52,116 steps to first 50,000 → 250 non-overlapping 200-step windows → first `240` train / last `10` test (4% tail) → ×5 channel chunks (`65` channels each) = `1,200` train / `50` test.
     * **METR-LA:** Truncates to first 34,000 steps and **first 200 of 207 sensors** → 170 non-overlapping 200-step windows → first `150` train / last `20` test (11.8% tail) → ×5 channel chunks (`40` channels each) = `750` train / `100` test.
   * **Authors' Motivation:** Appendix D (pp. 26–27): Explains they work directly with the sensor matrix rather than constructing GRIN's spatial adjacency graph, segmenting into fixed 200-step windows and splitting channels by 5 to stay below SSSD's `~100`-channel convergence ceiling. *(Critical comparability flaw: GRIN baselines copied into Table 25 used 70/10/20% splits over full length and all 207 METR-LA sensors!)*
5. **Solar (v3 Updated) — `CHRONOLOGICAL_TAIL_SPLIT` (Single Test Window × 2 Channel Chunks):**
   * **Topology:** Hourly GluonTS Solar (`137` plants), `192`-step windows (`168` cond + `24` forecast). Uses first `72` chunked samples as train (`2 × 36`) and remaining `2` chunked samples as test (`2 × 1`, i.e., **1 single 24-hour test window** split across 2 halves of 70 features with 3 padded dummy channels excluded from evaluation).
   * **Authors' Motivation:** Appendix D (p. 27): Collected hourly dataset from GluonTS *"as a conventional benchmark"* (`168 → 24`) to compare against published CSDI, GP-Copula, TransMAF, and TLAE MSE numbers, with factor-2 channel splitting + 3 padded dimensions *"to equally split and use all the channels"* while staying under 100 channels per pass. *(Critical comparability flaw: GluonTS/CSDI/TLAE baselines evaluate over 7 rolling 24h test windows, not 1 single window!)*
6. **ETTm1 — `CHRONOLOGICAL_12_4_4_MONTH_SPLIT` (Informer Split, Validation Unused, Test Subsetted):**
   * **Topology:** Original Informer 12-month train / 4-month val (unused) / 4-month test split across 5 horizon-specific rolling-window setups (`96→24`, `48→48`, `384→96`, `288→288`, `384→672`), with test sets subsetted to `10,000` on horizons 48, 288, and 672 (`11,490` on 24; `11,420` on 96).
   * **Authors' Motivation:** Appendix D (p. 28): Collected directly from Informer for standard long-horizon forecasting comparison against Informer/Autoformer; *"As the samples get longer, we utilize smaller batch sizes. Finally, for samples generation, as the test sets are very large with more than 10,000 samples each, we subset the test set in order to obtain batches."*

#### Evaluation Protocol

* **Missingness Masking Strategies (Section 2.1 & Appendix A.3):**
  * **RM (Random Missing):** Uniformly sample `ratio × L` individual time steps independently per channel.
  * **RBM (Random Block Missing):** Partition sequence into contiguous segments of length `ratio × L` (remainder assigned to final segment); randomly pick **one segment independently per channel**.
  * **BM (Blackout Missing):** Partition identically; randomly pick **one single segment shared across all channels**.
  * **TF (Time Series Forecasting):** Deterministic special case of BM spanning the trailing `t` steps across all channels.
  * **Train–Test Mask Alignment:** All main benchmarks train and test on identical missingness scenario and ratio; mismatch robustness is evaluated separately on PTB-XL in Tables 9–10.
* **Metrics Defined & Actually Reported (Appendix E.2, Eqs. 9–12, pp. 29–30):**
  * **ONLY 4 deterministic point-error metrics** are defined and tabulated: **`MAE`**, **`MSE`**, **`RMSE`**, and **`MRE`** (all lower-is-better, evaluated on $m_{\text{eval}} = m_{\text{mvi}} \odot (1 - m_{\text{imp}})$).
  * **ABSENT METRICS — CRITICAL FINDING:** Neither **`CRPS`** (nor any other probabilistic/distributional metric such as NLL or quantile loss) nor **`MAPE`** appears **anywhere** in `2208.09399v3.pdf` or `tex_src/main.tex` — directly contradicting Section 4.1's claim (p. 7) that *"others, incorporate imputations distribution and are therefore specific to probabilistic imputers. We refer to the supplementary material for a discussion on them."*
* **Sampling Aggregation, Trials & Uncertainty Reporting:**
  * **100 generated samples per test instance:** PTB-XL imputation (Tables 1, 7, 24 — `3` trials implied; exact aggregation across 100 samples — mean/median of samples vs. average error across samples — is **not specified**!), PTB-XL forecasting (Table 26 — `100` samples, `3` trials), Solar forecasting (Table 4 — `100` samples, `3` trials).
  * **10 generated samples per test instance:** PTB-XL architecture ablation (Table 6 — `3` trials; **contradicted by identical numbers to Table 1**, see Anomaly #7).
  * **1 generated sample per test instance:** MuJoCo (`3` trials, Table 2), Electricity (`3` trials, Table 3), ETTm1 (`2` trials, Table 5). PEMS-Bay & METR-LA (Table 25) do not state sample count or trial count.
  * **Uncertainties (`±` or `(d)` bracket notation):** Reported for author-trained models (`CSDI`, `CSDI^S4`, `DiffWave`, `SSSD^SA`, `SSSD^S4`), presumptively standard deviation or standard error across trials (definition not explicitly stated; Table 2 caption only defines bracket syntax `0.572(12)` = `0.572 ± 0.012`).
* **Baseline Provenance Protocol (Section 4.1, p. 7):**
  * External baselines are **copied verbatim** from prior papers (NRTSI for MuJoCo, SAITS for Electricity, GRIN for PEMS-Bay/METR-LA, original papers for Solar, Informer/Autoformer for ETTm1).
  * Only **`CSDI`** is re-trained by the authors across PTB-XL, MuJoCo, Electricity, and ETTm1 (Table 28 — NOT re-trained on Solar, PEMS-Bay, or METR-LA; Solar CSDI is copied from Tashiro et al., 2021).
  * `LAMC` on PTB-XL is tuned via **exhaustive grid search directly on the test set** (Appendix C, p. 22).
* **Hardware, Budgets & Reproducibility Gaps:**
  * **Hardware:** Single **NVIDIA A30** GPU (Section 4.1, p. 7).
  * **Training budgets (Tables 27–29):** `CSDI` / `CSDI^S4` trained for `200` epochs; `SSSD^S4` / `SSSD^SA` / `DiffWave` trained for `150,000`–`350,000` iterations (irregular counts like `232,000`, `160,000`, `212,000` in Table 29 with no stopping rule or checkpoint-selection rule stated).
  * **Omitted from paper:** Random seeds (0 seeds reported), parameter counts, learning-rate schedules, validation-checkpoint selection criteria, sample-aggregation formula (mean vs. median of 100 samples before metric vs. mean of 100 per-sample errors), and software/library versions.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **Missing Probabilistic Metrics Contradicting Main-Text Claims (Section 4.1, Section 4.3, Appendix E.2):**
   * Section 4.1 (p. 7) explicitly promises probabilistic distribution-aware metrics described in the supplementary material, and Section 4.3 (p. 11) writes *"$\text{CSDI}^{\text{S4}}$ achieved smaller errors than CSDI on the **three** metrics"* on PTB-XL forecasting. Yet Appendix E.2 defines only 4 deterministic error metrics (`MAE`, `MSE`, `RMSE`, `MRE`), Table 26 has only **two** metrics (`MAE`, `RMSE`), and **`CRPS` (and `MAPE`) never appear anywhere in `2208.09399v3.pdf`**.
2. **Severe Mathematical & Pseudocode Errors in Diffusion Formulation and Algorithms 1–2 (Section 2.2 & Appendix A.4):**
   * Section 2.2 (p. 4, L162 & Eq. 3): Writes $x_t = \sqrt{\alpha_t} x_0 + (1 - \alpha_t)\epsilon$ (missing square root $\sqrt{1-\alpha_t}$) and defines $\alpha_t = \sum_{i=1}^t (1 - \beta_t)$ (**sum instead of product $\prod_{i=1}^t (1 - \beta_i)$**). Eq. (2) writes $x_{t-1}$ instead of $x_{T-1}$; L180 writes *"loss function in **Table** 3"* instead of Equation 3.
   * **Algorithm 1 (`Training step`, p. 18):** Under `D1`, computes `x_std = x_0 ⊙ M + x_std ⊙ (1 - M)` and then plugs it into `x̄ = √ᾱ_t x_0 + √(1 - ᾱ_t) x_std`, which **corrupts observed values** to $(\sqrt{\bar{\alpha}_t} + \sqrt{1-\bar{\alpha}_t}) x_0$ instead of preserving $x_0$! Worse, line `loss = (y ⊙ M - x_0 ⊙ M)^2` computes loss against **$x_0$ instead of noise $\epsilon$** AND masks by **$M$ (observed entries) instead of $1 - M$ (imputed targets)**!
   * **Algorithm 2 (`Sampling algorithm`, p. 19):** Inside the reverse loop `t = T-1..0`, resets `x = x_std ⊙ (1 - M) + C ⊙ M` every iteration using fixed initial noise `x_std` instead of the running iterate `x`; updates `x` using undefined `x_0` instead of `x`; and adds variance `σ_t^2[t]` instead of standard deviation `σ_t[t] = √(β̃_t)`.
   * **Appendix E.1–E.2 equations (pp. 28–30):** Eq. (5) HiPPO omits exponent braces and caret (`(2n+1)^1/2 (2k+1) 1/2`); Eqs. (7)–(8) write $\overline{CAB}^k$ instead of $\overline{C}\overline{A}^k\overline{B}$; Eqs. (9)–(12) divide by $n$ instead of evaluated mask count $\sum m_{\text{eval}}$ and Eq. (12) defines MRE as mean of signed ratios $\frac{|y-\hat{y}|}{y}$ rather than ratio of absolute sums $\frac{\sum|y-\hat{y}|}{\sum|y|}$.
3. **Hyperparameter Self-Contradictions in Appendix C (Table 15 vs. Prose vs. Figure 2):**
   * **Diffusion embedding widths:** Table 15 (p. 24), Figure 2 (p. 5), and Appendix C tuning paragraph (p. 25) state **`128, 512, 512`**, whereas the `SSSD^S4` paragraph immediately below Table 15 (p. 24) states **`128, 256, and 256`**.
   * **Diffusion noise schedule:** Table 15 (p. 24) and `SSSD^S4` prose (p. 24) state **`β_0 = 0.0001`, `β_1 = 0.02`**, whereas the `Hyperparameter tuning` paragraph (p. 25) states **`β_0 = 0.001` and `β_1 = 0.5`**.
4. **Duplicate Row in Table 2 (MuJoCo, p. 9):**
   * `ODE-RNN | 9.86 | 12.09 | 16.47` appears **twice consecutively** verbatim in both `main.tex` (L327–328) and `2208.09399v3.pdf` (p. 9).
5. **Wrong Model & Wrong Baseline Attribution in Table 3 Caption (Electricity, p. 10):**
   * Caption states *"Overall, **$\text{CSDI}^{\text{S4}}$** outperformed all the RM scenarios' baselines metrics even at high levels of missing data."* — **`CSDI^S4` is NOT in Table 3** (the table evaluates `SSSD^S4` and `CSDI`), and on 50% RM `CSDI` beats `SSSD^S4` on MAE (`0.278` vs `0.532`) and MRE (`14.93%` vs `28.5%`).
   * Caption also states *"All baseline results were collected from Du et al. (2022)"*, yet `CSDI` was trained by the authors (confirmed by Table 28, p. 32). Also row `30% RM SSSD^S4` prints `21.8±0%` (misplaced `%`).
6. **Mislabeled Section Headers in Appendix Tables 24 & 25 and Column Header in Table 10:**
   * **Table 24 (p. 30):** Third section header prints **`20% RM on PTB-XL`** instead of **`20% BM on PTB-XL`** (values match Table 1's 20% BM).
   * **Table 25 (p. 31):** Second section header prints **`25% RM on PEMS-Bay`** instead of **`25% RM on METR-LA`** (values correspond to METR-LA; `GRIN` PEMS-Bay MRE prints `%` while all other 19 MRE cells omit `%`).
   * **Table 10 (p. 22):** Column-1 header prints **`MAE`** even though the lower half reports **`50% RMSE`**.
7. **Copy-Paste Error & Sample-Count Contradiction in Table 6 (Architecture Ablation, p. 20):**
   * For `20% BM on PTB-XL`, row `A: Diffwave` reports `4.35e-2±3e-3` (MAE) and `1.16e-1±1e-2` (RMSE) — which are **`SSSD^SA` (`D_1`)**'s numbers from Table 1 (`0.0435±3e-3`, `0.1167±1e-2`), **NOT** `DiffWave` (`0.0451±7e-4`, `0.1378±5e-3`)!
   * Appendix B.1 prose (p. 19) states Table 6 averages **`10` generated samples** per test instance, yet `A: Diffwave` (20% RM/RBM) and `C: SSSD^S4` (all 20% scenarios) are **digit-for-digit identical** to Table 1, which Section 4.2 (p. 7) states used **`100` generated samples**!
   * Scientific-notation typo **`1.40-e1`** (instead of `1.40e-1`) appears in both Table 6 (p. 20) and Table 7 (p. 21) for `50% RBM DiffWave` RMSE.
   * Table 8 (p. 21) reports `SSSD^S4` 200-step 50% BM RMSE as **`0.267±3.23e-3`**, whereas Tables 6, 7, 9, and 10 all report **`2.66e-1±3.23e-3`** (`0.266`).
8. **Invalid / Non-Comparable Splits Against Copied Published Baselines (Solar, PEMS-Bay, METR-LA, ETTm1):**
   * **Solar (Table 4 & Table 22, v3 updated):** Evaluates `SSSD^S4` on **`Test size = 2`** (i.e., **1 single 24h test window** × 2 channel chunks), whereas copied baselines (`GP-copula`, `TransMAF`, `TLAE`, `CSDI`) evaluate across GluonTS's standard 7 rolling 24h windows! Also Section 4.3 claims `5.03e2` vs `6.8e2` is a `27%` reduction (exact: `(680 - 503)/680 = 26.03%`).
   * **PEMS-Bay & METR-LA (Tables 20, 21, 25):** SSSD evaluates on only the last `10` 200-step windows (4% of first 50,000 steps) on PEMS-Bay and `20` windows (11.8% of 34,000 steps) with **7 of 207 sensors dropped (`200/207`)** on METR-LA, yet directly compares against GRIN/BRITS/etc. numbers copied from Cini et al. (2022) evaluated on 20% test splits and all 207 sensors!
   * **ETTm1 (Table 5 & Table 23):** SSSD subsets test sets to `10,000` samples on horizons 48, 288, and 672, while comparing against copied Informer/Autoformer baselines evaluated on the full test split.
9. **Dataset Table Arithmetic & Size Anomalies (Tables 17, 18, 19, 23):**
   * **PTB-XL 248 (Table 17, p. 25):** `Sample length = 248`, yet `Conditional values = 198` + `Target values = 52` = **`250 != 248`** (echoing Section 4.2 writing `L=250 (248 in the case of SSSD^SA)`).
   * **Electricity (Table 18, p. 26):** Reports `Train size = 817` (from 28 months, `2012/09–2014/12`) vs **`Test size = 921`** (from only 10 months, `2011/01–2011/10`) — a 10-month split cannot contain more non-overlapping 100-step windows than a 28-month split!
   * **MuJoCo (Table 19, p. 26):** Lists `50%` missingness (`Conditional 50`, `Target 50`), which is never reported in Table 2 or prose.
   * **ETTm1 (Table 23, p. 28):** Setting 5 has `Conditional = 384` + `Target = 672` = **`1,056 != 1,052`** (`Sample length = 1,052`); Section 4.3 prose (p. 11) misprints setting-3 conditional length as **`284`** instead of **`384`**; Appendix D prose (p. 28) refers to *"the first table ... and the second"* (relic of an earlier 2-table layout); and setting-1 `Train size = 33,865` (`L=120`) is smaller than setting-2 `34,417` (`L=96`) and setting-3 `34,000` (`L=480`).
10. **LAMC Baseline Test-Set Hyperparameter Leakage (Appendix C, p. 22):**
    * Explicitly states LAMC hyperparameters were selected *"by an exhaustive grid search **given the best test metrics**."*
11. **Leftover Prose Claims from Dropped Datasets & Slight $D_1 > D_0$ Overclaim:**
    * Section 4.3 (p. 11) says *"We implemented the CSDI, $\text{CSDI}^{\text{S4}}$, $\text{SSSD}^{\text{SA}}$, and $\text{SSSD}^{\text{S4}}$ models on **two** data sets"* (Table 26 label `tab: app_all_ptbxl_pamap2_forecast` confirms `PAMAP2` was dropped; unused `solarwiki.pdf` and `macroauc.pdf` also confirm dropped Wikipedia forecasting and PTB-XL downstream classification experiments).
    * Section 4.2 (p. 7) claims $D_1$ *"consistently yields better results"* than $D_0$ across all models/scenarios, whereas in Table 24 (20% RM), `DiffWave D_0` RMSE (`0.0175±3e-4`) slightly beats `DiffWave D_1` RMSE (`0.0177±4e-4`).
12. **Qualitative Figure vs. Text / Caption Contradictions (Verified in `figures_paper.md`):**
    * **Figure 3 (p. 8):** Includes `RePaint Unconditional training` (unmentioned in caption/prose; visually outperforms CSDI & `CSDI^S4`), and plots a `~34%` BM window (`t ≈ 80..165`) rather than 20% or 50%.
    * **Figure 4 (p. 11) & Figure 10 (p. 35):** Both plot PTB-XL TF on **`L = 248`** with a **`~30%`** forecast window (`t ≈ 175..248`), contradicting Section 4.3's `L = 1000` (`800 → 200`, 20%) forecasting task; Figure 10's caption also contradicts itself (`PTB-XL TF` vs. *"100 BM imputations ... tested at 50%"*).
    * **Figure 11 (p. 35):** Caption misprints 5th horizon as `384` (actually `672`); plot reveals severe unmentioned right-edge spikes (`+1.6`) on horizon 288 and periodic dark-green IQR bursts up to `+2.2`–`+2.3` on horizon 672.
    * **Figure 13 (p. 36):** Caption claims *"only the imputed area"*, yet plots 8 conditioned steps + 24 forecast steps (`t = 0..31`), and reveals markedly under-dispersed green bands missing true peaks on multiple channels.
13. **Mismatched Training Compute Budgets Between CSDI and SSSD (Tables 27–29):**
    * CSDI / `CSDI^S4` are trained for fixed `200` epochs across all datasets, whereas `SSSD^S4` is trained for `150,000`–`350,000` iterations (translating to ~69 epochs on PTB-XL 248, ~34 epochs on PTB-XL 1000, ~789 epochs on Electricity, and ~1,450 epochs on MuJoCo 70% — widely unequal compute budgets with no convergence curves reported).

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Licensing, File Tree & Static AST Verification

* **Official Repository URL:** `https://github.com/AI4HealthUOL/SSSD`
* **Branch & Verified Commit SHA (`HEAD`):** `main` @ `4d3b7a51c54b658945c0ba0bbb26e5ee1f763bed` (commit date `2025-05-24`, message: `"Update DiffWaveImputer.py"`; shallow clone).
* **License:** **MIT License** (`LICENCE:1-21`, Copyright (c) 2022 `juanlopezcode`; note British spelling `LICENCE`).
* **Static AST Verification (`python3 -B`, `ast.parse`):** **`22 / 22` `.py` files parse cleanly (`0` syntax errors)** across `src/` and `docs/`. *(Multiple runtime `NameError`/`KeyError`/`TypeError`/`IndexError` bugs exist inside configs, notebooks, and `CSDI.py`; detailed below.)*
* **Complete Repository File Tree:**
  * Root: `LICENCE`, `README.md`
  * Source (`src/`): `README.md`, `requirements.txt` (323-line raw `pip freeze`), `get_data.py`, `train.py`, `inference.py`, `utils/util.py`
  * Configs (`src/config/`): `config_SSSDS4.json` (MuJoCo 90% RM), `config_SSSDSA.json` (broken), `config_DiffWave.json` (broken)
  * Models (`src/imputers/`): `SSSDS4Imputer.py` (197 lines), `SSSDSAImputer.py` (541 lines), `DiffWaveImputer.py` (165 lines), `S4Model.py` (1,204 lines), `CSDI.py` (952 lines), `CSDIS4.py` (2,219 lines)
  * Legacy CUDA Extension (`src/entensions/cauchy/` — **misspelled `entensions`**): `cauchy.py`, `cauchy.cpp`, `cauchy_cuda.cu`, `map.h`, `setup.py`, `test_cauchy.py`, `benchmark_cauchy.py`, `benchmark_cauchy_tune.py`, `tune_cauchy.py`, `tune_cauchy.sh`, `tuner.py`, `tuning_setup.py`
  * Dataset Instructions (`docs/instructions/`):
    * `ETTm1/ettm1.py` (286 lines)
    * `Electricity/README.md` (30 lines)
    * `Mujoco/README.md` (3 lines)
    * `PEMS-Bay and METR-LA/README.md` (3 lines), `feature_sample_process.ipynb`
    * `PTB-XL/README.md` (17 lines), `ecg_data_preprocessing.ipynb`, `clinical_ts/{ecg_utils.py, stratify.py, timeseries_utils.py}` (2,748 lines)
    * `Solar/solar.ipynb` (old v1/v2), `Solar/updated_solar.ipynb` (v3 update)
  * Diagrams (`reports/`): `SSSDS4draw.xml`, `sssd.drawio`, `sssd.drawio_bigger.{pdf,xml}`, `updated_architecture.png`, `plots_merged_00{1..4}.png`

---

### 2.2 Data Acquisition, Preprocessing, Split Construction & Leakage Audit (All 7 Datasets)

* **Bulk Pre-Processed Downloader (`src/get_data.py:1-35`, `src/README.md:10-14`):**
  * Downloads pre-processed `.npy` files anonymously from **Mega.nz** via unmaintained `mega.py==1.0.8` (`m = mega.login()`, `get_data.py:3-4`) with **zero SHA-256 checksums**.
  * Covers only **4 of 7 datasets**: Electricity (`L8–9`), ETTm1 (`L14–15`), MuJoCo (`L20–21`), and PTB-XL 248 / 1000 (`L26–33`). **Solar, PEMS-Bay, and METR-LA are omitted from `get_data.py`** (only a parent Mega folder link is given in `src/README.md:10`).
* **Per-Dataset Pipeline Verification:**
  1. **PTB-XL (`docs/instructions/PTB-XL/README.md:10`, `ecg_data_preprocessing.ipynb:30-119`, `clinical_ts/ecg_utils.py:528-593`):**
     * Downloads PhysioNet PTB-XL v1.0.1 (`wget https://physionet.org/files/ptb-xl/1.0.1/`). Resamples down from 500 Hz `filename_hr` to `target_fs=100` (`ecg_utils.py:571-573`), **not** `filename_lr`.
     * Official patient-stratified 10-fold split (`ecg_data_preprocessing.ipynb:102-105`): `strat_fold < 9` train (folds 1–8), `strat_fold == 9` val, `strat_fold == 10` test.
     * **No amplitude scaling applied:** Although `ecg_utils.py:587` computes full-dataset `dataset_get_stats(df_ptb_xl)` across all folds and `ecg_data_preprocessing.ipynb:87-88` hardcodes `ds_mean`/`ds_std`, `tfms_ptb_xl_cpc = ToTensor()` (`line 100`) applies **no normalization** (hence zero scaler leakage into raw ECG tensors).
     * **Missing 248-crop export:** Notebook hardcodes `input_size = 1000`, `chunkify_train = False`, `chunkify_valtest = False` (`lines 68-76`), never exporting the 4-crop `PTB-XL 248` `.npy` arrays (`69,764 / 8,772 / 8,812`) without manual edits.
  2. **MuJoCo (`docs/instructions/Mujoco/README.md:1-3`, `src/config/config_SSSDS4.json:8-38`, `src/train.py:107-110`, `src/inference.py:90-93`):**
     * Only dataset wired end-to-end into `src/train.py` and `src/inference.py`. Links NRTSI Dropbox `.npy` files (`mujoco_train.npy`, `mujoco_test.npy`); no raw MuJoCo simulation/split script in repo.
     * `train.py:108-110` hardcodes `np.split(training_data, 160, 0)` (8,000 / 160 = batch 50) and uploads the entire tensor directly onto `.cuda()` VRAM with **no `DataLoader` and no epoch shuffling**. `inference.py:91` hardcodes `np.split(testing_data, 4, 0)` (2,000 / 4 = batch 500).
  3. **Electricity (`docs/instructions/Electricity/README.md:1-30`):**
     * **Zero local preprocessing/split script:** Delegates entirely to external `WenjieDu/SAITS` `gene_UCI_electricity_dataset.py` (`--seq_len 100 --artificial_missing_rate 0.1`, `lines 17-23`), confirming the **SAITS reverse-chronological split** (2011/01–2011/10 test, 2011/11–2012/08 val dropped, 2012/09–2014/12 train on 15-min UCI `LD2011_2014.txt`).
     * Confirms naive consecutive channel splitting at `line 28`: `dataset = np.split(dataset, 10, 2) # shape = 10, x, 100, 37` (no channel IDs). No JSON config or `train.py`/`inference.py` loader exists for Electricity.
  4. **Solar — Two Conflicting Notebooks Confirming v1/v2 vs. v3 (`docs/instructions/Solar/solar.ipynb` vs. `updated_solar.ipynb`):**
     * **Old v1/v2 (`solar.ipynb:31-58`):** Loaded GluonTS `solar-energy`, concatenated train+test, **dropped the first 9 channels** (`data[0:14016, 9:]`, `line 44`, `137 → 128` features), split into `73` chunks (`65` train / `8` test), scaled on train, split `2 × 64`.
     * **New v3 (`updated_solar.ipynb:24-252`):** Loads `get_dataset('solar_nips')` and calls `data = train_grouper(dataset.test)` (`line 26`, shape `(7177, 137)` = 7,009 train + 168h GluonTS test). Slices `train = data[:6985, :]` and **`test = data[6985:, :]` (shape `(192, 137)` — ONLY 1 SINGLE 192h WINDOW: 168h context + ONLY THE FINAL 24 HOURS `[7153:7177]`, discarding 6 of GluonTS's 7 rolling test days!)** (`lines 69-70`).
     * **Scaler scope:** `StandardScaler().fit_transform(train)` (`lines 92-95`) fits cleanly on `data[:6985]` (strictly before GluonTS's 7,009 test boundary; zero test-target leakage).
     * **Undisclosed channel duplication:** Pads `137 → 140` by **copying channels `0:3` into columns `137:140`** (`train_scaled_ec[:, 137:] = train_scaled[:, 0:3]`, `lines 118-124`). Truncates `train` to `0:6912` (`73` hours dropped), splits into `(2, 36, 192, 70)` train and `(2, 1, 192, 70)` test (`lines 147, 169, 191`).
     * **Single-sample evaluation bug (`lines 224-252`):** Indexes `[0]` (`real1 = np.load(...)[0]`, `impu1 = np.load(...)[0]`), drops padded cols `[:, 0:137]`, calls `scaler.inverse_transform(...)`, and scores `mean_squared_error(realun[168:, :], impuun[168:, :])` — evaluating **1 single draw on 1 single 24-hour window** (contradicting Paper Section 4.3's claim of 100 samples averaged over 3 trials!).
  5. **PEMS-Bay & METR-LA (`docs/instructions/PEMS-Bay and METR-LA/README.md`, `feature_sample_process.ipynb`):**
     * Points to GRIN's Mega.nz folder (`README.md:1`). **Zero code exists for METR-LA.**
     * `feature_sample_process.ipynb` (PEMS-Bay only) was **never executed** (`execution_count: null`) and contains **3 fatal code bugs**: (i) `dataset = dataset[50000, 325]` (`line 24`: scalar index instead of slice `[:50000, :325]`); (ii) `fs_batch6 = train_scaled_fs[:, 160:240, :, :]` (`line 39`: 80 overlapping samples instead of `200:240`); (iii) `for batch in batch_d:` (`line 46`: undefined `batch_d` instead of `batch_fs`, empty loop body). Confirms train-only `StandardScaler().fit(train)` (`lines 26-30`) and inverse transform before scoring (`line 54`).
  6. **ETTm1 (`docs/instructions/ETTm1/ettm1.py:1-286`):**
     * Verbatim copy of Informer's `Dataset_ETT_minute` (`border1s`/`border2s` = exact 12/4/4 month split at `lines 216-217`; `StandardScaler().fit(train_data)` on `[0:34560]` at `lines 228-230` — zero scaler leakage).
     * **Resolves Stage 1 Table 23 anomalies (`lines 280-286`):** Comment confirms SSSD uses `seq_y` (`label_len + pred_len`) from Informer settings `[672, 96, 24]`, `[96, 48, 48]`, `[384, 384, 96]`, `[672, 288, 288]`, `[672, 384, 672]` — explaining why Setting 1 (`seq_len=672`) yields `34,560 - 672 - 24 + 1 = 33,865` train samples (< Setting 2's `34,417`) and proving Setting 5 total length is **`1,056`** (not Table 23's misprinted `1,052`)!
     * **Bitrot & missing harness:** `pd.read_csv(..., date_parser=0)` (`line 20`) and `index.week` (`line 79`) fail on modern pandas 2.x; zero script exports `.npy`, performs the `10,000`-sample test subsetting, or runs ETTm1 training/forecasting evaluation.

---

### 2.3 Model Code, Diffusion Math, Hyperparameters & Evaluation Audit

* **Confirmed Hyperparameters (`src/config/config_SSSDS4.json:2-33`, `config_SSSDSA.json:2-22`, `config_DiffWave.json:2-17`):**
  * All three configs confirm **`diffusion_step_embed_dim = 128, 512, 512`** (resolving Stage 1's `256` prose typo) and **linear schedule `T = 200`, `beta_0 = 0.0001`, `beta_T = 0.02`** (resolving Stage 1's `0.001..0.5` prose typo), `Adam(lr=2e-4)` (`train.py:76`), `nn.MSELoss()` (`train.py:137`), `res_channels = skip_channels = 256`, `num_res_layers = 36`, `s4_d_state = 64`, `s4_bidirectional = 1`, `s4_layernorm = 1`, `s4_dropout = 0.0`.
  * **Broken `SSSD^SA` & `DiffWave` configs:** `config_SSSDSA.json` crashes immediately on 3 bugs: `"use_model": 2` (`line 32`, instantiates `SSSDS4Imputer` instead of `SSSDSAImputer`), `"batch_size_per_gpu": 80` (`line 30`, unexpected kwarg `TypeError` in `train(**train_config)`), and `"data_path": "/"` (`line 37`, `KeyError: 'train_data_path'` at `train.py:107`). `config_DiffWave.json:31` likewise sets `"data_path": "/"` (`KeyError`), and `train.py:159` defaults to nonexistent `'config/SSSDS4.json'`.
* **Core Architectures & Undisclosed Parameter Counts (`src/imputers/`):**
  * **`SSSDS4Imputer.py:38-197`:** Faithful to Figure 2: `init_conv(K → 256) + ReLU` → 36 `Residual_block`s (each: `fc_t(512 → 256)` → `Conv(256 → 512, k=3, weight_norm)` → `S41(512)` → `+ cond_conv(2*K → 512, k=1)` → `S42(512)` → gated `tanh * sigmoid` → `res_conv`/`skip_conv` with `sqrt(0.5)` residual scaling and `sqrt(1/36)` skip scaling) → `final_conv(256 → 256 → ZeroConv1d(K))`.
  * **Undisclosed frozen HiPPO matrices in `SSSD^S4` & `CSDI^S4`:** `S4Layer.__init__` (`S4Model.py:1186-1191`) calls `S4(...)` **without** `trainable=...`, so `SSKernelNPLR.__init__` (`S4Model.py:582-599`) registers `log_dt`, `B`, `P`, `w`, `Q` as **frozen non-trainable buffers** (`train = False`), updating only `C`, `D`, `output_linear`, and `LayerNorm`! In contrast, `SSSDSAImputer.py:305-310` explicitly passes `trainable={'dt': True, 'A': True, 'P': True, 'B': True}`.
  * **Analytical trainable parameter counts (unreported in paper):** `SSSDS4Imputer` has **`48.11M–50.46M` trainable parameters** (`48,296,972` on PTB-XL `K=12`; `48,371,726` on MuJoCo `K=14`; `48,110,087` on ETTm1 `K=7`; `49,231,397` on Electricity `K=37`; `50,464,838` on Solar `K=70`) — roughly **2× `DiffWaveImputer`** (`24.37M–26.72M`).
  * **`SSSDSAImputer.py:160-461`:** 6-layer U-Net (`d_model=128`, `pool=[2,2]`, `expand=2`, `ff=2`, `glu=True`), allocates dead unused `fc_label` (`line 190`, commented out at `line 209`) and `cond_embedding` (`line 390` with Python chained-comparison bug `label_embed_classes>0 != None`).
  * **`CSDI.py:1-952` & `CSDIS4.py:1-2219`:**
    * **`CSDI.py:612, 668` crashes unconditionally with `NameError: name 'path' is not defined`** inside `Custom_Train_Dataset` and `Custom_Impute_Dataset` (`CSDIS4.py:1775, 1845` defines `path`).
    * **`CSDIS4.py:1438`** hardcodes `S4Layer(features=channels, lmax=100)` (auto-doubles at runtime via `SSKernelNPLR.double_length`, `S4Model.py:631-632`), and `CSDIS4.py:2059` calls `wandb.init` without importing `wandb`.
    * **Swapped embedding dimensions vs. Paper Table 12:** Both `CSDI.py:778-779` and `CSDIS4.py:1978-1979` set `timeemb = 128`, `featureemb = 16` (Paper Table 12 accidentally swapped them to `Feature = 128`, `Time = 16`).
    * **Zero-value masking bug:** `CSDI.py:673` & `CSDIS4.py:1852` set `observed_masks[observed_masks != 0] = 1`, silently treating exact `0.0` observations as missing!
    * **Confirms dropped CRPS provenance:** `CSDI.py:75-90, 154-166` (and `CSDIS4.py`) explicitly compute **`RMSE`, `MAE`, and `CRPS`** (`calc_quantile_CRPS`, 19 quantiles `0.05..0.95`) on `samples.median(dim=1)` — explaining Paper Section 4.1's mention of probabilistic metrics and Section 4.3's *"three metrics"* slip!
* **Actual Algorithm 1 & Algorithm 2 Verification (`src/utils/util.py:90-200`):**
  * **Algorithm 2 (Sampling, `util.py:122-159`) is CORRECT in code:** Iteratively updates running `x` (`line 151`), computes DDPM mean from `x` (`line 155`), and adds **`Sigma[t] = torch.sqrt(Beta_tilde)[t]`** (`lines 114, 157`, standard deviation — NOT variance as misprinted in paper Algorithm 2).
  * **Algorithm 1 (Training Loss, `util.py:162-200`) fixes 2 paper typos BUT RETAINS 1 REAL BUG:**
    * *Fixed vs. paper:* `loss_mask = ~mask.bool()` (`train.py:129`), so `loss_fn(epsilon_theta[loss_mask], z[loss_mask])` (`util.py:197`) DOES correctly train on **noise `z` over missing entries `1 - mask`** (not `x_0` over observed entries `M`).
    * ***CONFIRMED CODE BUG (`util.py:189-192` vs. `:150-151`):*** Under `only_generate_missing == 1` (`D_1`), `z = audio * mask.float() + z * (1 - mask).float()` followed by `transformed_X = sqrt(Alpha_bar[t]) * audio + sqrt(1 - Alpha_bar[t]) * z` corrupts observed entries (`mask == 1`) to **`(sqrt(ᾱ_t) + sqrt(1 - ᾱ_t)) * audio`** (a step-dependent scaling factor in **`[1.0, √2 ≈ 1.414]`**!), whereas sampling (`util.py:151`) injects unscaled **`1.0 * cond`**!
* **Masking & Evaluation Gaps (`src/train.py:120-128`, `src/inference.py:99-166`, `src/utils/util.py:202-244`):**
  * **Batch-shared masks:** Both `train.py:121-128` and `inference.py:101-116` sample ONE mask from `batch[0]` and `.repeat(B, 1, 1)` across the entire mini-batch (500 test trajectories share one identical random mask in `inference.py:91,116`!).
  * **Zero forecasting (`tf`) mask function** exists anywhere in `util.py`, `train.py`, or `inference.py` (only `'rm'`, `'mnr'`, `'bm'`).
  * **Single-sample MSE only:** `inference.py:128,162` passes `num_samples` as the batch size (`500`), drawing **1 sample per test item** and scoring only `sklearn.metrics.mean_squared_error` — **zero** 100-sample loop, **zero** MAE/RMSE/MRE/CRPS, **zero** `RePaint` unconditional sampling, **zero** `LAMC` baseline code, and **zero** random seeds (`train.py`/`inference.py`/`util.py`).

---

### 2.4 Dependencies, Hardware & Build Risk Audit

* **Uncurated `src/requirements.txt`:** 323-line raw `pip freeze` pinning obsolete/conflicting stacks simultaneously (`torch==1.13.0`, `tensorflow-gpu==2.11.0`, `tf-nightly`, `jax==0.3.25`, `Theano==1.0.5`, `mega.py==1.0.8`, `ctgan`, `rdkit`, `dgl`, `torch-geometric`, `pytorch-lightning==1.8.2`, `wandb==0.13.7`). Actual core imports of `SSSDS4Imputer` + `S4Model` require only `torch`, `numpy`, `scipy`, `einops`, `opt_einsum` (plus unused top-level imports `wandb` and `pytorch_lightning.utilities.rank_zero_only` at `S4Model.py:16,20`, trivially removable).
* **Custom CUDA Extension (`src/entensions/cauchy/`) — BROKEN ON PYTORCH ≥ 1.11 / 2.x, BUT OPTIONAL WITH CAVEAT:**
  1. **Directory typo:** `S4Model.py:54` & `CSDIS4.py:49` import `from extensions.cauchy.cauchy import cauchy_mult`, while the repo directory is misspelled `src/entensions/cauchy/` (`e-n-t-e-n-s-i-o-n-s`).
  2. **Legacy `THC` build blocker:** `src/entensions/cauchy/cauchy_cuda.cu:8` includes **`#include <THC/THCAtomics.cuh>`**, a legacy header **removed in PyTorch 1.11 / 2.x**, causing `setup.py` compilation to fail on modern PyTorch 2.x CUDA (and `cauchy.cpp:6` enforces `torch::kCUDA`, unavailable on macOS).
  3. **Pure-PyTorch fallback (`S4Model.py:99-106, 686`) runs build-free — WITH A HALF-SPECTRUM BUG:** When neither the CUDA extension nor `pykeops` is installed, `S4Model.py` falls back to pure-PyTorch `cauchy_slow(v, z, w) = sum(v / (z - w))`. However, `SSKernelNPLR` stores only **half** of the conjugate-paired eigenvalues (`N // 2 = 32`, `S4Model.py:438, 976`). While `cauchy_mult(..., symmetric=True)` (`cauchy_cuda.cu:306-308`, `cauchy.py:25-26`) and `cauchy_conj` (`S4Model.py:66-91`) sum **both** `(v, w)` and `(v*, w*)`, `cauchy_slow` (`S4Model.py:99-106, 686`) omits the conjugate pair `v.conj() / (z - w.conj())`! Fixing `cauchy_slow` to sum both conjugate terms takes 2 lines of pure PyTorch and restores exact mathematical equivalence on PyTorch 2.x CPU/CUDA with zero C++/CUDA build risk.
* **Hardcoded `.cuda()` everywhere:** `train.py:62-70,110,128`, `inference.py:59-68,93,105-116,122-135`, and `util.py:59,82,152,186` hardcode `.cuda()` and `torch.cuda.Event`, preventing CPU/MPS execution without device-parameterization patches.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2208.09399v3`) | Stage 2 (Verified Repo Reality, `AI4HealthUOL/SSSD @ 4d3b7a51`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Dataset Counts, Ordering & Preprocessing Coverage** | Claims complete preprocessing & evaluation across 7 datasets (`PTB-XL 248/1000`, `MuJoCo`, `Electricity`, `PEMS-Bay`, `METR-LA`, `Solar v3`, `ETTm1`); Table 17 `198+52=250 != 248`; Table 18 Electricity `Test 921 > Train 817`; Table 23 ETTm1 Setting 5 length `1,052` (vs `384+672=1,056`). | Only **MuJoCo 90% RM** is wired into `train.py`/`inference.py` (`train.py:108`, `inference.py:91`, `config_SSSDS4.json`). `get_data.py` omits Solar/PEMS-Bay/METR-LA (unchecksummed Mega.nz links). `ecg_data_preprocessing.ipynb:68` omits 248-cropping; `Electricity` delegates to external SAITS; `METR-LA` has zero code; `PEMS-Bay` `feature_sample_process.ipynb:24,39,46` has 3 fatal crashes; `ettm1.py:282-286` proves Setting 5 is `1,056` (explaining `33,865 < 34,417` via `seq_len=672` vs `96`) but fails on pandas 2.x (`L20,79`). | **CRITICAL** — 6 of 7 benchmarks lack runnable end-to-end configs/scripts in the released repo. |
| **Scaler Scope, Channel Padding & Zero-Masking** | Solar v3 (p. 27): standard-scaled on train, *"added 3 extra dimensions"*; PEMS-Bay/ETTm1 standard-scaled on train; PTB-XL no scaling stated; CSDI masks NaNs. | Train-only `StandardScaler` verified leak-free on Solar (`updated_solar.ipynb:92-95`), PEMS-Bay (`feature_sample_process.ipynb:28-30`), ETTm1 (`ettm1.py:228-230`), and unscaled PTB-XL (`ecg_data_preprocessing.ipynb:100`). **Undisclosed:** Solar pads `137→140` by duplicating channels `0:3` (`updated_solar.ipynb:120,124`); `CSDI.py:673` & `CSDIS4.py:1852` treat `value == 0` as missing (`observed_masks[observed_masks!=0]=1`). | **MEDIUM–HIGH** — No train→test scaler leakage found, but duplicate channels and zero-as-missing bug corrupt inference if reused unpatched. |
| **Split Definition, Solar v3 Window & Seeds** | Solar v3 (Table 4 & 22): compares against GluonTS baselines (7 rolling 24h windows) with 100 samples × 3 trials; ETTm1 subsets test for batching; 0 seeds reported. | `updated_solar.ipynb:26,69-70,191` slices `dataset.test` `(7177, 137)` at `6985`, evaluating on **1 single 24h window `[7153:7177]`** (dropping 6/7 GluonTS test days!) and `lines 224-252` score **1 single draw (`[0]`)**, NOT 100 samples! `train.py`/`inference.py` have **0 random seeds**, no epoch shuffling, and **repeat 1 mask across the entire mini-batch** (`train.py:121-128`, `inference.py:114-116` = 500 trajectories/mask). | **CRITICAL** — Invalidates Table 4 Solar comparison against copied GluonTS baselines and exposes undocumented batch-shared test masking. |
| **Model Architecture, Hyperparameters, NFE & Parameters** | Appendix C prose contradicts Table 15 (`128,256,256` vs `128,512,512`; `β: 0.001..0.5` vs `0.0001..0.02`); Table 12 lists CSDI `Feature=128, Time=16`; Algorithms 1–2 misprint loss target/mask & sampling variance; parameter counts unreported; S4 CUDA build unmentioned. | Configs confirm **`128, 512, 512`** and **`0.0001..0.02`**; `CSDI.py:778-779` proves Table 12 swapped `timeemb=128, featureemb=16`. `util.py:149-158,197` fixes Alg. 2 & Alg. 1 loss mask, **but retains real `D_1` bug at `util.py:189-192`** scaling observed values by `√ᾱ_t + √(1-ᾱ_t) ∈ [1, 1.414]` during training vs `1.0` at sampling! `S4Layer` (`S4Model.py:1188`) freezes HiPPO `A,B,P,dt` (trainable in `SSSD^SA`). Trainable params = **`48.1M–50.5M`** (`SSSD^S4`). Legacy `THC` CUDA kernel (`cauchy_cuda.cu:8`) + `entensions` typo fail on PyTorch 2.x; pure-PyTorch `cauchy_slow` (`S4Model.py:99-106`) omits conjugate pairs. `config_SSSDSA.json`, `config_DiffWave.json`, and `CSDI.py:612,668` crash out-of-the-box. | **CRITICAL** — Real training/inference `D_1` scaling bug, broken PyTorch 2.x CUDA build + half-spectrum fallback, frozen HiPPO buffers, and 3 crashing configs/modules. |
| **Evaluator & Reported Metrics** | Section 4.1 promises probabilistic distribution metrics; Section 4.3 mentions *"three metrics"* for PTB-XL TF; Tables report MAE, MSE, RMSE, MRE (0 CRPS, 0 MAPE) over 100 samples (PTB-XL/Solar), 10 samples (Table 6), or 1 sample (MuJoCo/Electricity/ETTm1). | `src/inference.py:128,162` computes **ONLY single-sample `MSE`** (`sklearn.metrics.mean_squared_error`) — zero MAE/RMSE/MRE/CRPS, zero 100-sample loop, zero forecasting (`tf`) mask, zero `RePaint` or `LAMC` code. Conversely, `CSDI.py:75-90,154-166` / `CSDIS4.py` compute **3 metrics (`RMSE`, `MAE`, `CRPS`)** on sample medians — confirming CRPS was dropped from paper tables when unifying against `inference.py`. | **CRITICAL** — Official SSSD inference script cannot reproduce 12 of the 13 empirical tables without writing custom multi-sample evaluation & forecasting code. |
| **Reported Numbers vs. Released Script Output** | Table 2 duplicates `ODE-RNN`; Table 3 caption credits absent `CSDI^S4`; Table 6 copies `SSSD^SA` into `20% BM Diffwave` & repeats Table 1 100-sample values as 10-sample; Table 8 reports `36h` training (`0.267` vs `0.266` RMSE). | Released repo contains **no evaluation scripts** for PTB-XL, Electricity, PEMS-Bay, METR-LA, or ETTm1, no checkpoints, and a Solar evaluation notebook (`updated_solar.ipynb:252`) scoring 1 sample on 1 window. Only MuJoCo 90% RM MSE (`inference.py:165`) is directly emitted by the repo. | **CRITICAL** — Never transcribe paper Tables 1–10 / 24–26 as baselines; only standalone patched `SSSDS4Imputer` can be run cleanly on shared pipelines. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Head-to-Head Fairness on `P04_electricity_forecast` & `P05` (Beijing Air Quality)

* **NO for adopting any of SSSD's paper splits as Paper 4 primary protocols** — **YES for running standalone patched `SSSDS4Imputer` (`MIT` license) directly on Paper 4's Shared Pipelines `P04_electricity_forecast` and `P05` (Beijing Air Quality) (plus optional `P03b` PTB-XL ECG).**
  * **Crucial pipeline separation on Electricity (`SSSD Table 3` vs. `P04_electricity_forecast`):** Paper #27's Electricity benchmark (Table 3) is **SAITS's reverse-chronological 15-min RM imputation** (`2011/01–2011/10` test, `2012/09–2014/12` train, `L = 100`, 10%/30%/50% random missing, `10 × 37` channel split) — **NOT** GluonTS hourly `168 → 24` prospective forecasting (`P04_electricity_forecast`: `[0, 5713)` fit, `[5713, 5833)` val, 7 rolling 24h test starts, CRPS / Sum CRPS / Median MAE / RMSE)! Consequently, **zero Electricity numbers from SSSD Table 3 may be compared to `P04`**, and SSSD's flawed Solar 1-window split (`updated_solar.ipynb:69-70`), PEMS-Bay 4%-tail split, and METR-LA 7-dropped-sensor split must **not** be replicated.
  * **Standalone `SSSDS4Imputer` viability on `P05` (`Beijing Air Quality`, `W = 96`, `STATION_MONTH_HOLDOUT` `460 / 58 / 58`):** **YES — DIRECT, CLEAN FIT.** Total channels (`6` target pollutants + `6` time-varying meteorological covariates + encoded static `station`/`month` broadcast over `W = 96`) remain well below SSSD's `~100`-channel ceiling, requiring **no channel splitting**. Conditioning is expressed natively via `SSSDS4Imputer`'s observation mask (`mask = 1` on all metadata/meteorological covariates, `mask = 0` on the 6 target pollutants), trained and sampled strictly on `P05`'s `460 / 58 / 58` disjoint station-months and scored by `P05`'s canonical frozen CLTSP `J-FTSD`, marginal $W_1$, same-hour correlation, and masked-missing diagnostics alongside `Time Weaver`, `CSDI`, and `DISB`.
  * **Standalone `SSSDS4Imputer` viability on `P04_electricity_forecast` (`168 → 24`, `K = 370` customers):** **YES — RUNNABLE WITH DOCUMENTED CHANNEL-SPLITTING LIMITATION.** Because `K = 370` exceeds SSSD's `~100`-channel convergence threshold (Paper Sec. 4.1, App. A.2), running `SSSDS4Imputer` faithfully on `P04` requires its documented consecutive `10 × 37` channel split (`docs/instructions/Electricity/README.md:28`), paired with a deterministic forecasting mask (`mask[:, :, :168] = 1`, `mask[:, :, 168:] = 0`) and `100` reverse-diffusion samples per rolling test window. **Critical scientific contrast:** Because `10 × 37` chunking treats the 10 customer blocks independently, `SSSD^S4` structurally cannot capture cross-chunk covariance across all 370 customers — making `P04`'s **Sum CRPS** (and per-customer CRPS vs. `DISB`, `CSDI`, `TSDiff`) a direct test of SSSD's 3D `(B, C, L)` bottleneck vs. DISB's axial temporal–feature bridge! (An optional diagnostic full-`370` `SSSD^S4` run can verify whether the paper's `K > 100` convergence failure reproduces on `P04`.)

### 4.2 Q2: Upstream Bugs & Methodological Flaws Requiring a Clean Wrapper Variant

When integrating standalone `SSSDS4Imputer` into Paper 4's `P04` and `P05` runners (`models/sssd/`), **six verified Stage 2 defects** must be patched cleanly (and logged explicitly):

1. **Fix `D_1` Training/Inference Observed-Scaling Bug (`src/utils/util.py:189-192`):** Replace the buggy `z = audio*mask + z*(1-mask); transformed_X = sqrt(ᾱ_t)*audio + sqrt(1-ᾱ_t)*z` (which corrupts observed entries by `√ᾱ_t + √(1-ᾱ_t) ∈ [1, 1.414]`) with clean `transformed_X = audio * mask + (sqrt(ᾱ_t) * audio + sqrt(1 - ᾱ_t) * z) * (1 - mask)` while keeping `z ~ N(0, I)` for MSE loss on `~mask`, matching sampling (`util.py:151`) exactly.
2. **Fix Pure-PyTorch Cauchy Conjugate-Pair Symmetry (`src/imputers/S4Model.py:99-106, 686`):** Bypass the unbuildable legacy `THC` CUDA kernel (`cauchy_cuda.cu:8`) and misspelled `src/entensions/` directory by replacing half-spectrum `cauchy_slow` with exact conjugate-paired pure-PyTorch Cauchy (`sum(v/(z-w) + v.conj()/(z-w.conj()))`), matching `cauchy_mult(..., symmetric=True)` on PyTorch 2.x CUDA and CPU/MPS.
3. **Remove Hardcoded `.cuda()` & Unused Top-Level Imports:** Parameterize `device` in `util.py` (`L59, 82, 152, 186`), remove unused `import wandb` and `pytorch_lightning` from `S4Model.py:16, 20` (avoiding the 323-package legacy `requirements.txt`), and isolate a clean minimal PyTorch 2.x `venv` (`torch`, `numpy`, `scipy`, `einops`, `opt_einsum`).
4. **Enforce Leak-Free Scaling & Complete Multi-Window Evaluation:** Fit scalers strictly on `P04`'s `[0, 5713)` training range (fixing CSDI's val-period scaling leak and never adopting Solar's 1-window test or duplicate-channel padding) and `P05`'s `460` training station-months.
5. **Fix Masking, Shuffling, Seeding & Multi-Sample Inference:** Replace batch-shared masks (`train.py:121-128`, `inference.py:114-116`) with deterministic forecasting (`P04`) / metadata (`P05`) masks, use a seeded `DataLoader(shuffle=True)`, control `torch`/`numpy`/`random` seeds, and draw **$S = 100$ independent samples** per test window (`T = 200` NFE/sample; monitor runtime carefully given `SSSD^S4`'s `48–50M` parameters and Table 8's 36h PTB-XL budget — scale `n_iters` transparently if needed to stay under `<24h/seed`).
6. **Note Frozen HiPPO Buffers (`S4Model.py:1188`):** Keep `S4Layer`'s default frozen HiPPO buffers to remain faithful to `SSSDS4Imputer`, explicitly documenting that `A, B, P, dt` are frozen buffers (unlike `SSSDSAImputer`).

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (Head-to-Head vs. Standalone `SSSD^S4`)

*(A **single DISB training run** per shared pipeline yields matched head-to-head evaluation against `SSSD^S4`, `CSDI`, `TSDiff`, `Time Weaver`, and `WaveStitch` under identical `prepare_data.py` splits and `evaluate.py`:)*

| Shared Pipeline & Dataset | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Encoder Choice & Blockwise Recoupling Grouping | Conditioning Mode (vs. `SSSD^S4` Mask-Concat `D_1`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P04_electricity_forecast`** (`370` customers, hourly GluonTS) | `CHRONOLOGICAL_SPLIT` (`[0, 5713)` fit, `[5713, 5833)` val, `7` rolling 24h test starts) | `W = 192` (`168` context + `24` horizon); $m \equiv \mathbf{1}^{192}$ | `p = 0`; `q = 370` continuous nonnegative load channels; `D` = deterministic hourly calendar `(hour_of_day, day_of_week, is_weekend)` over `W = 192` | Train-only (`[0, 5713)`) per-customer `StandardScaler` (or `log1p` + robust/quantile codec) with physical nonnegative clamping tracked by evaluator (`negative-load clamp count`). Full axial temporal–feature attention across all `370` customers (grouped into correlated load blocks if recoupling, avoiding `SSSD^S4`'s independent `10 × 37` channel-split covariance loss!). | **Direct paired conditional** on observed `168h` context + `D` (directly matched to `SSSD^S4` `mask[..., :168]=1` and `CSDI` forecasting); optional **Algorithm 11 frozen-network SMC** on unconditional `W=192` DISB for zero-shot forecasting + imputation (`TSDiff`-style comparison). |
| **`P05_beijing_air_quality`** (`12` stations, 6 pollutants + met metadata) | `STATION_MONTH_HOLDOUT` (`460 / 58 / 58` disjoint station-months) | `W = 96` (4-day hourly windows); $m \in \{0,1\}^{96 \times 6}$ native non-missing observation mask | `p = 2` static categorical (`station_id, month`); `q = 6` target continuous pollutants (`PM2.5, PM10, SO2, NO2, CO, O3`); `D` = `6` observed time-varying meteorological covariates (`TEMP, PRES, DEWP, RAIN, WSPM, wd`) + `hour_of_day` | Train-only (`460` train station-months) continuous quantile/robust codec (nonnegative pollutants, explicit masked-missing scoring rather than full-period station-mean fill) + discrete categorical embeddings for `station_id, month, wd`. Blockwise recoupling: `{PM2.5, PM10} \| {SO2, NO2, CO, O3}` conditioned on `{static p, met D}`. | **Direct paired conditional** on `(station, month, meteorological D)` (directly matched to `Time Weaver`, `SSSD^S4` with metadata `mask=1`, and `CSDI`). No SMC required for standard `P05`; reserve Algorithm 11 SMC only for partial-pollutant imputation diagnostics. |
| **`P03b_ptbxl` (Optional ECG Cohort / Imputation Reference)** | `NO_HOLDOUT_POPULATION` (`P03b`: `1,000 × 100`) or `PATIENT_STRATIFIED_10FOLD` (`17,441 / 2,193 / 2,203`) | `W = 100` (`P03b`) or `W = 248 / 1000` (SSSD ECG scale); $m \equiv \mathbf{1}^W$ | `p = 17` static `ptbxl_database` metadata (`P03b`) or `p = 0` (waveform-only); `q = 12` continuous 100 Hz ECG leads; `D` = step grid `0..W-1` | Continuous z-score/robust scaling fit on train folds only (preserving smooth cardiac spectral morphology). Blockwise recoupling: `{static metadata} \| {limb leads 0..5} \| {precordial leads 6..11}`. | **Unconditional** joint synthesis on `P03b`; **Algorithm 11 frozen-network SMC** enables a single DISB model to perform RM, RBM, BM, and TF imputation across arbitrary ratios without retraining a separate 48M-param checkpoint per mask type/ratio as `SSSD^S4` requires! |

---

## Stage 5: Reproducibility Verdict (Per Experiment & Component)

| Experiment / Component (`Paper, Dataset, Task`) | Verdict | Strict Evidence & Exact Blocker / Fix Summary (`file:line`) |
| :--- | :--- | :--- |
| **Standalone `SSSDS4Imputer` (`AI4HealthUOL/SSSD @ 4d3b7a51`, MIT) as Trainable Baseline on Paper 4 Shared Pipelines `P04_electricity_forecast` (`168 → 24`) & `P05` (`Beijing Air Quality`, `W=96`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | MIT-licensed (`LICENCE:1-21`), `22/22` `.py` files pass `ast.parse`, and `SSSDS4Imputer.py:38-197` + `S4Model.py` pure-PyTorch path avoids building the broken legacy `THC` CUDA extension (`cauchy_cuda.cu:8`). Requires 5 clean, fully documented adapter patches in `models/sssd/`: (1) clean minimal PyTorch 2.x `venv` (strip unused `wandb`/`pytorch_lightning` at `S4Model.py:16,20` and `.cuda()` calls); (2) fix conjugate-paired pure-PyTorch Cauchy (`S4Model.py:99-106,686`); (3) fix `D_1` training observed-entry `√ᾱ_t + √(1-ᾱ_t)` scaling bug (`util.py:189-192`); (4) add deterministic forecast/metadata masks, seeded `DataLoader`, and 100-sample inference export; (5) apply SSSD's `10 × 37` channel split on `P04` (`K=370`) while logging its cross-chunk Sum CRPS limitation and budgeting `n_iters` within `<24h/seed`. |
| **`(SSSD^S4, MuJoCo, 70% / 80% / 90% RM Imputation — Table 2)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Only benchmark wired end-to-end (`src/config/config_SSSDS4.json`, `src/train.py:107-155`, `src/inference.py:90-165`, public NRTSI Dropbox / Mega.nz links). Cannot be `FULLY_REPRODUCIBLE` because: (1) `src/requirements.txt` is an unusable 323-package mixed TF/Torch/Theano dump; (2) legacy `THC` CUDA kernel fails on PyTorch 2.x and `cauchy_slow` omits conjugate pairs; (3) `util.py:189-192` has the `D_1` observed-entry scaling bug; (4) `train.py:121-128`/`inference.py:114-116` share 1 mask across 50/500 samples with 0 seeds; (5) 70%/80% configs (`232k`/`160k` iters) require manual JSON edits and no 10-min smoke test has run yet. |
| **`(SSSD^S4, Electricity, 10% / 30% / 50% RM Imputation — Table 3)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Core model exists, SAITS reverse-chronological preprocessing and `np.split(dataset, 10, 2)` (`10 × 37`) are specified in `docs/instructions/Electricity/README.md:17-28`, and pre-processed `.npy` links exist in `src/get_data.py:8-9`. Requires building a missing Electricity config, `train.py`/`inference.py` chunked loader, MAE/RMSE/MRE evaluator (absent from `inference.py`), fixing `util.py`/`cauchy_slow`, and verifying Table 18's anomalous `Test 921 > Train 817` size against SAITS output. *(Not comparable to `P04_electricity_forecast`.)* |
| **`(SSSD^S4, ETTm1, 24 / 48 / 96 / 288 / 672 Forecasting — Table 5)`** | **`ALMOST_SURELY_REPRODUCIBLE`** | Exact Informer 12/4/4 split, train-only `StandardScaler`, and all 5 `size=[seq_len, label_len, pred_len]` settings are shipped in `docs/instructions/ETTm1/ettm1.py:216-286` (resolving Table 23's `1,056` length and `33,865` train count), plus Mega.nz links in `src/get_data.py:14-15`. Requires patching pandas 2.x breaks (`date_parser=0` at `L20`, `index.week` at `L79`), adding the missing forecasting mask (`mask[..., cond:] = 0`), writing `.npy` export + configs + MAE/MSE evaluator, documenting the `10,000`-sample test subsetting (or evaluating on the full Informer test split), and patching `util.py`/`cauchy_slow`. |
| **`(SSSD^S4 / DiffWave / SSSD^SA / RePaint / LAMC, PTB-XL 248 & 1000, RM/RBM/BM Imputation & TF — Tables 1, 6–10, 24, 26)`** | **`BLACK_BOX_AVOID`** *(for verbatim paper-table reproduction)* | Blocked by **prohibitive compute + missing components + broken configs**: (1) Paper Table 8 explicitly reports **`36 hours` training per run on NVIDIA A30** for `SSSD^S4` 200-step PTB-XL 50% BM (exceeding the `>24h/seed` threshold with **zero** released checkpoints; `PTB-XL 1000` at `L=1000` is even slower); (2) **`RePaint` (Setting D)** and **`LAMC`** have **zero code** in the repo (and `LAMC` used test-set grid search, p. 22); (3) `config_SSSDSA.json:30,32,37` (`use_model: 2`, `batch_size_per_gpu`, `data_path`) and `config_DiffWave.json:31` (`data_path`) crash on launch; (4) `ecg_data_preprocessing.ipynb:68` omits 248-crop generation; (5) `inference.py` lacks forecasting masks, 100-sample drawing, MAE, and RMSE; (6) Table 6 contains a confirmed copy-paste of `SSSD^SA` into `20% BM Diffwave` and contradicts its own 10-sample claim vs. Table 1's 100-sample numbers. |
| **`(SSSD^S4, Solar v3, 168 → 24 Forecasting — Table 4)`** | **`BLACK_BOX_AVOID`** | **Unrecoverable protocol & code defects:** (1) `docs/instructions/Solar/updated_solar.ipynb:26,69-70,191` slices `dataset.test` at `6985` to evaluate on **1 single 24-hour test window `[7153:7177]`** (discarding 6 of GluonTS's 7 rolling test days!) and pads `137→140` by duplicating channels `0:3` (`L120,124`), rendering Table 4's `5.03e2 ± 1.06e1` strictly **incomparable** to copied GluonTS baselines (`GP-copula`, `TransMAF`, `TLAE`, `CSDI`); (2) `updated_solar.ipynb:224-252` scores **1 single draw (`[0]`)**, contradicting Section 4.3's claim of 100 samples × 3 trials; (3) omitted from `src/get_data.py`, zero Solar config, and zero forecasting mask function in repo. **Never copy Table 4 numbers.** |
| **`(SSSD^S4, PEMS-Bay & METR-LA, 25% RM Imputation — Table 25)`** | **`BLACK_BOX_AVOID`** | (1) Omitted from `src/get_data.py`; (2) **zero METR-LA preprocessing code** anywhere in repo; (3) PEMS-Bay `feature_sample_process.ipynb:24,39,46` is an unexecuted broken stub with 3 fatal bugs (`dataset[50000,325]`, overlapping `160:240`, undefined `batch_d`); (4) zero configs or MAE/MSE/MRE evaluators; (5) SSSD evaluates on 4% tail (PEMS-Bay) and 11.8% tail with **7 of 207 sensors dropped** (METR-LA) against copied GRIN baselines scored on 20% test splits and all 207 sensors. **Never copy Table 25 numbers.** |
| **`(CSDI & CSDI^S4 via SSSD Repo `src/imputers/CSDI*.py`, All Datasets — Tables 1–3, 5, 7, 24, 26)`** | **`BLACK_BOX_AVOID`** *(use upstream `ermongroup/CSDI` for CSDI)* | `src/imputers/CSDI.py:612,668` crashes unconditionally with `NameError: name 'path' is not defined`; `CSDIS4.py:2059` calls unimported `wandb`; both scripts corrupt exact `0.0` data points as missing (`CSDI.py:673`, `CSDIS4.py:1852`), lack forecasting masks and dataset-specific split loaders, and hardcode `lmax=100` (`CSDIS4.py:1438`). Run `CSDI` exclusively from audited upstream `ermongroup/CSDI` (`26_csdi`), not SSSD's notebook dump. |
