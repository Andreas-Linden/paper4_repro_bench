# Paper Audit: `07_timeautodiff` — TimeAutoDiff

---

## Stage 1: Paper-Only Extraction (Strict Paper-First; Zero Repo / Web Access)

> **Epistemic Boundary:** Everything in Stage 1 is extracted **exclusively** from the local arXiv v3 source bundle (`arxiv_meta.xml`, `2406.16028v3.pdf`, and `tex_src/*`). No external web requests, GitHub clones, `curl` calls, or repository inspections were performed. All URLs, preprocessing descriptions, split definitions, and metric specifications below represent **paper claims only**, to be forensically audited against the official codebase in Stage 2.

---

### 1.1 Exact Citation & Provenance (Paper-Claimed)

| Field | Paper-Claimed Value |
| :--- | :--- |
| **Paper ID** | `07_timeautodiff` (Category B — Sequential & Multi-Relational Mixed-Type Tabular Generators) |
| **Title** | *TimeAutoDiff: A Unified Framework for Generation, Imputation, Forecasting, and Time-Varying Metadata Conditioning of Heterogeneous Time Series Tabular Data* |
| **Authors** | Namjoon Suh$^{1*}$ (Microsoft; $^*$work done while at UCLA), Yuning Yang$^2$ (UCLA), Din-Yin Hsieh$^2$ (UCLA), Qitong Luan$^2$ (UCLA), Shirong Xu$^{3*}$ (Xiamen Univ.; $^*$work done while at UCLA), Shixiang Zhu$^4$ (CMU), Guang Cheng$^2$ (UCLA) |
| **arXiv Identifier & Version** | `arXiv:2406.16028v3` (initial submission `2024-06-23T06:32:27Z`; v3 updated `2025-12-06T08:59:29Z`; primary `cs.LG`, secondary `cs.AI`) |
| **Venue & Year** | Published in **Transactions on Machine Learning Research (TMLR)** (`12/2025`, ISSN `2835-8856`) |
| **OpenReview URL** | `https://openreview.net/forum?id=bkUd1Dg46c` |
| **Document Scope** | 45 pages, 16 compiled figures (29 figure files), 14 compiled tables, 2 algorithms, 13 appendices (Appendices A–M). |
| **Paper-Claimed Code URL** | `https://github.com/namjoonsuh/TimeAutoDiff` (stated in Abstract, line 113; Section 5.2 also references a specific file `ImputeEval.py` in this repository). |
| **Repo Commit / License** | *Not verified in Stage 1 (TBD in Stage 2).* |
| **BibTeX File** | [citation.bib](citation.bib) |

---

### 1.2 Model & Paradigm Summary

- **Core Paradigm & Unified Task Formulation:** `TimeAutoDiff` is a **two-stage latent diffusion framework** (heterogeneous $\beta$-VAE + whole-sequence latent DDPM) that unifies four tasks on mixed-type multivariate time-series tables $\mathbf{X} \in \mathbb{R}^{T \times F}$ via a binary target mask $\mathbf{M} \in \{0, 1\}^{T \times F}$, where $\mathbf{X}^{\text{tar}} := \mathbf{M} \odot \mathbf{X}$ and $\mathbf{X}^{\text{con}} := (\mathbf{I} - \mathbf{M}) \odot \mathbf{X}$ (with $\mathbf{I}$ denoting the all-ones matrix):
  1. **Unconditional Generation ($\mathbf{M}^U = \mathbf{I}$):** $\mathbf{X}^{\text{con}} = \mathbf{0}$, all $T \times F$ entries generated jointly.
  2. **Missing-Data Imputation ($\mathbf{M}^I_{t,f} = \mathbbm{1}(X_{t,f}\text{ is missing})$):** supports MCAR, rectangular Block missingness (`block_len=3, block_width=2`), and Sequential missingness (`seq_len=12`).
  3. **Forecasting ($\mathbf{M}^F_{t,f} = \mathbbm{1}(t > w)$):** conditions on first $w$ rows ($w \in \{12, 24, 36\}$) to generate rows $w+1 \dots T$ inside fixed window $T = 48$.
  4. **Time-Varying Metadata Conditional Generation (TV-MCG, $\mathbf{M}^M_{t,f} = \mathbbm{1}(f \in \mathcal{F})$):** generates a target feature subset $\mathcal{F}$ across all $T$ steps conditioned on remaining time-varying columns $\mathbf{X}^{\text{con}}$.
- **Transported Object:** A continuous 2D latent trajectory matrix $\mathbf{Z}_0^{\text{Lat}} \in \mathbb{R}^{T \times L}$ ($L \le F$), diffused and denoised **holistically across the entire sequence $T$ in one shot** (non-autoregressive). By default across main experiments $L = F$ (Appendix F hardcodes `200 × F`, `F × 128`, `400 × F`), while feature-axis compression ($L = F/2$ or $L = F/4$) is tested in hyperparameter/scalability ablations (Tables 7 and 11).
- **Heterogeneous Mixed-Type Handling:**
  - *Categorization rule (Sec. 4.2):* Continuous (`Num`) = real-valued or integer with $>25$ unique values, MinMax-scaled to $[0,1]$. Discrete (`Disc`) = string-type or integer with $<25$ unique values, integer-indexed and split into Binary (`Bin`, exactly 2 categories) and Categorical (`Cat`, stated as $>3$ categories—see Anomaly #9 below).
  - *Encoder input representation (Sec. 4.3):* Discrete columns use per-column lookup-table embeddings $\mathbf{e}(x_j(t)) \in \mathbb{R}^{128}$ (TabTransformer-style). Continuous columns use an 8-octave sinusoidal frequency representation (`FR`, Eq. 1):
    $$n_i(\nu) = \text{Linear}\!\left(\text{SiLU}\!\left(\text{Linear}\!\left([\sin(2^0\pi\nu), \cos(2^0\pi\nu), \dots, \sin(2^7\pi\nu), \cos(2^7\pi\nu)]\right)\right)\right)$$
    *(Internal discrepancy: Sec. 4.3 claims $n_i(\nu) \in \mathbb{R}^d$ with $d=128$, whereas Appendix F states the first MLP layer has input dimension $m \times 128 + c \times 16$, implying 16-dim continuous embeddings.)*
  - *Decoder modality-specific masked heads (Sec. 4.3, Fig. 4):* From conditioned decoder hidden sequence $\tilde{\mathbf{H}}_{\text{dec}} = \text{MLP}(\mathbf{Z}_0^{\text{Lat}}) + \text{Linear}(\text{Emb}(\mathbf{X}^{\text{con}})) \in \mathbb{R}^{T \times 128}$:
    - Binary logits: $\text{Linear}(\tilde{\mathbf{H}}_{\text{dec}}) + \mathbf{M}_{\text{bin}}$ (masked zeros replaced with a large negative constant to force 0 output) $\to$ BCE loss.
    - Categorical logits (per feature $i$): $\text{Linear}[i](\tilde{\mathbf{H}}_{\text{dec}}) + \mathbf{M}^{(i)}_{\text{cat}}$ (masked zeros add a large positive constant to class index 0) $\to$ CE loss.
    - Numerical outputs: $\sigma(\text{Linear}(\tilde{\mathbf{H}}_{\text{dec}})) \odot \mathbf{M}_{\text{num}} \in [0,1]$ $\to$ MSE loss.
- **Backbone Architecture (Appendix F):**
  - *VAE Encoder:* Per-step embedding concat $\to$ 2-layer MLP (`(128m + 16c) -> 128 -> F`) $\to$ **two separate 2-layer unidirectional RNNs** (hidden dim `200`, one for $\boldsymbol{\mu}$, one for $\log \boldsymbol{\sigma}^2$) $\to$ FC (`200 -> F` or `L`). Exact RNN cell type (`nn.RNN` vs. `GRU` vs. `LSTM`) is **never specified** in the paper text.
  - *VAE Decoder:* 2-layer MLP (`F -> 128 -> 128`) + conditional embedding linear projection + modality heads (non-recurrent; replacing MLP with RNN in decoder degrades fidelity in Table 3).
  - *Diffusion Denoiser $\epsilon_\theta$:* Independent column-wise Gaussian forward DDPM ($q(\mathbf{z}_{n,j}^{\text{Lat}}\mid \mathbf{z}_{0,j}^{\text{Lat}}) = \mathcal{N}(\sqrt{\bar{\alpha}_n}\mathbf{z}_{0,j}^{\text{Lat}}, (1-\bar{\alpha}_n)\mathbf{I}_T)$) with linear noise schedule $\beta_1 = 10^{-4}$ to $\beta_N = 0.2$. Conditional data $\mathbf{X}^{\text{con}}$ passes through `Emb` $\to$ Bi-RNN $\to$ Linear and is added to `Linear(Z_n^Lat)` (Fig. 5 draws `MLP(Z_n^Lat)`). Concatenated with Transformer sinusoidal `PE(n)`, `PE(t)` ($t_i = i/T$), and 8-dim cyclic timestamp encoding `CE(ts)` (`YEAR-MONTH-DATE-HOUR`, periods `e.g. 2025, 12, 365, 24`) projected to dim `200` $\to$ MLP $\to$ **2-layer Bi-RNN** (hidden dim `200`, bidirectional output `400`) $\to$ LayerNorm + FC (`400 -> F` or `L`).
- **Training Objective & Schedule (Sec. 4.1, 4.3–4.5, Alg. 1, App. F):**
  - Strictly **two-stage sequential training** (VAE trained first, encoder frozen to extract $\mathbf{Z}_0^{\text{Lat}}$, then DDPM trained via standard $\epsilon$-prediction MSE $\mathcal{L}_{\text{DM}} = \mathbb{E}_{n,\mathbf{E}^n}\|\epsilon_\theta(\mathbf{Z}_n^{\text{Lat}}, \mathbf{X}^{\text{con}}, n, \mathbf{t}, \mathbf{ts}) - \mathbf{E}^n\|_2^2$).
  - Stage 1 (VAE): $\mathcal{L}_{\text{VAE}} = \text{BCE} + \text{CE} + \text{MSE} + \beta\,\mathcal{D}_{\text{KL}}$, adaptive $\beta$-VAE schedule starting at $\beta_{\max}=0.1$ decaying by $0.7\times$ whenever $\ell_{\text{recons}}$ fails to improve for `10` epochs down to $\beta_{\min}=10^{-5}$. Trained `25,000` epochs, batch size `100`, Adam LR `2e-4` decaying to `1e-6`.
  - Stage 2 (DDPM): Trained `25,000` epochs, batch size `100` (equals $N$), Adam LR `1e-3`, EMA decay `0.995`.
- **Conditioning Mechanism:** Joint conditioning in both VAE decoder (`+ Linear(Emb(X^con))` plus modality-specific logit/gate masks) and DDPM denoiser (`+ Linear(Bi-RNN(Emb(X^con)))`), plus auxiliary 4-field cyclic timestamps `CE(ts)`.
- **Length / Extrapolation Contract:** **Fixed-window whole-sequence generation** at trained window $T$ (`T=48` unconditional/imputation/forecasting/DCR/synthetic TV-MCG; `T=96` real TV-MCG; `T=24` hyperparam ablation; `T=177` nasdaq100; `T=200` Card Transaction & Stock volatility; `T=500` ACF plots; `T=100..900` synthetic Sine Waves). No variable-length or autoregressive beyond-$T$ horizon extrapolation mechanism is defined; forecasting operates strictly inside the fixed $T=48$ window via mask $\mathbbm{1}(t > w)$.
- **Parameter Count:** **Not reported** anywhere in the paper (can only be bounded roughly from Appendix F layer widths; exact count depends on $F$, category cardinalities, and unspecified RNN cell type — TBD in Stage 2).
- **NFE (Number of Function Evaluations):** **$N = 100$** reverse DDPM denoising steps by default (plus 1 VAE decoder pass); ablated at $N \in \{75, 50, 25\}$ in Table 7.

---

### 1.3 Complete Inventory of Tables & Figures

#### A. All 14 Compiled Tables (Verbatim RFC-4180 CSVs in `tables_paper/`)

> **Compiled Numbering vs. Source Labels Note:** Because LaTeX table labels are non-sequential (e.g., Table 1 has `\label{Table4}`, Table 7 has `\label{Table3}`, Tables 12–14 are unlabeled) and Table 3 floats to p. 17 after Table 4 on p. 15, all CSVs follow the **exact compiled table numbers (`Table 1`–`Table 14`)** verified against `2406.16028v3.pdf`.

| Compiled # | PDF p. | CSV File | LaTeX Label & Section | Caption Summary | Datasets | Models | Metrics & Direction | Variance / Seeds |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Table 1** | p. 3 | [table_01.csv](tables_paper/table_01.csv) | `Table4` (Sec. 2) | Capability comparison across 7 criteria | — | 9 generative models (`TimeAutoDiff`, `TimeDiff`, `Diffusion-ts`, `TSGM`, `TimeGAN`, `DoppelGANger`, `EHR-M-GAN`, `CPAR`, `TabGPT`) | 6 binary flags + Sampling Time rank (`↓`) | N/A (qualitative) |
| **Table 2** | p. 14 | [table_02.csv](tables_paper/table_02.csv) | `Table2` (Sec. 5.1) | Unconditional single- & multi-sequence generation ($T=48$ single; $T=200/177$ multi) | 4 Single (`Traffic`, `Pollution`, `Hurricane`, `AirQuality`) + 2 Multi (`Card Transaction`, `nasdaq100`) | 6 models + `Real vs Real` (`Diffusion-ts` & `TSGM` = `N.A.` on multi-seq) | Disc. (`↓`), Pred. (`↓`), Temp. Disc. (`↓`), Feat. Corr. (`↓`), Sampling Time s (`↓`) | Mean `(SD)` over 10 synthetic draws from 1 trained model |
| **Table 3** | p. 17 | [table_03.csv](tables_paper/table_03.csv) | `ablation` (Sec. 5.1.2) | Component ablation study (9 variants) | `Traffic`, `Pollution`, `Hurricane`, `AirQuality` | `TimeAutoDiff` + 8 ablations (`only VAE`, `only DDPM`, `w/o Encoding`, `w/o Timestamps`, `w/o Bi-RNN`, `RNN in decoder`, `MLP in encoder`, `Smooth Noise`) | Disc., Pred., Temp. Disc., Feat. Corr. (all `↓`) | Mean `(SD)` (replicate count unstated) |
| **Table 4** | p. 15 | [table_04.csv](tables_paper/table_04.csv) | `beta_sche` (Sec. 5.1.2) | $\beta$-VAE schedule sensitivity | `Traffic` | 5 fixed $\beta \in [10^{-5}, 10^{-1}]$ + `Scheduled β` | Disc. Score (`↓`) | Mean `(SD)` (replicate count unstated) |
| **Table 5** | p. 19 | [table_05.csv](tables_paper/table_05.csv) | `TV-MCG` (Sec. 5.3) | Time-varying metadata conditional generation ($T=96$, 80/20 split) | 6 Single (`Traffic`, `Pollution`, `Hurricane`, `AirQuality`, `ETTh1`, `Energy`) | `TimeAutoDiff` vs. `Real vs Real` | Disc., Pred., Temp. Disc., Feat. Corr. (all `↓`) | Mean `(SD)` (replicate count unstated) |
| **Table 6** | p. 30 | [table_06.csv](tables_paper/table_06.csv) | `datasets` (App. B) | Dataset statistics & Predictive Score target columns | 9 datasets (7 Single + 2 Multi) | — | `# Rows`, `#-Cont.`, `#-Disc.`, `Seq. Type`, `Pred Score Col.` | N/A (metadata) |
| **Table 7** | p. 36 | [table_07.csv](tables_paper/table_07.csv) | `Table3` (App. F) | Hyperparameter sensitivity on first 2,000 rows of Traffic ($T=24$, `[1977,24,8]`) | `Traffic` (first 2,000 rows) | Base `TimeAutoDiff` + 20 hyperparameter variations | Disc., Pred., Temp. Disc., Feat. Corr. (all `↓`) | Mean `(SD)` (all Feat. Corr. SD = `0.000`) |
| **Table 8** | p. 40 | [table_08.csv](tables_paper/table_08.csv) | `MMD` (App. I) | TSGM MMD & Entropy comparison | `Traffic`, `Pollution`, `Hurricane`, `AirQuality` | 5 models + `real vs. real` / `Real` | `MMD Score` (`↓`), `Entropy Score` (context-dependent) | Single point estimate (no SD / seeds) |
| **Table 9** | p. 40 | [table_09.csv](tables_paper/table_09.csv) | `Tab_scal1` (App. J) | Scalability in sequence length ($F=5$, $T \in \{100..900\}$) | Synthetic `Sine Waves` | `TimeAutoDiff` (5 batch/length pairs) | VAE/Diff train s, Sampling s, GPU MB, Disc., Temp. Disc. (`↓`) | Mean `(SD)` on scores only |
| **Table 10** | p. 40 | [table_10.csv](tables_paper/table_10.csv) | `Tab_scal2` (App. J) | Scalability in feature dim ($T=200$, $F \in \{10..50\}$, $L=F$) | Synthetic `Sine Waves` | `TimeAutoDiff` (batch 800, 5 dims) | Same 6 runtime/memory/score columns | Mean `(SD)` on scores only |
| **Table 11** | p. 40 | [table_11.csv](tables_paper/table_11.csv) | `Tab_scal3` (App. J) | Scalability with latent compression ($T=200$, $F \in \{10..50\}$, $L=F/2$) | Synthetic `Sine Waves` | `TimeAutoDiff` (batch 800, $L=F/2$) | Same 6 runtime/memory/score columns | Mean `(SD)` on scores only |
| **Table 12** | p. 41 | [table_12.csv](tables_paper/table_12.csv) | *(unlabeled)* (App. K) | Imputation (MCAR) & mid-horizon Forecasting ($w=24$, $T=48$) | `Bike Sharing`, `Traffic`, `Pollution`, `AirQuality` | `TimeAutoDiff` + 12 `PyPOTS` baselines (`Moment` = `N.A.` on forecasting) | `MAE` (`↓`), `MSE` (`↓`) | Single point estimate (no SD / seeds) |
| **Table 13** | p. 42 | [table_13.csv](tables_paper/table_13.csv) | *(unlabeled)* (App. K) | Long- ($w=12$) & short-horizon ($w=36$) Forecasting ($T=48$) | `Bike Sharing`, `Traffic`, `Pollution`, `AirQuality` | `TimeAutoDiff` + 10 baselines (`Moment` & `MICN` omitted; `TimeLLM`/`DLinear` = `NaN` at $w=12$) | `MAE` (`↓`), `MSE` (`↓`) | Single point estimate (no SD / seeds) |
| **Table 14** | p. 43 | [table_14.csv](tables_paper/table_14.csv) | *(unlabeled)* (App. K) | Structured-mask Imputation: Block (`3×2`) & Sequential (`len=12`, $T=48$) | `Bike Sharing`, `Traffic`, `Pollution`, `AirQuality` | `TimeAutoDiff` + 12 `PyPOTS` baselines | `MAE` (`↓`), `MSE` (`↓`) | Single point estimate (no SD / seeds) |

#### B. All 16 Compiled Figures (Complete Visual Extraction in [figures_paper.md](figures_paper.md))

| Compiled # | PDF p. | Source File(s) | LaTeX Label & Section | Type | Summary & Key Takeaway |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **Figure 1** | p. 2 | `model-overview.pdf` | `Fig1` (Sec. 1) | Schematic | End-to-end unconditional VAE + latent DDPM architecture with optional $L \le F$ compression. |
| **Figure 2** | p. 5 | `MaskingScheme.pdf` | `Masking` (Sec. 3) | Schematic | 4 binary masks ($\mathbf{M}^U, \mathbf{M}^I, \mathbf{M}^F, \mathbf{M}^M$) on a $T \times F$ grid unifying all 4 tasks. |
| **Figure 3** | p. 7 | `Encoder.pdf` | `Fig2` (Sec. 4.3) | Schematic | VAE encoder: discrete lookup + continuous FR $\to$ MLP $\to$ dual RNNs for $\boldsymbol{\mu}$ and $\log\boldsymbol{\sigma}^2$. |
| **Figure 4** | p. 8 | `Decoder.pdf` | `Decoder` (Sec. 4.3) | Schematic | Conditioned VAE decoder with additive binary/categorical logit masks and multiplicative numerical gate. |
| **Figure 5** | p. 10 | `cond_gen.pdf` | `Fig3` (Sec. 4.4) | Schematic | Latent DDPM denoiser $\epsilon_\theta$ fusing noisy latent, Bi-RNN condition, PE($n,t$), CE($\mathbf{ts}$), and Bi-RNN backbone. |
| **Figure 6** | p. 15 | `ACF_AirQuality.pdf`, `ACF_ETTh.pdf` | `AutoCorr` (Sec. 5.1.2) | Empirical | Real vs. synthetic ACF up to lag 300 ($T=500$) on AirQuality (13 vars) and ETTh1 (7 vars). |
| **Figure 7** | p. 15 | `KL_Recons_loss.pdf` | `KL_Recons_loss` (Sec. 5.1.2) | Empirical | VAE KL & reconstruction loss curves (20k epochs) on Traffic across 6 $\beta$ strategies (paired with Table 4). |
| **Figure 8** | p. 16 | `Metro_Traffic_closest.pdf`, `Pollution_DCR.pdf`, `Hurricane_DCR.pdf`, `AirQuality_DCR.pdf` | `DCR_closest` (Sec. 5.1.2) | Empirical | Train vs. Test DCR histograms & nearest-neighbor $T=48$ trajectories (generalization on >20K vs. replication on <5K). |
| **Figure 9** | p. 18 | `ImputationForecasting.png` | `Impute-Forecast-Figure` (Sec. 5.2) | Empirical | Log-scale 4-dataset-averaged MAE & MSE bars across 13 models and 6 imputation/forecasting regimes (matches Tables 12–14 means). |
| **Figure 10** | p. 20 | `Traffic_Cond.pdf` | *(unlabeled)* (Sec. 5.3.1) | Empirical | TV-MCG ($T=96$) real vs. synthetic overlay for Traffic (`weather_main` 100% exact match, `temp` close tracking). |
| **Figure 11** | p. 21 | `Weather_Temp.pdf`, `Temp_Cond.pdf` | `Temp_Weather` (Sec. 5.3.2) | Empirical | Synthetic 2-variable counterfactual validation of $\mathbb{P}(\text{Temp}\mid\text{Weather})$ and $\mathbb{P}(\text{Weather}\mid\text{Temp})$ across 3 prompts. |
| **Figure 12** | p. 22 | `Temp_Cond_Traffic.pdf` | `Scenario` (Sec. 5.3.2) | Empirical | Real-world Traffic counterfactuals (`Cloudy`, `Squall`, `Clear`) across 6 timestamp windows; `Squall` suppresses peak volume ~50%. |
| **Figure 13** | p. 23 | `discriminative_score_vs_alpha.png`, `temporal_score_vs_alpha.png` | `fig:meta_robustness_horizontal` (Sec. 5.3.3) | Empirical | Disc. & Temp. Disc. scores vs. metadata corruption $\alpha \in \{0..0.6\}$ (5 runs; $\alpha=0$ contradicts Table 5!). |
| **Figure 14** | p. 39 | `volatility_MA.png` | `Scenario1` (App. H) | Empirical | Stock data ($T=200$) real vs. synth SMA(5), EMA(5), Volatility for Features 0 & 3 (near-identical point-by-point match!). |
| **Figure 15** | p. 44 | `ACF_Traffic.pdf`, `ACF_Hurricane.pdf`, `ACF_Pollution.pdf`, `ACF_Energy.pdf` | `Conditional` *(wrong label!)* (App. L) | Empirical | Lag-300 ACF plots for 4 more datasets (`ACF_Hurricane.pdf` mislabeled `"Partitioned Traffic"`). |
| **Figure 16** | p. 45 | `Pollution_Cond.pdf`, `Hurricane_Cond.pdf`, `AirQuality_Cond.pdf`, `ETTh1_cond.pdf`, `Energy_cond.pdf` | *(unlabeled)* (App. M) | Empirical | TV-MCG ($T=96$) overlays for 5 datasets (exposes Energy `rv1 == rv2` copy & Hurricane `year` copy). |

---

### 1.4 Claimed Experimental Pipeline (Paper Text Only)

#### A. Complete Dataset Inventory (All 12 Datasets Referenced Across Paper + Appendices)

> **Note:** Appendix B (line 1119) states *"six single-sequence and two multi-sequence"* datasets, Section 5.1.1 states *"eight real-world"* datasets, Table 6 lists **9** real datasets (7 single + 2 multi), Appendix H adds an **unlisted 10th real dataset (`Stock`)**, and Section 5.3.2 & Appendix J add **2 synthetic datasets** (`Temp/Weather`, `Sine Waves`).

| # | Dataset | Seq. Type | Paper-Claimed Source URL | Table 6 Rows | Entities | Cont. / Disc. ($F$) | Observed Feature Names (from Paper/Legends) | Tasks & Window Lengths ($T$) | Pred Score Col. |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| 1 | **Traffic** (Metro Interstate) | Single | `archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume` | `48,205` *(+1 header?)* | 1 | `3 / 5` (`8`) | `rain_1h`, `snow_1h`, `holiday`, `weather_main`, `weather_description`, `temp`, `clouds_all`, `traffic_volume` | Uncond/Abl/DCR/Imp/Fore (`T=48`), Hyper (`T=24`, first 2k rows), TV-MCG (`T=96`), Counterfactual (`T=48`), ACF (`T=500`) | `traffic volume` |
| 2 | **Pollution** (Beijing PM2.5) | Single | `archive.ics.uci.edu/dataset/381/beijing+pm2+5+data` | `43,825` *(+1 header?)* | 1 | `5 / 3` (`8`) | `cbwd`, `Ir`, `pm2.5`, `DEWP`, `TEMP`, `PRES`, `Iws`, `Is` | Uncond/Abl/DCR/Imp/Fore (`T=48`), TV-MCG (`T=96`), ACF (`T=500`) | `lr` *(typo for `Ir`)* |
| 3 | **Hurricane** (Florida Tourism, Farhangi 2023) | Single | `www.nhc.noaa.gov/data/` *(cites Farhangi et al., 2023)* | `9,937` | 1 *(67 counties concat.)* | `4 / 4` (`8`) | `type`, `hurricane`, `region`, `year`, `observed`, `residual`, `seasonal`, `trend` | Uncond/Abl/DCR (`T=48`), TV-MCG (`T=96`), ACF (`T=500`) | `seasonal` |
| 4 | **AirQuality** (Italian city) | Single | `archive.ics.uci.edu/dataset/360/air+quality` | `9,358` *(+1 header?)* | 1 | `1 / 12` (`13`) *(see Anomaly #2!)* | `CO(GT)`, `PT08.S1(CO)`, `NMHC(GT)`, `C6H6(GT)`, `PT08.S2(NMHC)`, `NOx(GT)`, `PT08.S3(NOx)`, `NO2(GT)`, `PT08.S4(NO2)`, `PT08.S5(O3)`, `T`, `RH`, `AH` | Uncond/Abl/DCR/Imp/Fore (`T=48`), TV-MCG (`T=96`), ACF (`T=500`) | `AH` |
| 5 | **ETTh1** (Electricity Transformer) | Single | `github.com/zhouhaoyi/ETDataset/tree/main` | `17,431` *(std is 17,420!)* | 1 | `7 / 0` (`7`) | `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`, `OT` | TV-MCG (`T=96`), ACF (`T=500`). *(NOT in Table 2 Unconditional!)* | `OT` |
| 6 | **Energy** (Appliances Energy) | Single | `kaggle.com/code/gaganmaahi224/appliances-energy-time-series-analysis` | `19,736` *(+1 header?)* | 1 | `27 / 1` (`28`) | 27 continuous (incl. identical random `rv1`, `rv2`) + 1 discrete (`lights`) | TV-MCG (`T=96`), ACF (`T=500`). *(NOT in Table 2 Unconditional!)* | `rv2` *(duplicate of `rv1`!)* |
| 7 | **Bike Sharing** (UCI daily) | Single | `archive.ics.uci.edu/ml/datasets/Bike+Sharing+Dataset` | `731` *(daily `day.csv`)* | 1 | `6 / 6` (`12`) | Drops `instant`, `yr`, `mnth` (+ datetime `dteday`) | Imp & Fore only (`T=48`, Fig. 9, Tables 12–14) | `N.a.N` |
| 8 | **Card Transaction** (IBM TabFormer) | Multi | `github.com/IBM/TabFormer/tree/main` | `20,000` (`100 × 200`) | `100` users | `2 / 6` (`8`) *(prose lists 7!)* | Prose lists 7: `Card`, `Amount`, `Use Chip`, `Merchant`, `MCC`, `Errors?`, `Is Fraud?` (8th column unspecified) | Uncond only (`T=200`, Table 2) | `Is Fraud?` |
| 9 | **nasdaq100** | Multi | `cseweb.ucsd.edu/~yaq007/NASDAQ100_stock_data.html` | `18,231` (`103 × 177`) | `103` corps | `3 / 4` (`7`) | Stock prices + NASDAQ-100 index + categorical metadata (`Industry`, etc.); period Jul 26, 2016–Apr 28, 2017 (191 days) | Uncond only (`T=177`, Table 2) | `Industry` |
| 10 | **Stock** *(unlisted in App. B!)* | Single | *Not specified* | *Not reported* | *Not reported* | *Not reported* | `Open` & `Close` (`Feature 0` & `Feature 3`) | Volatility / SMA / EMA visual only (`T=200`, App. H, Fig. 14) | N/A |
| 11 | **Synthetic Temp/Weather** | Single | Synthetic formula (Sec. 5.3.2) | `10,000` | 1 | `1 / 1` (`2`) | `Temp` (sinusoid + $\mathcal{N}(0, 4)$), `Weather` (`Sunny`/`Cloudy`/`Rainy`) | Counterfactual TV-MCG (`T=48`, Fig. 11) | N/A |
| 12 | **Synthetic Sine Waves** | Multi/Synth | Synthetic formula (App. J) | Batch `100–800` | `100–800` | `F / 0` (`5` or `10..50`) | $x_i(t) = \sin(2\pi \eta t + \theta)$, $\eta \sim U[0,1]$, $\theta \sim U[-\pi, \pi]$ | Scalability (`T=100..900`, `F=5..50`, Tables 9–11) | N/A |

#### B. Preprocessing, Scaling, Missingness & Post-Processing (Paper Claims)

- **Windowing / Segmentation (Appendix B):**
  - *Single-sequence:* Overlapping windows of length $T$ and stride $S$ (default $T=48, S=1$ in Sec. 5.1.1; $T=24, S=1$ on first 2,000 rows of Traffic in App. F yielding `[1977, 24, 8]`; $T=96$ in TV-MCG; $T=500$ in ACF plots). Paper writes erroneous formula $(N - T + S) \times T \times F$ (valid only when $S = 1$).
  - *Multi-sequence:* Filter entities with sequence length $> T$, truncate to uniform length $T$ (`100` users $\times$ `200` steps for Card Transaction; `103` corporations $\times$ `177` steps for nasdaq100).
- **Feature Typing & Scaling (Sec. 4.2):**
  - Continuous features (real-valued or integer with $>25$ unique values): **MinMax scaling to $[0, 1]$**. **Scaler fit scope (train-only vs. full dataset) is NEVER specified in the paper** — critical leakage check for Stage 2.
  - Discrete features (strings or integers with $<25$ unique values): mapped to non-negative integer indices (`0..K-1`).
  - Timestamps: parsed into 4-field `YEAR-MONTH-DATE-HOUR` tensor $\mathbf{ts} \in \mathbb{R}^{T \times 4}$, excluded from continuous/discrete feature counts, encoded via 8-dim cyclic sin/cos `CE(ts)`.
- **Raw Missing Values:** **Not documented** in the paper text! Visual inspection of Figures 8 & 16 (`AirQuality_DCR.pdf`, `AirQuality_Cond.pdf`) strongly suggests UCI AirQuality's `-200` missing-sensor sentinel was retained untreated and mapped to `0.0` under MinMax scaling.
- **Post-Processing (Sec. 4.2):** Inverse MinMax scaling for continuous features; integer indices mapped back to original category/string labels for discrete features. No explicit clipping/clamping rules stated (decoder numerical output already passes through sigmoid $\sigma(\cdot) \in (0, 1)$).

#### C. Split Topology & Authors' Explicit Motivation (Per Task & Dataset)

| Task / Experiment | Datasets | Split Topology Classification | Exact Split Specification (Paper Claim) | Authors' Explicit Motivation (Verbatim / Paraphrased from Paper) | Methodological Risks Flagged in Stage 1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Unconditional Generation** (Tables 2, 3, 4, 7, 8; Figs. 6, 7, 15) | Traffic, Pollution, Hurricane, AirQuality, Card Trans., nasdaq100 (+ ETTh1, Energy in ACF) | **`NO_HOLDOUT_POPULATION`** | No train/test split stated for training the generator; all overlapping stride-1 windows ($T=48$, $S=1$) or truncated multi-entity sequences ($T=200/177$) are used to train `TimeAutoDiff` and baselines. Train/test separation occurs only inside post-hoc TimeGAN-style Discriminative/Predictive evaluators. | Not explicitly justified beyond standard TimeGAN-style population synthesis fidelity & TSTR utility benchmarking against baselines (`Diffusion-TS`, `TSGM`, `TimeGAN`, `DoppelGANger`, `CPAR`). | No held-out real test split for generative training; combined with stride-1 overlapping windows, allows synthetic samples to match the entire real pool — likely explaining why `TimeAutoDiff` scores **better (lower) than `Real vs Real`** on 4/6 datasets in Table 2 Discriminative Score. |
| **2. Generalizability / DCR Audit** (Sec. 5.1.2, Fig. 8) | Traffic, Pollution, Hurricane, AirQuality ($T=48$) | **`50%/50% SPLIT` *(chronological vs. random window split unstated)*** | *"We split the data into training (50%) / testing (50%) sets."* | *"In generative modeling, it is essential to check whether the learned model can generate the datasets not seen in the training set... Significant overlap between the DCR distributions of the training and testing datasets suggests that the model is drawing data from the data distribution."* | If 50/50 split is applied **randomly after** stride-1 overlapping windowing, adjacent shifted windows ($[t, t+47]$ and $[t+1, t+48]$) land in opposite splits, artificially forcing Train-DCR and Test-DCR to overlap identically even under severe memorization! |
| **3. Imputation & Forecasting** (Sec. 5.2, Fig. 9, Tables 12–14) | Bike Sharing, Traffic, Pollution, AirQuality ($T=48$) | **`70% / 20% / 10% TRAIN/VAL/TEST SPLIT` *(chronological vs. random window split unstated)*** | *"For the experiments, we split the dataset into training (70%) / validation (20%) / testing (10%) sets. We independently select the best-performing checkpoint for the VAE and DDPM based on validation error."* | Independent validation-based checkpoint selection for VAE and DDPM and standardized comparison against `PyPOTS` baselines across 3 imputation masks (MCAR, Block `3×2`, Sequential `len=12`) and 3 forecasting horizons ($w \in \{12, 24, 36\}$). | (1) Unclear if chronological or random post-window split (random split of stride-1 windows leaks future/masked values directly into training!). (2) Bike Sharing has only `731` daily rows (`684` stride-1 windows of length 48 $\to$ tiny 10% test set of ~68 heavily overlapping windows!). (3) Missingness rate `p` for MCAR is **never stated** in the paper! |
| **4. TV-MCG & Metadata Corruption Robustness** (Sec. 5.3.1, 5.3.3, Table 5, Figs. 10, 13, 16) | Traffic, Pollution, Hurricane, AirQuality, ETTh1, Energy ($T=96$) | **`80% / 20% RANDOM SPLIT` *(window-level leakage risk)*** | *"To evaluate the generalization capability of TimeAutoDiff to unseen conditions, we randomly split each dataset into training and test sets using an 80%/20% ratio. Synthetic samples are then generated to match the size of the test set, with the sequence length fixed at $T=96$."* | Explicitly motivated to test *"the generalization capability of TimeAutoDiff to unseen conditions"* and measure robustness under controlled metadata corruption ($\alpha \in \{0..0.6\}$). | (1) Random 80/20 split of overlapping $T=96$, $S=1$ windows puts 95/96 identical timesteps of test windows inside training windows! (2) Conditioning on all remaining features creates severe target leakage (`weather_description -> weather_main` on Traffic; `rv2 == rv1` on Energy; `ts` year $\to$ `year` on Hurricane), and because $F-2$ real columns are copied verbatim into the synthetic sequence, synthetic vs. real test sequences are nearly identical — causing `TimeAutoDiff` to dramatically **beat `Real vs Real`** on 5/6 (Disc.) and 6/6 (Temp. Disc.) datasets! |
| **5. Counterfactual Synthetic & Scalability** (Sec. 5.3.2, App. J, Figs. 11–12, Tables 9–11) | Synthetic Temp/Weather (`10k`), Traffic (`6` windows), Sine Waves (`B=100..800`) | **`NO_HOLDOUT_POPULATION`** (generative training + out-of-distribution prompt probing) | Trained on full synthetic/real pool; evaluated on handcrafted counterfactual weather sequences (Fig. 11–12) or matched-shape draws (Tables 9–11). | Verify bidirectional conditional rule learning ($\mathbb{P}(\text{Cont}\mid\text{Disc})$ and $\mathbb{P}(\text{Disc}\mid\text{Cont})$) without real-world confounders, and test sequence-length / feature-axis scalability with $L=F/2$ compression. | Clean for synthetic proof-of-concept, though `6` chosen Traffic timestamps in Fig. 12 are arbitrary qualitative samples. |

#### D. Evaluation Metrics & Post-Hoc Classifier/Detector Specifications (Paper Claims)

- **Discriminative Score (Appendix E, citing Yoon et al. 2019):** Explicitly specifies optimizing a **2-layer LSTM** (NOT 1-layer or 2-layer GRU!) classifier to distinguish real vs. synthetic sequences (`|acc - 0.5|`, lower is better, `0` = ideal, `0.5` = perfectly separable). Hidden size, epochs, learning rate, and internal train/test ratio of the LSTM are **not specified** in the paper.
- **Predictive Score (Appendix E, citing Yoon et al. 2019):** Explicitly specifies optimizing a **2-layer LSTM** under TSTR (*Train-on-Synthetic-Test-on-Real*). Section 5.1.2 (line 665) & Table 6 clarify it predicts **one designated column per dataset** (`traffic volume`, `lr`/`Ir`, `seasonal`, `AH`, `OT`, `rv2`, `Is Fraud?`, `Industry`), rather than all next-step features simultaneously; exact loss metric (MAE vs. cross-entropy for categorical targets like `Industry` or `Is Fraud?`, given `nasdaq100` predictive score is `8.27–11.56`!) is **not specified**.
- **Temporal Discriminative Score (Appendix E, newly proposed):** For a lag $t \in \{1, \dots, T-1\}$, computes row differences $\mathbf{X}_{n+t} - \mathbf{X}_n$ for $n = 1 \dots T-t$ on both real and synthetic matrices, then runs the **2-layer LSTM Discriminative Score** on the differenced tensors, averaged over **10 randomly selected lags $t$**. *(Note: differencing categorical/integer-coded columns produces arbitrary integer differences whose meaning depends on arbitrary index ordering!)*
- **Feature Correlation Score (Appendix E, citing Kotelnikov et al. 2022 `TabDDPM`):** Averaged $L^2$-distance between mixed-type correlation matrices of real and synthetic data using **Pearson $r$** (num-num), **Theil's $U$** (cat-cat), and **Correlation Ratio $\eta$** (cat-num). Unclear whether matrices are computed per-window and averaged or flattened over $B \times T$ rows.
- **Context-FID (TS2Vec):** **NOT used anywhere** in the paper.
- **MMD & Entropy (Appendix I, Table 8):** Adopted from **Nikitin et al. (2023) (`TSGM` evaluation framework)** — note this is a distinct library from the `lim2023tsgm` diffusion baseline! Kernel choice, bandwidth, and entropy estimator are not specified.
- **Imputation & Forecasting Metrics (Sec. 5.2, Tables 12–14):** **MAE** and **MSE** via `PyPOTS` (`du2023pypots`). Exact masking rate for MCAR, exact handling of discrete/categorical columns inside MAE/MSE, and whether errors are computed on normalized `[0,1]` or raw scales are **not stated** (see Anomaly #1 below: 133/283 pairs violate $\text{MSE} \ge \text{MAE}^2$!).
- **Seeds, Replicates & Hardware:**
  - Table 2: Mean and SD over **10 synthetic datasets generated by a single trained model** (sampling/evaluator variance only — NOT multi-seed model retraining!).
  - Figure 13: Mean and error bars over **5 independent runs** per $\alpha$.
  - Tables 3, 4, 5, 7, 9–11: Mean and SD reported without stating replicate count (Table 7 `Feat. Correl.` SD is `0.000` for all 21 rows).
  - Tables 8, 12, 13, 14: Single point estimates (no SD, no seed count).
  - **Hardware (GPU/CPU model)** used for all training/sampling timing tables (Tables 2, 9, 10, 11) is **NEVER disclosed** anywhere in the paper!

---

#### E. Paper-Internal Anomalies & Red Flags (15 Verified Findings for Stage 2 Forensic Check)

1. **133 / 283 Mathematical Jensen's Inequality Violations ($\text{MSE} < \text{MAE}^2$) in Tables 12–14:** Across all valid `(model, task, dataset)` pairs in Appendix K, **133 of 283 (47.0%)** report $\text{MSE} < \text{MAE}^2$ — mathematically impossible if MAE and MSE are computed on the same scalar errors! Violations hit **124 / 156 (79.5%) of all Imputation cells** (37/52 MCAR, 43/52 Block, 44/52 Sequential; e.g., `TimeAutoDiff` Bike Sharing MCAR has `MAE = 0.4620` $\implies \text{MAE}^2 = 0.2134$, yet `MSE = 0.0996`; `MOMENT` Traffic MCAR has `MAE = 4.7193` $\implies \text{MAE}^2 = 22.27$, yet `MSE = 2.8289`) and **9 / 127 Forecasting cells** — **all 9** exclusively from the 3 added baselines (`PatchTST`, `iTransformer`, `TimeMixerPP`) on `AirQuality`/`Bike Sharing` at $w \in \{24, 36\}$, which also exhibit anomalously huge forecasting errors (`MAE` up to `2.54`, `MSE` up to `18.08`). Must inspect `ImputeEval.py` in Stage 2 (likely mismatched denominators, summed vs. averaged features, or mixed-type metric handling).
2. **AirQuality Feature-Type Contradiction (`1 Cont., 12 Disc.` vs. Continuous Plots):** Table 6 lists `AirQuality` as `1 Cont., 12 Disc.` (13 features), yet Figure 8 (`AirQuality_DCR.pdf`) and Figure 16 (`AirQuality_Cond.pdf`) plot **both** `NOx(GT)` and `NO2(GT)` as continuous floats in `[0, 1]`, and Figure 16's caption explicitly states *"The output is chosen to be heterogeneous (except AirQuality & ETTh1)"*! Meanwhile, the periodic drops to `0.00` at `t=9, 33, 57, 81` show UCI's `-200` missing-value sentinel was left uncleaned. (Suspected Stage 2 hypothesis: comma-decimal CSV parsing bug or stale Table 6 entry.)
3. **Energy `rv1 == rv2` & Traffic `weather_description -> weather_main` Leakage:** In Table 6, `Energy`'s Predictive Score target is `rv2`, and in Figure 16 (TV-MCG), `Energy`'s generated output is `(`lights`, `rv1`)` conditioned on all remaining features (which include `rv2`). Because `rv1 == rv2` identically in UCI Appliances Energy (synthetic i.i.d. random columns), `TimeAutoDiff` trivially copies `rv2` to match random noise `rv1` point-for-point! Likewise, `Traffic` TV-MCG generates `weather_main` conditioned on `weather_description` (100% deterministic match in Fig. 10), and `Hurricane` TV-MCG generates `year` while receiving `year` in `ts` (100% match in Fig. 16).
4. **35×–100× Scale Contradiction in Table 3 (Ablation) Hurricane Predictive Score:** `TimeAutoDiff` Hurricane Predictive Score is `0.098 (0.026)` in Table 2, but **`3.490 (0.097)`** in Table 3 — where 7 ablation rows sit at `3.365–4.566` while `only DDPM` (`0.034 (0.007)`, bolded winner!) and `Smooth Noise (DDPM)` (`0.091 (0.027)`) are ~100× smaller, directly contradicting Section 5.1.2's claim that *"none of the ablated models significantly outperformed the original configuration."* Also in Table 3, `Smooth Noise (DDPM)` Discriminative Score is identically `0.140 (0.016)` on both Hurricane and AirQuality.
5. **Figure 13 ($\alpha=0.0$) Contradicts Table 5 Across All 6 Datasets:** Section 5.3.3 claims to use *"the same experimental protocol as in subsection 5.3.1"*, yet Figure 13's $\alpha=0.0$ points disagree dramatically with Table 5 (e.g., AirQuality Disc. `0.090` in Table 5 vs. `~0.015` in Fig. 13a; Hurricane Disc. `0.014` vs. `~0.057`; Energy Temp. Disc. `0.224` vs. `~0.075`).
6. **Section 5.2 SOTA / Top-2 Count Arithmetic Errors & Stale Baseline Count:** Section 5.2 prose claims *"nine established baseline models"* then lists **12**; claims `31/48` top-2 (`23` SOTA + `6` 2nd-best in forecasting + `2` 2nd-best in imputation) and `10/12` leads on Traffic. Exact verification of Tables 12–14 yields **`23/48` SOTA (exact)**, **`4/48` 2nd-best (`27/48` top-2, NOT `31/48`)** — `13 + 4 = 17` forecasting, `10 + 0 = 10` imputation — and `9/12` SOTA + `1` 2nd-best on Traffic. (The "+2" in imputation appears to be stale from before `PatchTST` was added.) Additionally, Table 13 completely omits `Moment` and `MICN` rows.
7. **Section 4.3 vs. Appendix F Continuous Embedding Dimension Mismatch:** Section 4.3 (lines 317, 332, 338) defines $n_i(\nu) \in \mathbb{R}^d$ with $d = 128$ and $\mathbf{E}(t) \in \mathbb{R}^{(m+c)d}$, whereas Appendix F (line 1368) specifies the encoder's first MLP input width as `Num of disc var. × 128 + Num of cont var. × 16`.
8. **Appendix F Hyperparameter Prose vs. Table 7 Contradictions:** Line 1440 lists ablated training epochs as `(20000, 15000, 10000)`, whereas Table 7 reports `15000, 10000, 5000`. Line 1455 claims $L = F/2$ *"slightly improves discriminative and temporal discriminative scores"*, whereas Table 7 shows Temporal Discriminative **worsening 2.8×** (`0.034 -> 0.096`).
9. **Mathematical & Algorithmic Slips:**
   - *Appendix A (line 1115):* Treats $\mathbb{E}_{q_\phi}[\log \mathcal{N}(0, \mathcal{I}_{TF\times TF})]$ as `"Const."` even though it depends on $\phi$.
   - *Algorithm 2 (lines 555, 557):* Reverse DDPM update uses $+\beta_n \mathbf{z}$ instead of $+\sqrt{\beta_n}\mathbf{z}$ (or $\tilde{\sigma}_n \mathbf{z}$), adds noise even at $n=1$, and reshapes to `(T, F)` instead of `(T, L)`.
   - *Appendix B (line 1123):* Window count formula $(N - T + S)$ is wrong for $S > 1$ (should be $\lfloor(N-T)/S\rfloor + 1$).
   - *Section 4.2 (line 301):* `"more than 25"` vs. `"fewer than 25"` leaves cardinality `25` unassigned; `"exactly two"` vs. `"more than three"` leaves cardinality `3` unassigned.
10. **Table 6 Row Counts Off by +1 (Header Line Count?) & ETTh1 / Card Transaction Discrepancies:** Four UCI row counts in Table 6 (`Traffic=48,205`, `Pollution=43,825`, `AirQuality=9,358`, `Energy=19,736`) are exactly `+1` above the canonical data row counts (`48,204`, `43,824`, `9,357`, `19,735` — i.e., `wc -l` including CSV header!). `ETTh1` is listed as `17,431` (canonical is `17,420`). `Card Transaction` lists `2 Cont. + 6 Disc. = 8` features in Table 6 but names only **7** columns in Appendix B prose (line 1174). `Pollution` Pred Score Col. is written `lr` (lowercase L) instead of `Ir` (capital I).
11. **Dataset Count & Coverage Gaps:** Sec. 5.1.1 mentions 8 datasets (incl. `ETTh1` and `Energy`), yet Table 2 evaluates only 6 (omitting `ETTh1` and `Energy`); Appendix H evaluates an unlisted `Stock` dataset (`T=200`) with near-identical point-by-point Real vs. Synth curves (Fig. 14).
12. **Broken / Stale LaTeX Cross-References & Plot Labels:**
    - Line 666 hardcodes `"Table 4 in Appendix B"` (compiled dataset table is **Table 6**).
    - Table 5 caption references `Figure~\ref{Conditional} (Appendix M)` — compiles to **Figure 15 (Appendix M)** because `\label{Conditional}` was placed on Figure 15 (Appendix L, ACF plots) instead of Figure 16 (Appendix M, TV-MCG plots)!
    - `ACF_Hurricane.pdf` (Fig. 15) has plot titles `"Autocorrelation Plot of Partitioned Traffic"` / `"Partitioned Sythetic Traffic"`; all synthetic ACF plots misspell `"Sythetic"` and hardcode `"Time Lag (hours)"` on monthly (`Hurricane`) and 10-minute (`Energy`) data.
    - Figure 8 caption says `(memorization regime)` where `(generalization regime)` was meant (line 817); Sec. 5.3 says `"two complementary parts"` then lists three `(i)–(iii)`.
13. **TimeAutoDiff Beating `Real vs Real` Oracle:** Beats `Real vs Real` on 4/6 datasets in Table 2 Discriminative Score (`0.026` vs. `0.053` Traffic, `0.016` vs. `0.048` Pollution, `0.215` vs. `0.225` Card Trans., `0.067` vs. `0.190` nasdaq100) and on 5/6 (Disc.) & 6/6 (Temp. Disc.) datasets in Table 5 TV-MCG (where `Real vs Real` on Energy is an alarming `0.270` / `0.300`!). Strongly points to overlapping-window split artifacts and shared real conditioning columns in TV-MCG.
14. **Missing Crucial Reproducibility Specifications:** No GPU hardware reported for timing/memory tables; no random seeds reported; no MCAR missingness fraction `p` reported; no RNN cell type (`RNN`/`GRU`/`LSTM`) stated for VAE/DDPM backbones; no LSTM hidden size/epochs stated for evaluators; no baseline hyperparameter details (deferred to `ImputeEval.py`).
15. **Paper Claim about TimeWeaver:** Section 5.3.1 (line 949) asserts *"no public implementation of the model [TimeWeaver] is available"* (recorded as paper claim only).

---

## Stage 2: Official Repository Forensic Audit

*TBD in Stage 2.*

---

## Stage 3: Paper-vs-Repo Discrepancy Log

*TBD in Stage 3.*

---

## Stage 4: Split Motivation & DISB Adaptation Decision

*TBD in Stage 4.*

---

## Stage 5: Reproducibility Verdict (Per Experiment)

*TBD in Stage 5.*
