# Paper Audit: TabSyn (`42_tabsyn`)

* **Paper ID:** `42_tabsyn` (Category E — Static Mixed-Type Tabular Boundary Works [Reference Only], Roster #42)
* **Title:** *Mixed-Type Tabular Data Synthesis with Score-based Diffusion in Latent Space*
* **arXiv Version Audited:** `arXiv:2310.09656v3` (`cs.LG`; v1: `2023-10-14`, v3: `2024-05-11`)
* **Venue:** ICLR 2024 **Oral Presentation** (OpenReview: `https://openreview.net/forum?id=4Ay23yeuz0`, compiled PDF header: `Published as a conference paper at ICLR 2024`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repo `https://github.com/amazon-science/tabsyn` (`main`, commit `cb5ac0f74ec36ee88e7a974a393dfbef50d42da7`).
* **Category E Scope:** Reference boundary audit focusing on (1) mixed-type **VAE latent codec** (tokenizer + Transformer VAE + EDM latent diffusion), (2) the **canonical TabSyn evaluation suite** (Shape / Trend / MLE / C2ST / $\alpha$-Precision / $\beta$-Recall / DCR, inherited by ClavaDDPM, RelDiff, TabDiff, etc.), and (3) **static-vs-temporal boundary positioning** relative to **DISB (Direct–Inverse Schrödinger Bridge)** — *not* packaged for temporal reproduction (`0` overlap with `P01`–`P07`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2310.09656v3.pdf`, `latex_src/*.tex`, rendered `Fig/*.pdf`) and OpenReview API metadata with **zero GitHub inspection**. Stages 2–5 were audited from a fresh local clone of `https://github.com/amazon-science/tabsyn` only after all Stage 1 files were written and verified on disk.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved in [`citation.bib`](citation.bib) (key: `zhang2024tabsyn`).
* **Authors (exact arXiv/camera-ready order):** Hengrui Zhang$^1$ (internship at AWS; `hzhan55@uic.edu`), Jiani Zhang$^2$ (corresponding author; `zhajiani@amazon.com`), Balasubramaniam Srinivasan$^2$, Zhengyuan Shen$^2$, Xiao Qin$^2$, Christos Faloutsos$^2$, Huzefa Rangwala$^{2,3}$, George Karypis$^2$.
  * Affiliations: $^1$University of Illinois at Chicago; $^2$Amazon Web Services; $^3$George Mason University (on LOA).
* **Venue & Metadata Provenance:**
  * Compiled PDF (`2310.09656v3.pdf`, 29 pages) uses `\usepackage{iclr2024_conference,times}` with `\iclrfinalcopy`, header `Published as a conference paper at ICLR 2024`, and arXiv stamp `arXiv:2310.09656v3 [cs.LG] 11 May 2024`.
  * `arxiv_meta.xml`: primary category `cs.LG`, `<published>2023-10-14T19:59:03Z</published>`, `<updated>2024-05-11T06:07:42Z</updated>`, `<arxiv:comment>Accepted by ICLR 2024 (Oral Presentation). Code is available at: https://github.com/amazon-science/tabsyn</arxiv:comment>`.
  * OpenReview API (`api2.openreview.net`): forum ID `4Ay23yeuz0`, venue `ICLR 2024 oral`.
* **Paper-Claimed Code & Data URLs (Unverified in Stage 1):**
  * Primary repo (Abstract, p. 1): `https://github.com/amazon-science/tabsyn` (no license stated in paper).
  * 6 UCI dataset URLs explicitly cited in App. E.1 footnotes (`adult` ID 2, `default` ID 350, `shoppers` ID 468, `magic` ID 159, `beijing` ID 381, `news` ID 332).
  * Metric library: `SDMetrics` (`https://docs.sdv.dev/sdmetrics`, App. E.4 & F.3); DCR methodology blog (`clearbox.ai`, App. F.6).
  * 7 baseline repos cited in App. G.2 (`sdv-dev/CTGAN`, `vanderschaarlab/GOGGLE`, `kathrinse/be_great`, `JayoungKim408/STaSy`, `ChaejeongLee/CoDi`, `yandex-research/tab-ddpm`).

---

### 1.2 Model & Paradigm Summary (Mixed-Type VAE Latent Codec + EDM Latent Diffusion)

* **Core Paradigm & Transported Object:**
  * Two-stage **decoupled latent score-based diffusion** for **static, single-table, i.i.d. mixed-type tabular rows** $\mathbf{x} = [\mathbf{x}^{\mathrm{num}}, \mathbf{x}^{\mathrm{cat}}]$ with $M_{\mathrm{num}}$ numerical and $M_{\mathrm{cat}}$ categorical columns ($M = M_{\mathrm{num}} + M_{\mathrm{cat}}$).
  * **Stage 1 (Codec — Mixed-Type Transformer $\beta$-VAE, Sec. 3.2 & App. D.1):**
    1. **Preprocessing (App. G.1):** Missing numerical cells filled with column mean; missing categorical cells treated as an extra category. Numerical columns transformed via scikit-learn `QuantileTransformer`; categorical columns via `OneHotEncoder` ($\mathbf{x}_i^{\mathrm{oh}} \in \mathbb{R}^{1 \times C_i}$). *(Scaler fit scope — train-only vs. full-table — is NOT explicitly specified in App. G.1; flag for Stage 2!)*
    2. **Column-wise Feature Tokenizer (Eq. 1–2, inspired by FT-Transformer):** Maps each column independently to a $d$-dim token ($d = 4$ globally across all datasets):
       $$\mathbf{e}_i^{\mathrm{num}} = x_i^{\mathrm{num}} \mathbf{w}_i^{\mathrm{num}} + \mathbf{b}_i^{\mathrm{num}}, \qquad \mathbf{e}_i^{\mathrm{cat}} = \mathbf{x}_i^{\mathrm{oh}} \mathbf{W}_i^{\mathrm{cat}} + \mathbf{b}_i^{\mathrm{cat}}, \qquad \mathbf{E} \in \mathbb{R}^{M \times d}.$$
    3. **Transformer Encoder & Decoder (App. D.1, Fig. 7):** Two parallel 2-layer Transformers (a $\bm{\mu}$-encoder and a $\log\bm{\sigma}$-encoder) with **single-head** self-attention (`without multi-head`), residual Add & Norm, and 2-layer ReLU FFN ($d=4 \to D=128 \to d=4$). Reparameterization $\mathbf{Z} = \bm{\mu} + \bm{\sigma}\odot\bm{\varepsilon} \in \mathbb{R}^{M \times d}$ feeds a symmetric 2-layer Transformer decoder yielding $\hat{\mathbf{E}} \in \mathbb{R}^{M \times d}$.
    4. **Symmetric Detokenizer (Eq. 3):** Linear projection $\hat{x}_i^{\mathrm{num}} = \hat{\mathbf{e}}_i^{\mathrm{num}}\hat{\mathbf{w}}_i^{\mathrm{num}} + \hat{b}_i^{\mathrm{num}}$ for numericals; $\mathrm{Softmax}(\hat{\mathbf{e}}_i^{\mathrm{cat}}\hat{\mathbf{W}}_i^{\mathrm{cat}} + \hat{\mathbf{b}}_i^{\mathrm{cat}})$ for categoricals. *(Exact reconstruction loss formula — MSE for num + CE for cat, weighting between num/cat — is NOT explicitly written in Sec. 3.2; check in Stage 2!)*
    5. **Adaptive $\beta$-Annealing (Eq. 4, Alg. 1, Sec. 4.4):** $\mathcal{L} = \ell_{\mathrm{recon}}(\mathbf{x}, \hat{\mathbf{x}}) + \beta\,\ell_{\mathrm{kl}}$. Starts at $\beta_{\max} = 0.01$ (`0.001` for Shoppers), decays $\beta \leftarrow \lambda\beta$ ($\lambda = 0.7$) whenever $\ell_{\mathrm{recon}}$ fails to decrease for $S$ epochs, down to $\beta_{\min} = 10^{-5}$, trained for **4,000 epochs** with Adam.
  * **Stage 2 (Latent Diffusion — VE-SDE / EDM with Linear $\sigma(t)=t$, Sec. 3.3, App. B–C, D.2):**
    1. **Transported Latent:** Flattens the deterministic encoder mean (`Alg. 2 L1`: $\mathbf{z}_0 \sim p(\bm{\mu})$) into $\mathbf{z}_0 \in \mathbb{R}^{1 \times Md}$.
    2. **Forward / Reverse SDE (Eqs. 5–7):** VE-SDE with $s(t)=1$ and linear noise level $\sigma(t)=t$: $\mathbf{z}_t = \mathbf{z}_0 + \sigma(t)\bm{\varepsilon}$ ($\bm{\varepsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$); reverse SDE $\mathrm{d}\mathbf{z}_t = -2\dot{\sigma}(t)\sigma(t)\nabla_{\mathbf{z}_t}\log p(\mathbf{z}_t)\,\mathrm{d}t + \sqrt{2\dot{\sigma}(t)\sigma(t)}\,\mathrm{d}\bm{\omega}_t$ (and PF-ODE $\mathrm{d}\mathbf{z}/\mathrm{d}t = -\dot{\sigma}(t)\sigma(t)\nabla_{\mathbf{z}}\log p(\mathbf{z};\sigma(t))$ in App. C.1).
    3. **Denoising Backbone (App. D.2, Fig. 8):** 5-layer SiLU MLP (`FC_in` $Md \to 1024$ + sinusoidal $t_{\mathrm{emb}}$ $\to$ `1024 → 2048 → 2048 → 1024` $\to$ `FC_out` $1024 \to Md$; ~**10M trainable parameters**, App. G.2).
    4. **NFE & Sampling Speed:** Converges in **12–20 NFEs** (Fig. 4: Adult 20, Default 16, Shoppers 12); `1.784s` to sample Adult (~32k rows) on RTX 4090 (Table 8). *(Exact ODE/SDE solver — Euler vs. Heun 2nd-order EDM — and $p(t)$ sampling distribution / $\sigma_{\min},\sigma_{\max}$ are NOT specified in the paper; check in Stage 2!)*
  * **Conditioning & Zero-Shot Imputation (App. F.4, Alg. 4):** Strictly **unconditional** training $p_\theta(\mathcal{T})$. Missing value imputation is bolted on at inference via **RePaint** in latent space: masked columns are pre-filled with column mean (num) or uniform $[1/C_j, \dots, 1/C_j]$ (cat), encoded once by the frozen Transformer VAE, and token-aligned latent mask $\mathbf{m} \in \{0,1\}^{Md}$ mixes $\mathbf{z}_{t_{i-1}}^{\mathrm{known}}$ and denoised $\mathbf{z}_{t_{i-1}}^{\mathrm{unknown}}$ with $U$ resampling loops (exact $U$ and NFE unspecified in paper!).
  * **Temporal / Sequential Contract:** **NONE.** Strictly i.i.d. static rows (`W=1`, zero sequence dimension, zero temporal ordering, zero variable-length masking, zero entity/panel hierarchy). Even `Beijing` (an hourly PM2.5 time series) is treated as 43,824 independent i.i.d. rows shuffled by a random split!

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (13 Numbered Tables: 5 Main Body + 8 Appendix; Plus 4 Algorithms)

All 13 tables were extracted verbatim into RFC-4180 CSVs under [`tables_paper/`](tables_paper/) and programmatically verified via Python `csv.reader`:

| Table # | CSV File | PDF Location | LaTeX Label | Rows × Cols | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`table_1.csv`](tables_paper/table_1.csv) | Sec. 4.2, p. 6 | `tbl:exp-shape` | 10 × 8 | Column-wise density error rate (`% ↓`, KST/TVD) across 6 datasets + Average + `Improv.` (20 draws; GOGGLE deterministic; GReaT OOM on News; TabDDPM `78.75%` collapse on News). |
| **Table 2** | [`table_2.csv`](tables_paper/table_2.csv) | Sec. 4.2, p. 6 | `tbl:exp-trend` | 10 × 8 | Pair-wise column correlation error rate (`% ↓`, Pearson/Contingency) across 6 datasets + Average + `Improve.` (GReaT reported Average `44.24` contradicts actual 5-dataset mean `40.52`!). |
| **Table 3** | [`table_3.csv`](tables_paper/table_3.csv) | Sec. 4.3, p. 7 | `tbl:exp-mle` | 10 × 8 | Machine Learning Efficiency (XGBoost: AUC `↑` on 4 cls datasets, RMSE `↓` on Beijing & News + `Average Gap %` vs Real; TabDDPM excludes News `4.86` from avg gap). |
| **Table 4** | [`table_4.csv`](tables_paper/table_4.csv) | Sec. 4.4, p. 8 | `tbl:beta` | 6 × 3 | Adult adaptive $\beta$-VAE ablation ($\beta \in \{10^{-1}..10^{-5}\}$ vs Scheduled $\beta$: Single `0.58%`, Pair `1.54%`; $\beta=10^{-5}$ collapses to `41.96%` / `69.17%`). |
| **Table 5** | [`table_5.csv`](tables_paper/table_5.csv) | Sec. 4.4, p. 8 | `tbl:ablation` | 4 × 3 | Adult encoding/diffusion ablation (`TabDDPM`, `TabSyn-OneHot`, `TabSyn-DDPM`, `TabSyn`). |
| **Table 6** | [`table_6.csv`](tables_paper/table_6.csv) | App. E.1, p. 18 | `tbl:exp-dataset` | 6 × 8 | Dataset statistics (`# Rows`, `# Num`, `# Cat`, `# Train`, `# Validation`, `# Test`, `Task`) for 6 UCI datasets. |
| **Table 7** | [`table_7.csv`](tables_paper/table_7.csv) | App. E.2, p. 20 | `tbl:salesman` | 8 × 6 | Qualitative taxonomy of 8 generative models (`Base Model`, `Compatibility`, `Robustness`, `Quality`, `Efficiency`). |
| **Table 8** | [`table_8.csv`](tables_paper/table_8.csv) | App. F.1, p. 22 | `tbl:time` | 8 × 3 | Training & sampling wall-clock time on Adult (RTX 4090; TabSyn `1758s + 664s` train, `1.784s` sample vs TabDDPM `28.92s`). |
| **Table 9** | [`table_9.csv`](tables_paper/table_9.csv) | App. F.2, p. 23 | `tbl:exp-alpha-precision` | 8 × 9 | $\alpha$-Precision (`↑`, 0–100 scale) + Average + Ranking. **Bold error:** CTGAN (`96.96`) beats bolded TabSyn (`96.80`) on News! Also miscomputed averages for CoDi (`87.03` vs `87.53`) and TabSyn (`98.67` vs `98.77`). |
| **Table 10** | [`table_10.csv`](tables_paper/table_10.csv) | App. F.2, p. 23 | `tbl:exp-beta-recall` | 8 × 9 | $\beta$-Recall (`↑`, 0–100 scale) + Average + Ranking. GReaT reported Average `43.34` accidentally copies Beijing's value (true 5-dataset mean `42.86`). |
| **Table 11** | [`table_11.csv`](tables_paper/table_11.csv) | App. F.3, p. 23 | `tbl:exp-detection` | 9 × 7 | C2ST logistic regression detection score (`↑`, SDMetrics `0–1`, no `± SD`, missing bold on Beijing & News). |
| **Table 12** | [`table_12.csv`](tables_paper/table_12.csv) | App. F.4, p. 26 | `tbl:exp-impute` | 2 × 7 | Zero-shot target-column imputation with TabSyn vs `Real with XGBoost` (suspiciously beats Real XGBoost by `+10.2` AUC on Default and `-39%` RMSE on Beijing!). |
| **Table 13** | [`table_13.csv`](tables_paper/table_13.csv) | App. F.6, p. 27 | `tbl:dcr` | 5 × 3 | DCR score (`%` closer to train than holdout; `50%` ideal) on Default & Shoppers (SMOTE `91.41%` / `96.40%`; TabSyn `51.20%` / `52.90%`). |

#### Compiled Figures (10 Numbered Figures: 6 Main + 4 Appendix; Plus 1 Unused Asset `Fig/framework.pdf`)

Full visual inspection and plot-read observations are documented in [`figures_paper.md`](figures_paper.md):
* **Main Body (Figs. 1–6):** 5-metric radar chart (**Fig. 1**, mislabels MLE Gap % `↓` as `MLE ↑`), TabSyn system overview (**Fig. 2**), Adult $\beta$-VAE loss curves (**Fig. 3**), NFE convergence curves on Adult/Default/Shoppers (**Fig. 4**), single-column KDE/bar plots (**Fig. 5**, categorical counts reveal ~90% train+val size!), pair-wise correlation divergence heatmaps (**Fig. 6**).
* **Appendix (Figs. 7–10):** Transformer VAE architecture (**Fig. 7**), 5-layer denoising MLP (**Fig. 8**), VAE training-epoch sensitivity on Adult/Default (**Fig. 9**), and DCR histograms on Default/Shoppers (**Fig. 10**, periodic modes at `0, 2, 4` indicate L1 distance on `[0,1]`-num + one-hot cat!).

---

### 1.4 Claimed Experimental Pipeline & Canonical Evaluation Suite (Paper Text)

#### Datasets, Split Topology & Authors' Exact Motivation
* **6 UCI Single-Table Datasets (Table 6, App. E.1):** `Adult` (`48,842 × [6 num, 9 cat]`, Cls), `Default` (`30,000 × [14, 11]`, Cls), `Shoppers` (`12,330 × [10, 8]`, Cls), `Magic` (`19,019 × [10, 1]`, Cls), `Beijing` (`43,824 × [7, 5]`, Reg), `News` (`39,644 × [46, 2]`, Reg). Target column is included in `# Num` (Reg) or `# Cat` (Cls).
* **Split Topology Classification:** **Static i.i.d. Row Hold-Out (`IID_ROW_HOLDOUT`)** — *two different split protocols across metrics!*
  1. **Primary Benchmark Split (`8:1:1` random split / official Adult test, App. E.1 & E.4):**
     * `Adult`: official test set (`16,281`), official train (`32,561`) split `8:1` into `28,943` train / `3,618` val.
     * Other 5 datasets (`Default`, `Shoppers`, `Magic`, `Beijing`, `News`): random `8:1:1` train / val / test with a fixed seed (seed value unstated).
     * **Note on Train vs. Train+Val ambiguity:** App. E.1 lists `# Train` and `# Validation` separately (80%/10%), while App. E.4 says *"each dataset is first split into the real training and testing set. The generative models are learned on the real training set... we first train the machine learning model on the real training set, split into training and validation sets with a 8:1 ratio"* — implying generative models are trained on **90% (train+val)** and MLE splits that 90% into 8:1 (`80%/10%`) across 20 random trials! This also matches Figure 5's categorical bar counts (`~32k` Adult, `~27k` Default, `~11k` Shoppers, `~39k` Beijing)! *(Verify exact split sizes in Stage 2!)*
  2. **Separate Privacy / DCR Split (`50:50` equal split, App. F.6):** Specifically for DCR (Fig. 10 & Table 13 on Default and Shoppers), the dataset is re-divided into **two equal halves** (50% train / 50% holdout), models are retrained on the 50% train half, and a synthetic set of the same 50% size is sampled.
* **Authors' Exact Motivation:**
  * Primary split (Sec. 4.3, App. E.1 & E.4): Holds out a real test set strictly for **downstream Machine Learning Efficiency (TSTR: Train-on-Synthetic, Test-on-Real)** and target imputation, matching prior tabular diffusion benchmarks (`TabDDPM`, `STaSy`, `CoDi`).
  * 50:50 DCR split (App. F.6): Ensures equal sample size between training and holdout sets so that a non-memorizing generator yields an exact **`50%`** null probability of a synthetic row being closer to train than holdout (unequal split sizes would bias nearest-neighbor distance toward the larger reference set!).
  * **Critical Temporal Blindspot:** `Beijing` PM2.5 (`43,824` hourly observations over 5 years) is split **randomly (i.i.d.)** rather than chronologically, leaking adjacent-hour autocorrelation between train and test!

#### Canonical TabSyn Evaluation Metrics Suite (Inherited by ClavaDDPM, RelDiff, TabDiff, etc.)
All metrics are reported as mean ± SD over **20 randomly sampled synthetic sets** (Sec. 4.1; except GOGGLE fixed-seed, Table 11 C2ST, Table 12 Imputation):
1. **Column-wise Density Estimation ("Shape", Table 1, App. E.3.1, SDMetrics):** Numerical = `KST` ($\sup_x |F_r(x)-F_s(x)|$); Categorical = `TVD` ($\frac{1}{2}\sum_\omega |R(\omega)-S(\omega)|$). Averaged across all columns and reported as **Error Rate (%) = `100 × (1 − SDMetrics Shape Score)`** (`↓`). *(Paper does not state whether compared against `real_train` or `real_test` — verify in Stage 2!)*
2. **Pair-wise Column Correlation ("Trend", Table 2, App. E.3.2, SDMetrics):** Num–Num = $\frac{1}{2}|\rho^R(x,y)-\rho^S(x,y)|$; Cat–Cat = Contingency TVD $\frac{1}{2}\sum_{\alpha,\beta}|R_{\alpha,\beta}-S_{\alpha,\beta}|$; Num–Cat = numerical bucketed into categories then Contingency TVD. Reported as **Error Rate (%) = `100 × (1 − SDMetrics Trend Score)`** (`↓`).
3. **Machine Learning Efficiency (`MLE`, Table 3, App. E.4):** `XGBoost` Classifier (AUC `↑`) / Regressor (RMSE `↓`) with 20 random `8:1` train/val hyperparameter grid searches (`n_estimators ∈ {10,50,100}`, `min_child_weight ∈ {5,10,20}`, `max_depth ∈ {1,10}`, `gamma ∈ {0.0,1.0}`) evaluated on real test set. Continuous regression targets standardized (following CoDi). `Average Gap %` = mean relative degradation vs. `Real`.
4. **High-Order Sample Fidelity & Coverage ($\alpha$-Precision & $\beta$-Recall, Tables 9–10, App. F.2):** Following Alaa et al. (2022) & GOGGLE (excluding Authenticity due to negative correlation with $\beta$-Recall), scaled to `0–100` (`↑`). *(Paper omits exact embedding/encoding passed to `synthcity`/Alaa evaluator and whether evaluated vs. train or test — check in Stage 2!)*
5. **Detection / Classifier Two-Sample Test (`C2ST`, Table 11, App. F.3):** SDMetrics `LogisticDetection` (`0–1`, `↑`; higher = harder to distinguish real vs. synthetic). *(Unspecified whether real reference is train or test, or CV folds — check in Stage 2!)*
6. **Privacy / Distance to Closest Record (`DCR`, Table 13 & Fig. 10, App. F.6):** Under `50:50` split, fraction (%) of synthetic rows whose closest real neighbor lies in `train` rather than `holdout` (ideal = `50%`). *(Exact distance norm and feature encoding unstated in text; Fig. 10 periodic peaks at `0, 2, 4` strongly suggest L1 distance on `[0,1]` num + one-hot cat — verify in Stage 2!)*
7. **Zero-Shot Target Imputation (Table 12, App. F.4):** Masks target column, runs Alg. 4 (RePaint in VAE latent space), compares AUC/RMSE vs `Real with XGBoost`.

---

### 1.5 Paper-Internal Anomalies & Stage 2 Forensic Targets

1. **Phantom 7th Dataset `"Faults"` (Sec. 4.1, `4_experiments.tex` L5):** Claims *"six real-world tabular datasets"* then explicitly lists **seven**: `Adult, Default, Shoppers, Magic, Faults, Beijing, and News`. `Faults` never appears in Table 6 or any result table.
2. **Table 9 ($\alpha$-Precision) False Best-On-All Claim & Arithmetic Errors:** On `News`, `CTGAN` achieves **`96.96 ± 0.17`**, beating bolded `TabSyn` (**`96.80 ± 0.25`**), contradicting caption/text claims that TabSyn beats all baselines on all datasets. Moreover, reported Averages are miscomputed for `CoDi` (`87.03` reported vs. `87.53` actual) and `TabSyn` (`98.67` reported vs. `98.77` actual), and `GOGGLE` News (`86.41`) matches `TVAE` News (`86.41`) identically.
3. **Table 2 & Table 10 Arithmetic Errors:** In Table 2 (`Trend`), `GReaT`'s 5-dataset average is reported as `44.24` instead of **`40.52`** (`+3.72` error); `GOGGLE` (`28.28` vs. `28.29`) and `TabDDPM` (`5.34` vs. `5.35`) are off by `0.01`. In Table 10 ($\beta$-Recall), `GReaT`'s reported Average (`43.34`) copies `Beijing`'s entry (`43.34`) instead of the true 5-dataset mean **`42.86`**.
4. **Table 1 Headline `86.0%` Improvement Framing:** Computed as `(7.72 − 1.08)/7.72 = 86.0%` against `STaSy` (`7.72`), which is the best generative 6-dataset mean *only because `TabDDPM` collapsed on News (`78.75%`)*. On the 5 non-News datasets, TabDDPM averages `1.67%` vs. TabSyn `0.97%` (`41.9%` reduction), and non-generative `SMOTE` averages `2.30%` across all 6 datasets.
5. **Suspicious Table 12 Zero-Shot Imputation Advantage (`+10.2` AUC on Default, `-39%` RMSE on Beijing):** Unconditional zero-shot `Impute with TabSyn` beats supervised `Real with XGBoost` by huge margins (`87.2` vs `77.0` on Default; `96.6` vs `92.6` on Shoppers; `0.258` vs `0.423` on Beijing). **High-priority Stage 2 forensic target:** inspect `impute.py` for target leakage through VAE encoding, split mismatch, or metric calculation!
6. **Flawed Proposition 1 Proof (App. C.1, `appendix.tex` L160–191):** Substitutes the single-sample conditional noise $-\bm{\varepsilon}/\sigma(t)$ for the marginal score $\nabla_{\mathbf{z}_t}\log p(\mathbf{z}_t)$ (valid only for a Dirac-delta $p(\mathbf{z}_0)$) to claim identically zero 1-step Euler discretization error when $\sigma(t)=t$. Also Eq. (9) writes mean $\mathbf{0}$ instead of $\mathbf{z}_0$, Alg. 1 overloads $\mathbf{z}/\hat{\mathbf{z}}$, App. D.2 Eq. (27) omits $\mathbf{t}_{\mathrm{emb}}$ (`FC_1(h_0)` instead of `h_in`), and App. D.2 mis-cites Fig. 7 instead of Fig. 8.
7. **Table 11, Table 3, Fig. 1, Fig. 4 Minor Editorial Bugs:** Table 11 omits bolding on `Beijing`/`News` and duplicates two prose sentences verbatim (`appendix.tex` L525); Table 3 puts footnote `^1` instead of `^2` on TabDDPM's `9.14%`; Fig. 1 mislabels MLE Gap % `↓` as `MLE ↑` and plots outdated baseline vertices; Fig. 4 text claims STaSy needs `50–200` NFEs while the plot marks `256` on Default; `Magic` lists `19,019` rows instead of UCI's `19,020`.
8. **Critical Stage 2 Checks (to verify in official repo):**
   * Exact preprocessing & `QuantileTransformer` / `OneHotEncoder` fit scope (train-only vs. full-table leakage).
   * Exact split sizes (90% train vs. 80/10/10) and random seeds; how `News` was reduced to `46 Num + 2 Cat` and why `Magic` has `19,019` rows.
   * Exact VAE architecture (single-head vs. multi-head attention, token dim, reconstruction loss weighting) and EDM preconditioning/solver (`Heun` vs. `Euler`, NFE default, $\sigma$ bounds, `μ` scaling).
   * Exact domain & reference sets (`train` vs. `test`) in `eval_density.py`, `eval_quality.py`, `eval_detection.py`, `eval_mle.py`, `eval_dcr.py`, and `impute.py` (decoded raw domain vs. scaled/latent domain!).

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Integrity & Build Risk

* **Official Repository URL:** `https://github.com/amazon-science/tabsyn`
* **Branch:** `main`
* **Exact Commit SHA (40-char):** `cb5ac0f74ec36ee88e7a974a393dfbef50d42da7`
* **Commit Date & Message:** `2024-06-20 17:35:33 -0700` — `Merge pull request #20 from hengruizhang98/main` (`21` total commits)
* **License:** **Apache License 2.0** (`LICENSE`, `NOTICE`, `README.md:265`)
* **AST Integrity Check:** `ast.parse` across **all `84` `.py` files** passed with **`0` syntax errors** (`84/84` clean).
* **Custom C++/CUDA Extensions:** **None (`0` `.c/.cpp/.cu/.pyx` files)** for TabSyn itself.
* **Dependencies & Environment Split (`README.md:63-107`, `requirements.txt`):**
  * Core TabSyn env: Python 3.10 + `torch==2.0.1` (`cu117` recommended) + `requirements.txt` (`numpy`, `pandas`, `scikit-learn`, `scipy`, `sdmetrics==0.11.1`, `xgboost`, `rdt`, `prdc`, `category_encoders`, `imbalanced-learn`, `xlrd`, `openpyxl`, `zero`, `peft==0.9.0`, `transformers`, etc. — mostly unpinned except `sdmetrics==0.11.1` and `peft==0.9.0`).
  * **Separate second env required for `eval_quality.py`:** `conda create -n synthcity python=3.10` + `pip install synthcity category_encoders` (`README.md:99-107`).
  * Optional heavy graph binaries (`dgl`, `torch_geometric`, `pyg_lib`, `torch_scatter`, `torch_sparse`) are required **only** for the `GOGGLE` baseline (not TabSyn).
  * **Hardware / Runtime:** Single GPU (paper: RTX 4090 24 GB; TabSyn total params `~10.6M–10.9M`, `batch_size=4096`, Adult train `~40 min` total, sample `~1.8s`). Note hardcoded CUDA defaults in `tabsyn/diffusion_utils.py:22` (`device='cuda:0'`), `impute.py:182` (`device='cuda'`), and `eval/mle/mle.py:74,116,142` (`tree_method='gpu_hist'`).
* **Missing Baselines:** `baselines/` contains `codi`, `goggle`, `great`, `smote`, `stasy`, `tabddpm` — **`CTGAN` and `TVAE` are omitted** (only legacy CLI args for CTGAN remain in `utils.py:39-81`).

### 2.2 Data Acquisition, Preprocessing, Scaler Fit Scope & Splits

* **Acquisition (`download_dataset.py:11-44`):** Direct automated UCI static ZIP download for all 6 datasets (`adult`, `default`, `magic`, `shoppers`, `beijing`, `news`).
* **Dataset Construction (`process_dataset.py` + `data/Info/*.json`):**
  * **`Adult`:** Uses official `adult.data` (`32,561`) as train and `adult.test` (`16,281`, stripping header line & trailing periods, `L185-195`) as test.
  * **`Default`:** Reads `default of credit card clients.xls` (`sheet_name='Data', header=1`), drops `'ID'` (`L163-164`).
  * **`Beijing`:** Drops column 0 (`No`) and calls **`data_df.dropna()` (`L34`)**, silently removing `2,067` rows with missing `pm2.5` (`43,824 → 41,757` rows; `37,581` train / `4,176` test!).
  * **`Magic`:** `data/Info/magic.json:4` sets `"header": "infer"` on headerless `magic04.data`, so `pd.read_csv(..., header='infer')` (`L160`) **consumes row 0 as the header**, reducing `19,020 → 19,019` rows!
  * **`News`:** Drops `'url'` (`L43`), then collapses `columns[12:18]` (6 `data_channel_is_*` flags) via `.argmax(axis=1)` into `data_channel` (mapping all-zero rows to channel `0`!) and collapses `columns[30:38]` (7 `weekday_is_*` + **`is_weekend`**!) via `.argmax(axis=1)` into `weekday` (`L47-58`).
  * **Split Construction (`process_dataset.py:114-145, 198-204`):** Produces **ONLY a `90% train / 10% test` split** (`num_train = int(num_data * 0.9)`), shuffled with `np.random.seed(seed)` starting at `seed = 1234` and incrementing `seed += 1` until `train_df` contains every unique category present in `data_df`. **No dedicated validation split file is created** (`real.csv` = 90% train; `test.csv` = 10% test).
* **Mixed-Type Preprocessing & Scaler Fit Scope (`utils_train.py:24-67`, `src/data.py:175-355`):**
  * Target column `y` is **prepended at index 0** of `X_cat` (classification) or `X_num` (regression) via `concat_y_to_X` (`utils_train.py:83-86, 109, 124`).
  * **Leak-free scaler fit (`src/data.py`):**
    * Numerical NaNs imputed using **`np.nanmean(X_num['train'], axis=0)`** (`L199`).
    * Numerical scaling: **`QuantileTransformer(output_distribution='normal', n_quantiles=max(min(N_train//30, 1000), 10), subsample=1e9, random_state=0)`** fit **strictly on `X['train']`** (`L214-240`).
    * Categorical encoding for TabSyn VAE: **`cat_encoding=None`** (`utils_train.py:24, 32`) $\implies$ **`OrdinalEncoder`** (NOT `OneHotEncoder`!) fit **strictly on `X['train']`** (`src/data.py:290-309`), mapping unseen test categories to `max_val + 1`.

### 2.3 Mixed-Type VAE Codec & Latent EDM Diffusion Implementation

* **VAE Codec (`tabsyn/vae/model.py`, `tabsyn/vae/main.py`):**
  * `Tokenizer` (`model.py:11-66`): Prepends a **`[CLS]` token** (`self.weight` shape `(d_numerical + 1, 4)`), uses `nn.Embedding(sum(categories), 4)` with `category_offsets` (not explicit one-hot matmul), adds per-column bias (`d_token=4`). Total sequence length = **`M + 1`** tokens.
  * `Transformer` (`model.py:156-245`): `num_layers=2`, `n_head=1`, `factor=32` (`d_hidden=128`, ReLU), **`prenormalization=True`** (FT-Transformer pre-norm, omitting `norm0` on layer 0), with unused `self.head` and `self.last_normalization`. Separate `encoder_mu` and `encoder_logvar` Transformers (`L280-281`).
  * `VAE.forward` (`L293-305`): Computes `mu_z, logvar_z` over all `M+1` tokens (including `[CLS]`, which enters KL loss!), then strips `[CLS]` via `z[:, 1:]` before `decoder` (`L303`).
  * `Reconstructor` (`L307-335`): Dot product `torch.mul(h_num, self.weight).sum(-1)` (**no numerical bias** $\hat{b}_i^{\text{num}}$!) + per-category `nn.Linear(4, C_i)` logits; argmax decoding in `latent_utils.py:96`.
  * **Loss & Training (`vae/main.py:21-52, 114-213`):** Adam (`lr=1e-3, wd=0`), `batch_size=4096`, `num_epochs=4000`, `ReduceLROnPlateau(factor=0.95, patience=10)`. Training loss = `mse_loss + ce_loss + beta * loss_kld` (`L146`; `mse_loss` = mean over num cols, `ce_loss` = mean over cat cols, `loss_kld` = `-0.5 * mean(1 + logvar - mu^2 - exp(logvar))`).
  * **Critical Bugs in `vae/main.py`:**
    1. **Test-set validation leakage (`L166-187`):** Evaluates directly on **`X_test_num, X_test_cat`** to step LR scheduler, decay `beta` (`patience==10`, `beta *= lambd`), and save `model.pt`!
    2. **Zeroed numerical validation loss (`L169`):** `val_loss = val_mse_loss.item() * 0 + val_ce_loss.item()` — numerical reconstruction MSE is multiplied by **`0`**!
    3. **Final-epoch weights exported, not best checkpoint (`L198-211`):** Copies in-memory epoch-4000 `model` into `pre_encoder`/`pre_decoder` and saves `train_z.npy = pre_encoder(X_train)` without reloading `model_save_path`!
  * **Exact Parameter Count (verified via Python):** VAE has only **`8,500` params on Adult** and **`8,142` params on News** (`~8.5K` total!).
* **Latent EDM Diffusion (`tabsyn/model.py`, `tabsyn/diffusion_utils.py`, `tabsyn/latent_utils.py`, `tabsyn/main.py`, `tabsyn/sample.py`):**
  * **Latent Preparation (`latent_utils.py:22-26`, `tabsyn/main.py:29-31`):** Strips `[CLS]` (`train_z[:, 1:, :]`), flattens to `(B, Md)`, centers by per-dim mean and divides by hardcoded **`2`**: `train_z = (train_z - mean) / 2` (computes `std` on `L29` and discards it!). Sampling reverses via `x_next = x_next * 2 + mean` (`sample.py:40`).
  * **Backbone (`model.py:97-127`):** `MLPDiffusion(in_dim, dim_t=1024)` (`10,616,892` params on Adult, `10,887,360` on News): `PositionalEmbedding(1024)` $\to$ flip sin/cos $\to$ 2-layer SiLU `time_embed` MLP (`1024→1024→1024`) added to `proj(x)`, then `1024→2048→2048→1024→in_dim` with SiLU.
  * **EDM Objective (`model.py:130-180`, `diffusion_utils.py:142-166`):** Full Karras et al. (2022) `Precond` (`sigma_data=0.5`, `c_skip, c_out, c_in, c_noise = log(sigma)/4`) + `EDMLoss` (`P_mean=-1.2, P_std=1.2`, log-normal $\sigma$, weighted $x_0$-prediction `weight * (D_yn - y)^2`). Trained with Adam (`lr=1e-3`, `batch_size=4096`, up to `10,001` epochs, `ReduceLROnPlateau(factor=0.9, patience=20)`, early stopping `patience=500` on training loss).
  * **Sampling (`diffusion_utils.py:14-61`, `sample.py:17, 39`):** Karras polynomial grid (`SIGMA_MIN=0.002, SIGMA_MAX=80, rho=7`), stochastic churn **`S_churn=1, S_noise=1`**, **2nd-order Heun** correction. **`sample.py:39` ignores `args.steps`** and calls `sample(model.denoise_fn_D, num_samples, sample_dim)` with default **`num_steps=50` $\implies$ `99 NFEs`** and hardcoded `device='cuda:0'`!
  * **Decoded Output (`sample.py:43-51`, `latent_utils.py:70-146`):** Decodes latent $\to$ `argmax` categories $\to$ `num_inverse` (`QuantileTransformer.inverse_transform`) & `cat_inverse` (`OrdinalEncoder.inverse_transform`) $\to$ restores column order and saves **decoded physical/observation-domain CSV** (`synthetic/{dataname}/{model}.csv`).

### 2.4 Forensic Audit of the Canonical Evaluation Suite (`eval/*`, `impute.py`, `eval_impute.py`)

**Crucial Finding (Observation-Domain Scoring & Reference Split):** **ALL five evaluation scripts read decoded observation-space CSVs** (`synthetic/{dataname}/{model}.csv`), NOT latent or quantile-scaled arrays — however, they differ critically on **reference split (`real.csv` = 90% train vs. `test.csv` = 10% holdout)** and internal post-encoding!

| Script | Metric(s) | Real Reference Split | Feature Domain / Encoding Inside Evaluator | Key Code Findings & Bugs |
| :--- | :--- | :--- | :--- | :--- |
| `eval/eval_density.py` | Shape (KST/TVD), Trend (Pearson/Contingency), Coverage | **`real.csv` (90% TRAIN)** (`L72`) | Decoded raw CSV passed to `sdmetrics==0.11.1` `QualityReport()` & `DiagnosticReport()` | Outputs similarity `Score ∈ [0,1]` (`L104-109`), NOT `% Error = 100*(1-Score)`. Single draw only (no 20-draw loop). |
| `eval/eval_detection.py` | C2ST (`LogisticDetection ↑`) | **`real.csv` (90% TRAIN)** (`L73`) | Decoded raw CSV passed to `sdmetrics.single_table.LogisticDetection.compute` (`L98-102`) | Missing `--path` CLI arg despite `README.md:230`; unused mkdir `eval/density/...` (`L84`). |
| `eval/eval_quality.py` | $\alpha$-Precision, $\beta$-Recall (`↑`) | **`real.csv` (90% TRAIN)** (`L35`) | **Unscaled raw numericals** concatenated with `OneHotEncoder()` categoricals (`L113-125`) $\to$ `synthcity` `AlphaPrecision()` (`*_naive`, `L139-149`) | Requires separate `synthcity` env; contains leftover `'faults'` branch (`L93`) and ad-hoc clipping hacks for `codi`/`great` (`L76-106`); `OneHotEncoder()` lacks `handle_unknown='ignore'`. |
| `eval/eval_mle.py` + `eval/mle/mle.py` | MLE (`XGBClassifier` AUC `↑`, `XGBRegressor` RMSE `↓`) | Train on `syn.csv`, **Test on `test.csv` (10% holdout)** (`eval_mle.py:36`) | Decoded CSV $\to$ `feat_transform` (`mle.py:157-214`) $\to$ single unseeded `8:1` train/val split (`L225-230`) $\to$ 36-config XGBoost grid (`gpu_hist`) | **3 major bugs:** (1) `cmin`/`cmax` scalar reuse across numerical cols (`L189-199`); (2) regression uses `np.log(np.clip(y,1,20000))` (`L655-656`), NOT standardization; (3) **`y_valid` is NOT log-transformed** (`L669-675`), validating log predictions against raw `y_valid`! Also swapped `min_child_weight`/`max_depth` vs App. E.4, and 1 split (no 20-trial loop). |
| `eval/eval_dcr.py` | DCR (`P(d_train < d_test)`) | Both `real.csv` (**90%**) & `test.csv` (**10%**) (`L34-35`) | **L1 (Manhattan) distance** (`L118-119`) on range-normalized numericals (`x / (max_train - min_train)`) + `OneHotEncoder` categoricals (`L61-95`) | Confirms Fig. 10's exact `0, 2, 4` periodic peaks! **No 50:50 split script** (default 90/10 biases ideal DCR to `0.90`, not `0.50`!). Dead line `L110` uses stale `i`; `OneHotEncoder()` lacks `handle_unknown='ignore'`. |
| `impute.py` + `eval_impute.py` | Zero-shot target imputation (Table 12) | `test.csv` (`eval_impute.py:22`) | 50 trials × 50 EDM steps × `N=20` RePaint resamples (`impute.py:99,177-215`) | **3 catastrophic bugs:** (1) `impute.py:68` crashes on undefined `args.epoch`; (2) `impute.py:112,168` checks `'bin_class'` instead of `'binclass'`, **failing to mask binary target & leaking true `y_test` into VAE**; (3) `eval_impute.py:35` wrong path (`impute/{i}.csv`), no regression code, and **`L44` uses `average='micro'` ROC-AUC on 2-col one-hot binary targets**, inflating imbalanced AUC by `+4–10+` pts! |

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| # | Area | Stage 1 (Paper Claim) | Stage 2 (Official Repo Reality + `file:line`) | Impact / Severity |
| :-: | :--- | :--- | :--- | :--- |
| **D1** | **Imputation target masking & AUC metric (Table 12)** | Unconditional TabSyn masks target column (mean/uniform), runs Alg. 4, and beats Real XGBoost on 4/6 datasets (`+10.2` AUC on Default, `+4.0` on Shoppers, `-39%` RMSE on Beijing). | (1) `impute.py:112,168` checks `task_type == 'bin_class'` vs JSON `'binclass'` $\implies$ **never masks binary target**, leaking true `y_test` into VAE & keeping target unmasked in `x_known`; (2) `impute.py:68` crashes (`args.epoch` undefined); (3) `eval_impute.py:44` computes **`roc_auc_score(real_y, syn_y, average='micro')`** on 2-col one-hot matrix (massively inflating imbalanced binary AUC vs `mle.py:606` default `'macro'`); (4) `eval_impute.py:35` wrong path `impute/{i}.csv` & no regression RMSE code. | **CRITICAL** (Invalidates Table 12; `BLACK_BOX_AVOID`) |
| **D2** | **VAE test-set leakage, `val_mse*0`, & last-epoch export** | App. E.1 defines a 3-way `8:1:1` train/val/test split; Sec. 3.2/Alg. 1 schedules $\beta$ on epoch-wise reconstruction loss $\ell_{\text{recon}}$. | `process_dataset.py:198-203` creates **only 90/10 train/test** (no val split). `tabsyn/vae/main.py:166-187` validates on **held-out `X_test`**, computes **`val_loss = val_mse_loss * 0 + val_ce_loss`** (`L169`, ignoring numerical MSE!), and `L198-211` exports the **epoch-4000 weights** rather than best `model.pt`. | **HIGH** (Test-set leakage into LR/$\beta$ schedules + ignored num MSE) |
| **D3** | **Diffusion objective, EDM preconditioning & latent `/2` scaling** | Sec. 3.3 Eq. (6) claims unweighted noise-prediction MSE $\|\bm{\epsilon}_\theta(\mathbf{z}_t,t)-\bm{\varepsilon}\|_2^2$ directly on raw flattened $\bm{\mu}$. | `tabsyn/model.py:130-180` & `diffusion_utils.py:142-166` implement full **Karras EDM** (`Precond` $c_{\text{skip}},c_{\text{out}},c_{\text{in}},c_{\text{noise}}$, `sigma_data=0.5`, log-normal $\sigma \sim e^{\mathcal{N}(-1.2,1.2^2)}$, weighted $x_0$-loss). `tabsyn/main.py:31` & `sample.py:40` secretly rescale latents via **`(train_z - mean) / 2`** (ignoring `std`). | **HIGH** (Essential for reproducing quality; omitted from paper) |
| **D4** | **Sampler order, stochasticity & default NFEs (`99` vs `<20`)** | Sec. 1/3.3/4.4 & Prop. 1 claim deterministic 1st-order Euler / linear schedule converging in `< 20` NFEs. | `tabsyn/diffusion_utils.py:14-61` uses **2nd-order stochastic Heun** (`S_churn=1`, $\rho=7$, $\sigma \in [0.002, 80]$) with default **`num_steps=50` = `99 NFEs`**. `tabsyn/sample.py:39` reads `args.steps` (`L17`) but **never passes it** (nor `device`), hardcoding `99 NFEs` and `'cuda:0'`. | **HIGH** (`5×` NFE mismatch in released script; CPU/multi-GPU crash) |
| **D5** | **MLE evaluator (`feat_transform`, regression log-clip, unlogged `y_valid`, swapped grid)** | Table 3 fn. 1 claims standardized regression targets; App. E.4 claims 20 random `8:1` trials, `min_child_weight:[5,10,20]`, `max_depth:[1,10]`. | `eval/mle/mle.py`: (1) **`L655-656` uses `np.log(np.clip(y, 1, 20000))`** (not standardization); (2) **`y_valid` is never log-transformed** (`L669-675`), corrupting regression HPO; (3) **`L189-199` reuses scalar `cmin`/`cmax` from numerical col 0 across all subsequent numerical cols**; (4) `L69-70,137-138` swaps grid to `min_child_weight:[1,10]`, `max_depth:[5,10,20]` with `gpu_hist`; (5) single unseeded run (no 20-trial loop). | **HIGH** (Corrupts regression HPO & feature scaling; non-comparable unless using exact buggy script) |
| **D6** | **Dataset row counts & feature transforms (`Beijing`, `Magic`, `News`, `Faults`)** | Table 6 lists Beijing=`43,824`, Magic=`19,019`, News=`46 Num + 2 Cat`; Sec. 4.1 mentions `"Faults"`. | (1) `process_dataset.py:34` drops `2,067` NaN rows on Beijing $\implies$ **`41,757` rows** (not `43,824`); (2) `magic.json:4` `"header":"infer"` eats row 0 of headerless `magic04.data` (`19,020 → 19,019`); (3) `process_dataset.py:47-58` collapses 6 `data_channel` flags (all-zero $\to$ `0`) and 8 `weekday`+`is_weekend` flags via `argmax`; (4) `'faults'` confirmed as dead leftover in `eval_quality.py:93`. | **MEDIUM** (Row count & schema drift vs UCI raw) |
| **D7** | **VAE architecture details (`[CLS]`, pre-norm, no num bias, `OrdinalEncoder`, Shoppers $\beta_{\max}$)** | Sec. 3.2/App. D.1/G.1 claim `OneHotEncoder`, $M$ tokens, post-norm Transformer, numerical bias $\hat{b}_i^{\text{num}}$, and $\beta_{\max}=0.001$ on Shoppers. | `src/data.py:290-309` uses `OrdinalEncoder`; `vae/model.py:27-66,169,303,315-335` prepends a `[CLS]` token ($M+1$ tokens in encoder & KL, stripped before decoder/diffusion), uses **pre-norm** Transformer (`prenormalization=True`), omits numerical detokenizer bias; `utils.py:140` hardcodes `--max_beta 1e-2` globally (no Shoppers auto-override). | **MEDIUM** (Architecture & config drift) |
| **D8** | **DCR 50:50 split & evaluation reference splits** | App. F.6 claims `50:50` split for `50%` ideal DCR; paper omits reference split for Shape/Trend/C2ST/Quality and omits 20-draw script. | `eval_dcr.py:34-35` loads `90%` `real.csv` vs `10%` `test.csv` (no 50:50 split script; ideal score becomes `~90%`, acknowledged in `README.md:225`) + dead line `L110`; `eval_density.py`, `eval_detection.py`, `eval_quality.py` all score against **`real.csv` (90% train)** rather than `test.csv`; `eval_quality.py` concatenates **unscaled** raw numericals with one-hot categoricals; no 20-draw driver or global seed anywhere in `tabsyn/` or `eval/`. | **MEDIUM** (Evaluation protocol & reproducibility gap) |
| **D9** | **Missing baselines & paper table errors** | Paper compares 7 generative baselines (incl. CTGAN, TVAE) and claims TabSyn beats all baselines on all datasets in Table 9. | `baselines/` omits `CTGAN` and `TVAE`; Stage 1 arithmetic verified Table 9 bolding error (`CTGAN` `96.96` > `TabSyn` `96.80` on News) and miscomputed averages in Tables 2, 9, 10 (`GReaT` `44.24` vs `40.52`, `CoDi` `87.03` vs `87.53`, `TabSyn` `98.67` vs `98.77`, `GReaT` `43.34` vs `42.86`). | **LOW–MEDIUM** (Reporting hygiene & baseline completeness) |

---

## Stage 4: Static-vs-Temporal Boundary & DISB Adaptation Decision

### 4.1 Category E Boundary Positioning vs. DISB (Direct–Inverse Schrödinger Bridge)

TabSyn is the **canonical static single-table latent-diffusion reference** (`W = 1`, i.i.d. rows) and defines the evaluation vocabulary inherited by sequential/relational successors (`ClavaDDPM`, `RelDiff`, `TabDiff`). Comparing TabSyn directly against **DISB** delineates the exact methodological boundary between static tabular synthesis and ordered mixed-type temporal synthesis:

1. **Mixed-Type Latent Codec (TabSyn) vs. Native Spatiotemporal Bridge (DISB):**
   * *TabSyn's contribution:* Unifies numerical (`QuantileTransformer(normal)`) and categorical (`OrdinalEncoder` + `nn.Embedding`) columns via a lightweight (`~8.5K`-param) FT-Transformer $\beta$-VAE with adaptive $\beta$-annealing, mapping heterogeneous rows into a smooth $Md$-dim continuous vector where a single EDM score model jointly captures mixed-type cross-column correlations (outperforming separate continuous/multinomial diffusion processes like TabDDPM/CoDi on categorical and mixed pairs).
   * *Why TabSyn's codec cannot directly serve DISB's temporal benchmarks:*
     1. **Zero temporal axis (`W = 1`):** Flattening `(M, d)` tokens into a 1D vector $\mathbb{R}^{Md}$ for a 10.6M-param MLP assumes fixed-schema static rows with no time dimension, no temporal autocorrelation, no autocorrelation/lag structure, no calendar/roster design `D`, and no static-vs-dynamic `(p, q)` decomposition (`W × (p + q)`). Even on `Beijing` PM2.5 (5 years of hourly measurements), TabSyn shuffles rows i.i.d., erasing temporal dynamics completely.
     2. **Two-stage reconstruction floor & irreversible argmax decoding:** Any VAE compression error (exacerbated if `val_mse * 0` ignores numerical fidelity) is permanent, and categorical argmax decoding (`latent_utils.py:96`) collapses probabilistic uncertainty. Moreover, flattening `W × M × d` for multi-step panels (`W ∈ {24..365}`, `M ∈ {10..370}`) would explode MLP width (`10^4–10^5` dims), whereas DISB operates directly on structured axial panels (`WindowAxial`) with active masking `m`.
     3. **No paired/conditional direct–inverse transport:** TabSyn is strictly unconditional (`p(z_T) = N(0, σ_max^2 I) → p(z_0)`). Bolting on zero-shot RePaint inpainting (`impute.py`) fails structurally because the frozen Transformer VAE encoder already mixes masked-column placeholders into *every* observed token via self-attention before latent masking — unlike DISB's exact conditioning / direct–inverse bridge and frozen-network SMC (Algorithm 11).

2. **Canonical TabSyn Evaluation Suite — What Transfers (and What Must NOT Be Copied) to Paper 4 / DISB:**
   * *Transfers cleanly:* (a) **Always scoring in decoded physical/observation space** (`synthetic/*.csv`, never latent/quantile space), matching DISB's physical-bank evaluation contract; (b) **balanced `50:50` train/holdout sizing** when interpreting nearest-neighbor DCR privacy ratios (`50%` null); (c) pairing marginal Shape + pairwise Trend with downstream utility (MLE) and discriminative C2ST so failures on minority columns cannot hide behind high MLE.
   * *Must NOT be inherited from TabSyn's codebase:* (a) **Comparing Shape/Trend/C2ST/$\alpha$-Precision/$\beta$-Recall against `real_train` (90%) instead of a held-out test/reference contract** without disclosure; (b) **TabSyn's `eval/mle/mle.py` bugs** (`cmin`/`cmax` scalar leak across columns, undocumented `log(clip)` target transform, and unlogged `y_valid`); (c) **concatenating unscaled numericals with 0/1 one-hot categoricals** for Euclidean kNN metrics (`eval_quality.py:120-125`); (d) **`average='micro'` ROC-AUC on 2-column one-hot binary targets** (`eval_impute.py:44`), which massively inflates imbalanced binary classification scores; (e) **random i.i.d. row splitting of time series** (`Beijing` PM2.5).

### 4.2 Explicit Adaptation Decisions (per `AGENT_INSTRUCTIONS.md` Stage 4)

1. **Does DISB need TabSyn's exact splits for a fair head-to-head comparison?**
   * **No.** Per Category E scope, TabSyn is a **static single-table boundary reference only** with **`0` overlap with temporal pipelines `P01`–`P07`**. In particular, TabSyn's `Beijing` PM2.5 task (`41,757` single-row i.i.d. shuffled 90/10 split from UCI ID 381) is fundamentally incompatible with `P05` (Beijing Air Quality 12-station, `W=96` station-month holdout temporal benchmark).
2. **Do TabSyn's original split & preprocessing contain methodological flaws?**
   * **Yes (multiple):** (a) VAE test-set leakage (`vae/main.py:166-187`) + zeroed numerical validation MSE (`L169`); (b) i.i.d. random split on chronological `Beijing` PM2.5 + silent `2,067`-row `dropna()`; (c) `Magic` header-eating row drop (`19,020 → 19,019`); (d) `News` `argmax` collapsing missing `data_channel` rows into category `0` and merging `is_weekend` into `weekday`; (e) `eval/mle/mle.py` `cmin`/`cmax` reuse & unlogged `y_valid`; (f) `eval_dcr.py` running on `90:10` instead of `50:50`; (g) `impute.py` `'bin_class'` target-leakage bug & `eval_impute.py` `micro`-AUC inflation. Any static tabular follow-up citing TabSyn must guard against all seven.
3. **Exact DISB Packing Contract:**
   * **`N/A` (Category E static boundary reference — not scheduled for temporal DISB execution; `0` overlap with `P01`–`P07`).**

---

## Stage 5: Reproducibility Verdict (Per Experiment)

* **Shared-Pipeline Overlap with Temporal `P01`–`P07`:** **`0` overlapping pipelines** (Category E static single-table boundary reference only; not packaged into `paper4_repro_bench/pipelines/`).

| Experiment (`Dataset`, `Task`) | Tables / Figs | Verdict | Exact Forensic Evidence & Required Fixes |
| :--- | :--- | :--- | :--- |
| **TabSyn Unconditional Synthesis & Core Quality Suite** (`Adult`, `Default`, `Shoppers`, `Magic`, `Beijing`, `News` × Shape, Trend, MLE, C2ST, $\alpha$-Precision, $\beta$-Recall) | Tables 1–5, 8–11; Figs. 1, 3–6, 9 | **`ALMOST_SURELY_REPRODUCIBLE`** | Official Apache-2.0 repo (`cb5ac0f74ec36ee88e7a974a393dfbef50d42da7`), `84/84` AST-clean `.py` files, `0` C++/CUDA extensions, live UCI URLs (`download_dataset.py`), complete VAE + EDM training/sampling and all 5 eval scripts exist (~40 min train / ~2s sample on 1 GPU). Not `FULLY` due to required small documented fixes: (1) pass `num_steps=steps, device=device` in `tabsyn/sample.py:39` (defaults to `99 NFEs` & `'cuda:0'`); (2) pass `--max_beta 0.001` manually on `Shoppers`; (3) wrap 20-draw/trial aggregation & seeds externally; (4) separate `synthcity` env for `eval_quality.py`, add `--path` to `eval_detection.py`, and document/fix `eval/mle/mle.py` (`gpu_hist`, `cmin`/`cmax`, `y_valid` log); (5) note `Beijing` `41,757` (`dropna()`) vs `43,824`, `Magic` `19,019` header-eaten, VAE test-set leakage (`vae/main.py:166-169`), and omitted `CTGAN`/`TVAE` baseline code. |
| **TabSyn Privacy / DCR Evaluation** (`Default`, `Shoppers` — 50:50 train/holdout split) | Table 13; Fig. 10 | **`ALMOST_SURELY_REPRODUCIBLE`** | `eval/eval_dcr.py` implements exact L1 range-normalized num + one-hot cat DCR, but requires 3 minor fixes: change `process_dataset.py:200` from `0.9` to `0.5` for 50:50 split (default 90:10 shifts null DCR to ~90%), delete dead line `eval_dcr.py:110`, and add `handle_unknown='ignore'` to `OneHotEncoder()`. |
| **TabSyn Zero-Shot Target-Column Imputation** (`Adult`, `Default`, `Shoppers`, `Magic`, `Beijing`, `News` vs. Real XGBoost) | Table 12; Alg. 4 | **`BLACK_BOX_AVOID`** | Unresolvable crashing and validity-destroying contradictions in released code: (1) `impute.py:68` crashes immediately (`AttributeError: args.epoch`); (2) `impute.py:112,168` checks `'bin_class'` instead of `'binclass'`, silently **failing to mask the target column and leaking ground-truth `y_test` into the VAE** (and `mask_idx += d_numerical` is a `TypeError` bug); (3) `eval_impute.py:35` reads wrong path `impute/{i}.csv`, has no regression RMSE code for Beijing/News, and `L44` uses `roc_auc_score(..., average='micro')` on 2-col one-hot binary labels — artificially inflating imbalanced binary AUC (`+4` to `+10.2` pts) relative to Table 3's macro/binary XGBoost AUC. |

