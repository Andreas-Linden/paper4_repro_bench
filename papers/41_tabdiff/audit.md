# Paper Audit: TabDiff (`41_tabdiff`)

* **Paper ID:** `41_tabdiff` (Category E — Static Mixed-Type Tabular Boundary Reference, Roster #41)
* **Title:** *TabDiff: a Mixed-type Diffusion Model for Tabular Data Generation*
* **arXiv Version Audited:** `arXiv:2410.20626v3` (`cs.LG`; v1: `2024-10-27`, v3: `2025-02-16`; ICLR 2025)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repo `https://github.com/MinkaiXu/TabDiff` (`main`, commit `5ecdb3356261aea72716cc9a779f31d7ad083bf4`, 2025-06-02, MIT License).
* **Category E Scope:** Concise boundary reference audit focused on TabDiff's **mixed-type codec** (continuous VE + masked discrete diffusion, learnable per-feature noise schedules, stochastic restart sampler, mixed-type CFG), **evaluation metrics** (Shape, Trend, MLE, C2ST, $\alpha$-Precision, $\beta$-Recall, DCR, Imputation), and **static-vs-temporal boundary positioning vs. DISB** — NOT scheduled for temporal reproduction.

---

## Stage 1: Paper-Only Extraction (Pre-GitHub)

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved in [`citation.bib`](citation.bib) (key: `shi2025tabdiff`).
* **Authors & Affiliations:** Juntong Shi$^2$ (`USC`), Minkai Xu$^1$ (`Stanford University`, corresponding: `minkai@cs.stanford.edu`), Harper Hua$^1$ (`Stanford`), Hengrui Zhang$^3$ (`UIC`) — all four marked equal contribution ($^\dagger$) — Stefano Ermon$^1$ (`Stanford`), Jure Leskovec$^1$ (`Stanford`).
* **Venue & arXiv Provenance:**
  * Compiled PDF (`2410.20626v3.pdf`, 23 pages) carries header **`Published as a conference paper at ICLR 2025`** (`\iclrfinalcopy` in `main.tex` L163) and margin stamp **`arXiv:2410.20626v3 [cs.LG] 16 Feb 2025`**.
  * `arxiv_meta.xml`: primary category `cs.LG`, `<published>2024-10-27T22:58:47Z</published>`, `<updated>2025-02-16T06:46:06Z</updated>`, `<arxiv:journal_ref>ICLR 2025</arxiv:journal_ref>`.
* **Paper-Claimed URLs (Unverified in Stage 1):**
  * Official repository (Abstract, p. 1, `main.tex` L172): `https://github.com/MinkaiXu/TabDiff`.
  * Datasets (App. A.1, p. 14): Generic UCI portal `https://archive.ics.uci.edu/datasets` (no per-dataset URLs or checksums).
  * Metrics/Preprocessing docs: SDMetrics (`https://docs.sdv.dev/sdmetrics`) and scikit-learn `QuantileTransformer`.

---

### 1.2 Mixed-Type Codec, Diffusion Schedules, Sampler & Architecture

* **Transported Object & Data-Space Representation (Section 2.1, App. D):**
  * Strictly **static i.i.d. single-row tabular vectors** $\rvx = [\rvx^{\num}, \rvx^{\cat}]$ with $M_{\num}$ numerical columns ($\rvx^{\num} \in \mathbb{R}^{M_{\num}}$) and $M_{\cat}$ categorical columns.
  * **Numerical codec:** Missing entries imputed by column mean; transformed via scikit-learn `QuantileTransformer` before diffusion and mapped back via inverse transform at sampling (App. D, p. 18).
  * **Categorical codec:** Missing entries treated as a dedicated category; each column $j$ with $C_j$ categories is one-hot encoded into $\{0, 1\}^{C_j + 1}$ with the $(C_j+1)$-th state reserved for the absorbing `[MASK]` token $\rvm$ (Section 2.1, p. 3).
  * **No VAE / latent encoder:** Operates directly in the quantile-normalized + one-hot+`[MASK]` data space (unlike TabSyn's VAE latent space or CDTD's continuous-embedding Gaussian diffusion).
* **Joint Continuous-Time Mixed-Type Forward & Reverse Process (Section 2.2, Eqs. 1–8):**
  * Factorized forward perturbation $q(\rvx_t \mid \rvx_0) = q(\rvx_t^{\num} \mid \rvx_0^{\num}, \bm\sigma^{\num}(t)) \cdot q(\rvx_t^{\cat} \mid \rvx_0^{\cat}, \bm\sigma^{\cat}(t))$ driven by a **shared scalar time** $t \in [0, 1]$.
  * **Numerical channel (Variance-Exploding SDE / EDM ODE, Eqs. 3–5):** $\rvx_t^{\num} = \rvx_0^{\num} + \bm\sigma^{\num}(t)\bm\epsilon$, $\bm\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$; reverse ODE $\mathrm{d}\rvx^{\num} = -[\frac{\mathrm{d}}{\mathrm{d}t}\bm\sigma^{\num}(t)]\bm\sigma^{\num}(t)\nabla_{\rvx}\log p_t(\rvx^{\num})\,\mathrm{d}t$; noise-prediction MSE loss $\mathcal{L}_{\num}(\theta, \rho) = \mathbb{E}[\|\vmu_\theta^{\num}(\rvx_t, t) - \bm\epsilon\|_2^2]$.
  * **Categorical channel (Continuous-Time Absorbing/Masked Diffusion, Eqs. 6–8):** $q(\rvx_t \mid \rvx_0) = \mathrm{Cat}(\rvx_t; \alpha_t \rvx_0 + (1-\alpha_t)\rvm)$ with $\alpha_t = \exp(-\bm\sigma^{\cat}(t))$, exact absorbing posterior $p_\theta(\rvx_s^{\cat} \mid \rvx_t^{\cat})$ (once unmasked, stays fixed under pure backward step), and continuous-time ELBO:
    $$\mathcal{L}_{\cat}(\theta, k) = \mathbb{E}_q \int_0^1 \frac{\alpha'_t}{1-\alpha_t}\mathbf{1}_{\{\rvx_t = \rvm\}} \log \langle \vmu_\theta^{\cat}(\rvx_t, t), \rvx_0^{\cat} \rangle \,\mathrm{d}t.$$
* **Feature-Wise Learnable Noise Schedules (Section 2.3, Eqs. 9–10, App. C.1 Eq. 15):**
  * **Numerical power-mean schedule** ($\rho_i$ per numerical feature, fixed endpoints $\sigma_{\min}=0.002, \sigma_{\max}=80.0$; fixed ablation baseline $\rho_i \equiv 7$):
    $$\sigma_{\rho_i}^{\num}(t) = \left(\sigma_{\min}^{1/\rho_i} + t(\sigma_{\max}^{1/\rho_i} - \sigma_{\min}^{1/\rho_i})\right)^{\rho_i}.$$
  * **Categorical log-linear schedule** ($k_j$ per categorical feature; fixed ablation baseline $k_j \equiv 1$): Eq. (10) states $\alpha_{k_j}^{\cat}(t) = 1 - t^{k_j}$, bounded in App. C.1 via $\delta = 10^{-3}$ (see Anomaly #5 below for formula bug in Eq. 15).
  * Joint objective (Eq. 11): $\mathcal{L}_{\text{TabDiff}}(\theta, \rho, k) = \lambda_{\num}\mathcal{L}_{\num} + \lambda_{\cat}\mathcal{L}_{\cat}$ with $\lambda_{\cat}=1.0$ fixed and $\lambda_{\num}$ linearly decayed $1.0 \to 0.0$ across training (App. D, p. 18). All $M_{\num} + M_{\cat}$ schedule parameters $(\rho, k)$ are optimized jointly via standard backprop.
* **Mixed-Type Stochastic Sampler (Section 2.4, Algorithm 2):**
  * To overcome the irreversibility of standard masked diffusion (unmasked tokens cannot revise errors), every step $t \to t-1$ first perturbs forward from $t$ to $t^+ = t + \gamma_t t$ ($\gamma_t = 1/T$) on **both** channels (Gaussian noise $\sqrt{\sigma(t^+)^2 - \sigma(t)^2}\bm\epsilon$ for numerical; re-masking probability $1 - \alpha_{t^+}/\alpha_t$ for categorical), then takes a backward ODE step (with EDM 2nd-order Heun correction per App. F.1, giving **2 NFE/step**) for numerical features and absorbing posterior unmasking for categorical features. Default $T = 50$ steps (100 NFE total? Verify exact NFE in Stage 2).
* **Mixed-Type Classifier-Free Guidance for Imputation (Section 2.5, Eqs. 12–14, App. C.2):**
  * Treats observed columns $\rvy$ as fixed and denoises target column $\rvx$ by interpolating the full-table unconditional model $\vmu_\theta(\rvx_t, \rvy, t)$ with a small auxiliary unconditional model $\vmu_\theta(\rvx_t, t)$ trained solely on the target column (1-layer MLP instead of 5-layer MLP): linear interpolation for $\vmu^{\num}$ and log-probability interpolation $\log \tilde{\vmu}_\theta^{\cat} = (1+\omega)\log\vmu_\theta^{\cat}(\rvx_t,\rvy,t) - \omega\log\vmu_\theta^{\cat}(\rvx_t,t)$ with default $\omega = 0.6$.
* **Backbone, Hyperparameters & Hardware (App. D, p. 18):**
  * Column-wise linear projection to $d=4$ $\to$ 2-layer Transformer (+ positional encoding) $\to$ concatenate all columns $\to$ 5-layer time-conditioned MLP $\to$ 2nd Transformer $\to$ per-column output projections. Parameter count unspecified (claimed "comparable" to TabDDPM/TabSyn).
  * Optimizer: Adam; `8000` epochs; train batch size `4,096`; sample batch size `10,000`; lowest-training-loss checkpoint; Nvidia RTX A4000 (16 GB).
* **Length / Temporal Contract:** **Strictly fixed-width, single-row static table ($T_{\text{seq}} = 1$).** Zero temporal axis, zero variable-length masking, zero entity grouping, zero autocorrelation or cross-time conditioning. Even on `Beijing` (an hourly air-quality dataset!), rows are treated as exchangeable i.i.d. records with `month`/`day`/`hour` treated as unordered columns.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (14 Numbered Tables: 5 Main Body + 9 Appendix; Plus 1 Unused Source Table `tables/all.tex`)

All 14 compiled tables are extracted verbatim into RFC-4180 CSVs under `tables_paper/` and programmatically verified with Python `csv.reader`:

| Table # | CSV File | PDF Loc. | LaTeX Label | Data Rows | Contents |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 4.3, p. 8 | `tbl:exp-shape` | 10 | **Shape** error rates (%, $\downarrow$) across 7 datasets + Average + `Improv.` (9 methods; 20 sample draws). |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 4.3, p. 8 | `tbl:exp-trend` | 10 | **Trend** error rates (%, $\downarrow$) across 7 datasets + Average + `Improve.` (9 methods). |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 4.3, p. 9 | `tbl:exp-mle` | 10 | **MLE** (XGBoost AUC $\uparrow$ on 5 cls datasets; RMSE $\downarrow$ on Beijing & News) + `Average Gap` (%). |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | Sec. 4.3, p. 9 | `tbl:exp-impute` | 4 | **Missing Value Imputation** (target-column recovery): XGBoost, TabSyn, TabDiff+CFG ($\omega=0.0, 0.6$). |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | Sec. 4.4, p. 10 | `tbl:exp-ablt` | 5 | 2×2 **Ablation** (`Fix./Learn.` × `Det./Sto.`) vs. TabSyn on 7-dataset average Shape & Trend. |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | App. A.1, p. 14 | `tbl:exp-dataset` | 7 | **Dataset statistics** (`# Rows, # Num, # Cat, # Max Cat, # Train, # Validation, # Test, Task`). |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | App. E.1, p. 19 | `tbl:exp-alpha-precision` | 9 | **$\alpha$-Precision** ($\uparrow$) across 7 datasets + Average + Ranking. |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | App. E.1, p. 19 | `tbl:exp-beta-recall` | 9 | **$\beta$-Recall** ($\uparrow$) across 7 datasets + Average + Ranking. |
| **Table 9** | [`tables_paper/table_9.csv`](tables_paper/table_9.csv) | App. E.1, p. 20 | `tbl:exp-detection` | 10 | **Detection / C2ST** (SDMetrics Logistic Regression, $\uparrow$) across 7 datasets + Average + `Improv.`. |
| **Table 10** | [`tables_paper/table_10.csv`](tables_paper/table_10.csv) | App. E.2, p. 20 | `tbl:dcr` | 5 | **DCR privacy score** (closer to `50%` better) for 5 diffusion models on **6 datasets (Magic omitted)**. |
| **Table 11** | [`tables_paper/table_11.csv`](tables_paper/table_11.csv) | App. F.1, p. 21 | `tbl:exp-efficiency` | 3 | **Model Efficiency** on Adult (`Train.T` min, `Sample.T` sec, `NFE` per step: TabDDPM, TabSyn, TabDiff). |
| **Table 12** | [`tables_paper/table_12.csv`](tables_paper/table_12.csv) | App. F.2, p. 22 | `tbl:exp-sample_step` | 5 | **Sampling Steps Ablation** ($T \in \{5,10,25,50,100\}$) on Adult (TabSyn vs. TabDiff Shape & Trend). |
| **Table 13** | [`tables_paper/table_13.csv`](tables_paper/table_13.csv) | App. F.2, p. 22 | `tbl:exp-balanced_error` | 3 | **Column-wise Learning Bias** on Adult (Shape, Trend, Shape Std., Trend Std.: TabSyn, Fixed, Learn.). |
| **Table 14** | [`tables_paper/table_14.csv`](tables_paper/table_14.csv) | App. F.2, p. 23 | `tbl:consistency_across_different_training_runs` | 4 | **Multi-Run Consistency** across 10 random training runs on Adult, Default, Beijing (TabSyn vs. TabDiff). |

*Uncompiled LaTeX artifact:* `latex/tables/all.tex` (`\label{tbl:exp-all}`) is present in the arXiv source tarball but never `\input`-ed in `main.tex`; it summarizes 6 metrics across 7 datasets with slightly different numbers from the compiled tables (e.g., TabDiff MLE div `5.71` vs. compiled Table 3 `5.76`; GReaT Trend `40.52` vs. compiled Table 2 `44.24`; CoDi $\beta$-Recall missing SD `\pm`).

#### Compiled Figures (11 Figures; 0 Unused Figure Assets)

Full per-figure extraction and direct visual audit are saved in [`figures_paper.md`](figures_paper.md):
* **Main body (Figs. 1–4, pp. 2 & 10):** Architecture flowchart (**Fig. 1**), Adult training loss curves (**Fig. 2** — color legend inverted vs. prose!), 1D KDEs/histograms (**Fig. 3** — TabDDPM Beijing collapse contradicts Table 1!), pairwise correlation error heatmaps (**Fig. 4**).
* **Appendix (Figs. 5–11, pp. 17, 21–23):** Movie-table sampling schematic (**Fig. 5**), Adult validation convergence vs. epoch (**Fig. 6**), Adult step-count ablation (**Fig. 7**), Adult column-wise Shape bars (**Fig. 8**) and Trend heatmaps (**Fig. 9**), Diabetes TabDDPM loss spikes (**Fig. 10**) and 9-column boundary-spike KDE collapse (**Fig. 11**).

---

### 1.4 Claimed Experimental Pipeline, Evaluation Metrics & Split Motivation

#### Datasets & Split Topology (App. A.1 Table 6 & App. D, pp. 14 & 18)

* **Seven UCI Tabular Datasets:** `Adult` (48,842 rows, 6 num / 9 cat), `Default` (30,000, 14/11), `Shoppers` (12,330, 10/8), `Magic` (19,019, 10/1), `Beijing` (43,824, 7/5), `News` (39,644, 46/2), `Diabetes` (101,766, 9/27, max cat 716).
* **Split Topology Classification:** **Static i.i.d. Cross-Sectional Random Hold-Out (`IID_TABULAR_HOLDOUT`)** — with **three task-dependent split configurations**:
  1. **Fidelity (`Shape`, `Trend`, `α-Precision`, `β-Recall`, `C2ST`) — In-Sample `NO_HOLDOUT_POPULATION` on the `"real"` split:** App. D (`main.tex` L737) explicitly states *"For the unconditional generation task on which data fidelity and the imputation task, the models are trained on the 'real' set and evaluated on the 'real' set."* (Wait: `"real"` = Train+Val for the 6 TabSyn datasets, i.e., `32,561` for Adult, `90%` for Default/Shoppers/Magic/Beijing/News; for Diabetes, `"real"` = `60%` Train only, `61,059` rows!) Notice fidelity metrics evaluate synthetic draws **against the exact same training set ("real") the generator was trained on**, NOT the held-out test set!
  2. **MLE & Imputation (`Tables 3–4`) — Fixed Train / Val / Test split:** Generator trained on `"real"` (6 TabSyn datasets: `8:1` internal train:val split inside `"real"` for XGBoost tuning, evaluated on held-out `"test"`; Diabetes: `0.6 / 0.2 / 0.2`). Imputation evaluates target-column recovery on held-out `"test"` conditioned on remaining columns.
  3. **DCR Privacy (`Table 10`) — Separate `50% / 50%` equal holdout split:** Original dataset split equally into two halves (train vs. holdout) so an unmemorized generator yields expected DCR $\approx 50\%$.
* **Authors' Explicit Split Motivation:** Replicate **TabSyn's** (Zhang et al., ICLR 2024) exact splits on the first 6 datasets for direct baseline comparability (copying non-TabSyn baseline numbers verbatim from TabSyn on those 6 datasets, per Table 1 footnote 1), while adding `Diabetes` (`0.6/0.2/0.2`) to stress-test high-cardinality categorical synthesis (`# Max Cat = 716`, 27 categorical columns). Crucially, on `Beijing` (a single-station 2010–2014 hourly meteorological/PM2.5 time series), the TabSyn/TabDiff split is **purely row-level cross-sectional** with zero chronological or station-month holdout.

#### Eight Evaluation Metrics (App. A.2, pp. 14–16)

1. **Shape ($\downarrow$, %):** Column-wise marginal error via SDMetrics: KST ($\sup_x |F_r(x)-F_s(x)|$) for numerical columns and TVD ($\frac{1}{2}\sum_\omega |R(\omega)-S(\omega)|$) for categorical columns, reported as error rate `100 * (1 - SDMetrics_Score)` (lower is better).
2. **Trend ($\downarrow$, %):** Pairwise correlation error via SDMetrics: $\frac{1}{2}|\rho^R - \rho^S|$ (Pearson) for num–num pairs and 2D contingency TVD for cat–cat pairs (note: paper omits how num–cat pairs are binned/scored — verify in Stage 2!).
3. **$\alpha$-Precision ($\uparrow$, %)** and **$\beta$-Recall ($\uparrow$, %)** (Alaa et al., 2022 via SynthCity/GOGGLE protocol): Sample-level fidelity and coverage scores (unspecified embedding/preprocessing in paper — verify in Stage 2!).
4. **Detection / C2ST ($\uparrow$, `[0, 1]`):** SDMetrics `LogisticDetection` score distinguishing real vs. synthetic rows (higher = harder to distinguish).
5. **MLE ($\uparrow$ AUC / $\downarrow$ RMSE; `Average Gap` % $\downarrow$):** XGBoost Classifier/Regressor tuned on `8:1` split of synthetic training data (matching real training size), evaluated on real test set. `Average Gap` averages relative degradation vs. Real across datasets.
6. **Missing Value Imputation ($\uparrow$ AUC / $\downarrow$ RMSE):** Target column imputed by generative model on real test set conditioned on all feature columns, benchmarked against supervised XGBoost.
7. **DCR Privacy (target `50%`):** Probability that a synthetic row's nearest neighbor lies in the training half vs. an equal-sized holdout half (distance metric and feature scaling unspecified in paper — verify in Stage 2!).
* **Sampling / Seed Protocol:** Main tables average over **20 random synthetic draws from a single best-validated (lowest training loss) checkpoint** (Section 4.1 p. 7, App. D p. 18, App. F.2 p. 23) — NOT 20 independent training seeds! Only Table 14 tests 10 independent training seeds on 3 datasets.

---

### 1.5 Paper-Internal Anomalies & Red Flags (Pre-GitHub Forensic Log)

1. **CRITICAL — Table 4 (`Imputation`) `Avg. Improv.` divides 7-dataset sum by `4` instead of `7` (`1.75×` inflation):** Summing the 7 per-dataset relative improvements over XGBoost gives `19.95%` (TabSyn), `15.05%` (TabDiff $\omega=0$), and `22.41%` (TabDiff $\omega=0.6$). Dividing by **7** yields **`+2.85%`**, **`+2.15%`**, and **`+3.20%`**, whereas dividing by **4** yields **`4.99%`**, **`3.76%`**, and **`5.60%`** — matching all three published Table 4 entries and the main-text claim (`5.60%`, p. 9) to the second decimal place!
2. **Dataset-count contradiction (`7` vs. `8`):** Section 4.1 (p. 7, `main.tex` L438) states *"seven real-world tabular datasets"* then lists **eight** names (`Adult, Default, Shoppers, Magic, Faults, Beijing, News, and Diabetes`); `Faults` never appears anywhere else.
3. **Unreconciled `Improv.` & `Average` arithmetic across Tables 1, 2, 3, 7, 8, 9:**
   * **Table 1 (Shape):** Negative degradations on Default (`-22.8%`) and News (`-14.1%`) are clamped to `0.0% ↓` / `0% ↓`; Magic reports `14.29% ↓` instead of `22.77% ↓` (vs. TabDDPM `1.01`) or `24.27% ↓` (vs. TabSyn `1.03`); Diabetes reports `46.39% ↓` instead of `51.89% ↓` (vs. TabSyn `1.85`).
   * **Table 2 (Trend):** GReaT 5-dataset mean is **`40.52`** (correctly shown in unused `tables/all.tex`), NOT `44.24`; Diabetes `Improve.` reports `37.3% ↓` instead of `43.59% ↓` (`(3.90-2.20)/3.90`); Abstract claims `22.5%` while Section 4.2 & Table 2 state `22.6%` (`22.64%` exact).
   * **Table 3 (MLE):** `News^1` has a dangling footnote superscript `^1` with no footnote text; TabDDPM's `Average Gap = 11.95%` silently **excludes** News (`4.86` vs. `0.842`, which would make its 7-dataset gap **`78.41%`**); on Adult, `GReaT` (`.913`) beats `TabDiff` (`.912`), yet `TabDiff` is bolded in red as best!
   * **Tables 7 & 8 ($\alpha$-Precision / $\beta$-Recall):** TabDiff's true 7-dataset averages are **`98.17`** (reported `98.22`) and **`49.14`** (reported `49.40`); GReaT's $\beta$-Recall average is **`42.86`**, not `43.34` (copied from Beijing column); on Table 8 Magic, `TabDDPM` (`48.46`) is bolded despite `STaSy` (`53.97`) and `CoDi` (`50.56`) being higher!
   * **Table 9 (C2ST):** Every cell in the `Improv.` row prints a downward arrow `↓` even though C2ST is higher-is-better ($\uparrow$); negative changes on Default/Magic are clamped to `0.0% ↓`.
   * **Table 10 (DCR):** Completely omits **Magic** while App. E.2 claims *"across all datasets"*; bolds TabDiff on Adult (`50.10%`) and Default (`51.11%`) even though CoDi (`49.92%`, `|Δ|=0.08%`) and STaSy (`50.23%`, `|Δ|=0.23%`) are closer to `50%`.
4. **Inverted Figure 2 color legend & epoch-horizon mismatch (`4,000` vs. `8,000`):** Section 4.4 (p. 10) describes the *"learnable schedules (orange curves)"*, but in `loss.pdf` **orange = Fixed** and **blue = Learnable**. Both Figure 2 and Figure 6 run only to `4,000` epochs while App. D claims `8,000` epochs.
5. **Mathematical / algorithmic inconsistencies in text:**
   * Eq. (4) prose (p. 4): claims $\alpha_t$ is *"the probability for the real data $x_0$ to be masked"* — inverted ($\alpha_t$ is the probability to **remain unmasked**).
   * Eq. (15) (App. C.1, p. 16): $\sigma_{k_j}^{\cat}(t) = -\log(1 - ((1-\delta)t^{k_j} + \delta))$ evaluates to $-\log(0) = +\infty$ at $t=1$ (fails to bound $t$ in $[\delta, 1-\delta]$ as claimed; prose also says *"numerical"* instead of *"categorical"*).
   * Algorithm 2 (p. 5): initializes $\rvx_T^{\num} \sim \mathcal{N}(0, \mathbf{I})$ instead of $\mathcal{N}(0, \sigma_{\max}^2 \mathbf{I})$ for VE diffusion; sets $t^+ = t + \gamma_t t$ which exceeds $T$ at the first step $t=T$; shows a 1-NFE Euler step while App. F.1 claims 2-NFE EDM second-order Heun correction.
   * App. C.2 (p. 16): *"already unmasked (i.e., $x = m$)"* is inverted ($x \neq m$).
6. **Figure 3 vs. Table 1 contradiction & miscellaneous typos:** Figure 3 shows severe `TabDDPM` collapse on `Beijing: DEWP` and `Beijing: month`, conflicting with Table 1's low `1.30%` Beijing Shape error for `TabDDPM`. App. F.1 calls Adult's `32,561` real/train+val rows the `"test set"`. Table 6 writes Diabetes `# Validation` as `2,0353`; App. F L784 writes `"TabDDPM's efficiency"` instead of `"TabDiff's"`; App. D L750 writes `"GOOGLE"` instead of `"GOGGLE"`; Table 14 prints `"2.61."` and `"±0.6"`.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Layout & Static Checks

* **Repository URL:** `https://github.com/MinkaiXu/TabDiff` (OpenReview forum confirmed in `README.md:7`: `https://openreview.net/forum?id=swvURjrt8z`)
* **Branch:** `main`
* **Full 40-char Commit SHA:** `5ecdb3356261aea72716cc9a779f31d7ad083bf4` (`2025-06-02 16:13:00 -0700`, author `Juntong Shi <shisteve@usc.edu>`, message: *"Fix data splitting bug when processing the Diabetes dataset for DCR evaluation"*)
* **License:** **MIT License** (`LICENSE`, `Copyright 2024 Minkai Xu`)
* **Codebase Scale & Static Integrity:**
  * **22 Python files total**, **0 AST syntax errors** (`ast.parse` passed on `22/22`; 1 benign Python 3.12+ `SyntaxWarning` on raw docstring `\i` at `tabdiff/models/noise_schedule.py:18`).
  * **0 custom C++/CUDA extensions** (no `.cu`, `.cpp`, `.c`, `.pyx`, `setup.py`, `pyproject.toml`, or `CMakeLists.txt`). Built upon TabSyn (`amazon-science/tabsyn`, `README.md:184`) and MDLM (`kuleshov-group/mdlm`, `unified_ctime_diffusion.py:10`).
  * **Scope of released code:** **TabDiff only** (`main.py:11`: *"Currently we only release our model TabDiff. Baselines will be released soon."*). No baseline runners (CTGAN, TVAE, GOGGLE, GReaT, STaSy, CoDi, TabDDPM, TabSyn) are included.
* **Directory Tree Summary:**
  * Entrypoints & data prep: `main.py`, `download_dataset.py`, `process_dataset.py`, `utils_train.py`, `eval_impute.py`, `data/Info/{adult,beijing,default,diabetes,news,shoppers}{,_dcr}.json`, `data/Info/magic.json`, `data/Info/news_nocat.json` (no `magic_dcr.json`).
  * Core model & training: `tabdiff/main.py`, `tabdiff/trainer.py`, `tabdiff/metrics.py`, `tabdiff/configs/tabdiff_configs.toml`, `tabdiff/models/{noise_schedule.py,unified_ctime_diffusion.py}`, `tabdiff/modules/{main_modules.py,transformer.py}`.
  * Shared TabSyn data/eval utilities: `src/{data.py,env.py,metrics.py,util.py}`, `eval/{eval_quality.py,visualize_density.py}`, `eval/mle/{mle.py,tabular_dataload.py,tabular_transformer.py}`.

### 2.2 Data Loaders, Preprocessing, Scaler Fit Scope & Split Construction

* **Data Acquisition (`download_dataset.py:8-50`):** Direct HTTPS downloads from `archive.ics.uci.edu/static/public/` for all 7 datasets (+ `_dcr` duplicates + `news_nocat` + `magic_dcr`, though `magic_dcr.json` is missing in `data/Info/`). No SHA-256 checksum verification.
* **Dataset-Specific Preprocessing (`process_dataset.py`):**
  * **Beijing (`L25-54`):** Reads `PRSA_data_2010.1.1-2014.12.31.csv`, drops row-index col 0 (`No`), and runs **`data_df.dropna()`** (`L37, L52`), removing `2,067` rows with missing `pm2.5` (`43,824 → 41,757` rows!). In `data/Info/beijing.json`, temporal fields `year, month, day, hour` + `cbwd` (`cat_col_idx: [0,1,2,3,8]`) are treated as **unordered categorical features**, `pm2.5` (`[4]`) is the regression target, and `[5,6,7,9,10,11]` are numerical.
  * **News (`L55-135`):** Drops `url`, collapses 6 one-hot channel columns (`12..17`) and 7 one-hot weekday columns (`30..37`) via `argmax` into 2 categorical columns (`data_channel`, `weekday`), leaving 45 num + 1 target (`shares`) + 2 cat.
  * **Diabetes (`L137-275`):** Follows CDTD (`muellermarkus/cdtd`); maps `readmitted != 'NO'` to binary `1` (`L160`), fits `OrdinalEncoder` on `df['age']` **over the entire dataset prior to splitting** (`L161-162`), fills categorical NaNs (`' '`, `'?'`, `''`) with `'empty'` (`L169`), drops any remaining continuous NaNs (`L172`), then performs stratified `train_test_split(..., random_state=42)` into `0.6/0.2/0.2` (`diabetes`) or `0.5/0.0/0.5` (`diabetes_dcr`, `L179-192, L247-260`).
  * **Magic (`data/Info/magic.json`):** Sets `"header": "infer"` on headerless `magic04.data`, silently consuming row 1 as header (`19,020 → 19,019` rows).
  * **Adult (`L398-408`):** Uses official UCI `adult.data` (`32,561`) and `adult.test` (`16,281`, stripping line 1 header & trailing `.`); `adult_dcr` concatenates all `48,842` rows and applies 50/50 split (`L418-425`).
* **Split Construction & Seeds (`process_dataset.py:315-346, 418-435`):**
  * Non-Adult, non-Diabetes datasets use `train_val_test_split` with `90%/10%` (`50%/50%` for `*_dcr`), iterating `seed = 1234, 1235, ...` until `set(train_df[c]) == set(data_df[c])` for every categorical column `c` (`L320-345` — minor split-seed leakage via full-dataset category coverage check).
  * **No `val.csv` saved** for any of the 6 TabSyn datasets (`has_val = False`); only `diabetes` writes `val.csv`. Furthermore, `utils_train.py:142,161` only ever loads `['train', 'test']` into `TabDiffDataset`.
* **Codec & Scaler Fit Scope (`utils_train.py:58-193`, `src/data.py:177-243, 316-347, 408-510`):**
  * **Numerical:** `num_nan_policy='mean'` (`np.nanmean(X_num['train'])`, `src/data.py:201`) followed by `QuantileTransformer(output_distribution='normal', n_quantiles=max(min(N_train//30, 1000), 10), subsample=int(1e9), random_state=0)` fit **strictly on `X['train']`** (`src/data.py:221-242` — **clean, zero test scaler leakage**). Integer dequantization (`dequant_dist`) is disabled by default (`"none"`, `tabdiff_configs.toml:2`).
  * **Categorical:** `OrdinalEncoder(handle_unknown='use_encoded_value', dtype='int64')` fit **strictly on `X['train']`** (`src/data.py:328-347`), with unseen test categories mapped to `max_train + 1`. Target column `y` is prepended to `X_cat` (classification) or `X_num` (regression) via `concat_y_to_X` (`utils_train.py:121-125, 151, 168`).
  * **Inverse decoding (`trainer.py:467-487, 570-634`):** Decodes numericals via `num_inverse` (`QuantileTransformer.inverse_transform`) and categoricals via `cat_inverse` (`OrdinalEncoder.inverse_transform`), writes `samples.csv`, and reloads with `pd.read_csv` (explicitly to cast to `float64` before SDMetrics evaluation, `trainer.py:419`).

### 2.3 Model Architecture, Learnable Schedules, Training & Sampling Code

* **Backbone (`tabdiff/modules/main_modules.py:30-166`, `transformer.py:10-258`, `tabdiff_configs.toml:5-12`):**
  * `UniModMLP`: `Tokenizer` (per-column linear embedding to `d_token=4`, +1 `[MASK]` class per cat column) $\to$ 2-layer Pre-LN ReLU `Transformer` (`n_head=1`, `d_hidden = 4*32 = 128`, **no column positional encodings**; drops `[CLS]` token at `main_modules.py:92`) $\to$ flatten to `4*M` $\to$ `MLPDiffusion` (`proj: 4M → 1024`, sinusoidal noise embedding, 4-layer SiLU MLP `1024 → 2048 → 2048 → 1024 → 4M`) $\to$ 2-layer `Transformer` $\to$ `Reconstructor`.
  * **Parameter dominance:** Analytically **`~10.59M–10.89M` parameters** across the 7 datasets, of which **`99.7%–99.95%` (`~10.6M`) sit inside the flat `MLPDiffusion`**, and `<0.05%` (`~4.8k`) sit in both Transformers combined! Note `Transformer` also creates unused dead layers `self.last_normalization` and `self.head` (`transformer.py:185-188`).
  * **EDM Preconditioning (`main_modules.py:102-139`, `tabdiff_configs.toml:24-27`):** Wraps `UniModMLP` with EDM `Precond` (`sigma_data=1.0`, `c_skip`, `c_out`, `c_in`), targeting **$x_0$-prediction** with EDM weighted loss `((sigma^2 + 1) / sigma^2) * (D_yn - x_num)^2` (`unified_ctime_diffusion.py:393-399`). Crucially, `Precond.forward` (`main_modules.py:118-122`) checks `if sigma.dim() > 1` (always true since `assert sigma.ndim == 2`) and hardcodes `sigma_cond` to fixed $\rho = 7$ for `c_noise = log(sigma_cond)/4`!
* **Learnable Schedules & Gumbel-Softmax (`noise_schedule.py:72-157`, `unified_ctime_diffusion.py:133-135, 252-269`):**
  * Numerical: `PowerMeanNoise_PerColumn` parameterizes $\rho_i = \text{softplus}(\rho_{\text{raw},i}) + 5.0$ (bounded strictly $> 5.0$, initialized at `rho_init=7.0` $\implies \rho_i(0) \approx 12.001$).
  * Categorical: `LogLinearNoise_PerColumn` parameterizes $k_j = \text{softplus}(k_{\text{raw},j}) + 1.0$ (bounded strictly $> 1.0$, initialized at `k_init=-6.0` $\implies k_j(0) \approx 1.0025$) with **two bounds** `eps_max=1e-3, eps_min=1e-5`: $\sigma_{k_j}(t) = -\log(1 - ((1 - \epsilon_{\max} - \epsilon_{\min}) t^{k_j} + \epsilon_{\min}))$.
  * Gradients flow into `k_raw` via **2-class Gumbel-Softmax (`tau=0.01, hard=True`)** mask sampling in `q_xt(..., strategy='soft')` (`unified_ctime_diffusion.py:252-269`).
* **Training & Sampling (`tabdiff/trainer.py`, `tabdiff/models/unified_ctime_diffusion.py:155-596`):**
  * Optimizer: `AdamW(lr=1e-3, weight_decay=0)`, `ReduceLROnPlateau(factor=0.90, patience=50)` on unweighted `total_loss = dloss + closs`, EMA (`ema_decay=0.997` on denoiser + both schedules), `8000` epochs, batch size `4096`, `closs_weight` annealed linearly `1.0 → 0.0`, `best_ema_model_*` only eligible for saving when **`epoch > 4000`** (`trainer.py:227, 254`).
  * Sampling: `num_timesteps = 50`, `S_churn = 1`, `S_noise = 1`, numerical prior `randn * sigma_max (80.0)`, `t_hat = min_i inverse_to_t(sigma_num_hat)` clamped at `t_hat <= 1`, **2nd-order Heun correction applied ONLY to numerical columns for `i > 0`** (re-using pre-unmasked `x_cat_hat_oh` and discarding 2nd-call categorical logits, `unified_ctime_diffusion.py:471-498`) $\implies$ **`2T - 1 = 99` NFE** for $T=50$.
  * Imputation (`trainer.py:511-568`, `unified_ctime_diffusion.py:503-596`): defaults to `impute_condition="x_t"` (RePaint-style noisy forward-flow replacement of known columns), `resample_rounds=1`, `w_num=0.6, w_cat=0.6`, `trial_size=50` draws.

### 2.4 Evaluation Scripts & Environment / Build Risk

* **All metrics run in the decoded observation domain (CSV files)** — NOT in quantile/latent space:
  * **Shape, Trend, C2ST (`tabdiff/metrics.py:36-82, 130-152`):** `sdmetrics` `QualityReport` + `LogisticDetection` comparing `samples.csv` against **`synthetic/{dataname}/real.csv` (the training split!)**.
  * **$\alpha$-Precision & $\beta$-Recall (`eval/eval_quality.py:25-151`):** Requires a **second conda environment (`synthcity.yaml`)**; runs `synthcity`'s `AlphaPrecision()` on **unscaled raw numericals + `OneHotEncoder` categoricals** vs. `real.csv`, taking only `_naive` scores (`L98-106`).
  * **MLE (`eval/mle/mle.py:21-743`):** 36-config `ParameterGrid` of `XGBClassifier`/`XGBRegressor` with hardcoded **`tree_method='gpu_hist'`** (`L74, L116, L142`), `mean_squared_error(..., squared=False)` (`L678, L711`), unseeded 8:1 split (`L228-232`) when `val is None`, and **`np.log(np.clip(y, 1, 20000))`** target transform on regression (`L659-660`).
  * **DCR (`tabdiff/metrics.py:154-245`):** L1 distance on train-range-scaled numericals + `OneHotEncoder` categoricals (fit on **`real + test` combined**, `L195-196`); `score = mean(dcr_real < dcr_test)`.
  * **Imputation (`eval_impute.py:42-81`):** Averages `50` imputed test CSVs (`range(50)`), scoring `roc_auc_score(real_y_oh, syn_y_prob, average='micro')` (classification) or `root_mean_squared_error` on `log(clip(y, 1, 20000))` (regression).
* **Dependencies & Build Risk (`tabdiff.yaml`, `synthcity.yaml`):**
  * Pure Python/PyTorch (`pytorch=2.0.1`, `pytorch-cuda=11.7`, `numpy<2`, `python=3.10`), **zero C++/CUDA build risk**.
  * **Runtime dependency hazards:** `tabdiff.yaml` leaves `scikit-learn`, `xgboost`, `sdmetrics`, `pandas` unpinned — on modern versions, `eval/mle/mle.py` fails on `scikit-learn>=1.6` (`squared=False` removed at `L678, L711`), fails on CPU-only hosts or `xgboost>=2.0` (`tree_method='gpu_hist'` at `L74, L116, L142`), and requires maintaining two incompatible conda environments (`tabdiff` + `synthcity`). Hardware: 16 GB GPU (`RTX A4000`) is ample (~94 min train on Adult, Table 11).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| # | Dimension | Stage 1 (Paper Claim) | Stage 2 (Repo Reality + `file:line`) | Severity |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Imputation ROC-AUC metric & Table 4 `Avg. Improv.`** | Table 4 compares TabDiff/TabSyn vs. XGBoost on the same AUC metric (`+5.60%` avg improv; Default `77.0 → 91.7`). | **`eval_impute.py:62`** uses `roc_auc_score(real_y_2col_oh, syn_y_prob, average='micro')` (which inflates imbalanced binary AUC: a zero-signal constant predictor on 22%-pos Default scores `77.5%`!), while XGBoost in Table 3/4 uses default `average='macro'` (`eval/mle/mle.py:610`). Compounded by Table 4 dividing the 7-dataset sum by **4 instead of 7** (`1.75×` inflation: `+5.60%` vs. `+3.20%`) and averaging **50 Monte Carlo draws** (`eval_impute.py:47,71`). | **CRITICAL (Invalidates Table 4 headline claim)** |
| **2** | **Broken `y_only` schedule inheritance for CFG** | Sec. 2.5 & App. D: `y_only` unconditional guidance model shares the learned target schedule with the main model. | **`tabdiff/main.py:170-184`** instantiates a fresh, **untrained** `PowerMeanNoise_PerColumn`/`LogLinearNoise_PerColumn` without ever loading `main_model_path`'s checkpoint weights (passing init `rho≈12.001` or `k≈1.0025`), and **`noise_schedule.py:27-35`** (`LogLinearNoise`) ignores the passed `k` argument completely (`return torch.tensor(1)`). | **HIGH (CFG math mismatch)** |
| **3** | **MLE regression un-logged `y_valid` & `cmin/cmax` bugs** | App. A.2.4: XGBoost tuned on 8:1 split and evaluated on test RMSE (no log-transform mentioned). | **`eval/mle/mle.py:659-679`** log-transforms `y_trains` & `y_test` via `np.log(np.clip(y, 1, 20000))` (undisclosed in paper; same in `eval_impute.py:67,75`) but **forgets to transform `y_valid`**, selecting hyperparameters by comparing log-space predictions to raw `y_valid`! Also **`eval/mle/mle.py:189-200`** reuses scalar `cmin, cmax` across numerical columns (unless `cmin==0`) and returns only the last column's bounds to scale `test`/`val`. | **HIGH (Corrupts MLE tuning & scaling)** |
| **4** | **Numerical loss & EDM preconditioning** | Sec. 2.2 Eq. (5) & (11): plain noise-prediction MSE $\|\mu_\theta^{\num} - \epsilon\|_2^2$, no preconditioning. | **`unified_ctime_diffusion.py:147,393-399`** + **`main_modules.py:102-139`** + **`tabdiff_configs.toml:24-27`**: EDM **$x_0$-prediction** with `Precond(sigma_data=1.0)` and weighting $(\sigma^2+1)/\sigma^2$; `Precond.forward` (`main_modules.py:118-122`) hardcodes fixed $\rho=7$ in `c_noise` for all columns (`sigma.dim()>1` is always true). | **HIGH (Objective mismatch)** |
| **5** | **Learnable schedule parameterization & differentiation** | Sec. 2.3: unconstrained $\rho_i, k_j$ updated by standard backprop; App. C.1 Eq. (15) has single $\delta=10^{-3}$ (blows up at $t=1$). | **`noise_schedule.py:80-84,133-155`**: softplus-bounded $\rho_i = \text{softplus}(\rho_{\text{raw}})+5 > 5$ (init $\approx 12.001$), $k_j = \text{softplus}(k_{\text{raw}})+1 > 1$ (init $\approx 1.0025$), dual bounds `eps_max=1e-3, eps_min=1e-5`; **`unified_ctime_diffusion.py:133-135,252-269`** requires **Gumbel-Softmax (`tau=0.01, hard=True`)** straight-through estimation to differentiate through categorical masking. | **MEDIUM-HIGH (Undisclosed core mechanism)** |
| **6** | **Stochastic sampler, NFE & imputation conditioning** | Alg. 2: $\rvx_T^{\num}\sim\mathcal{N}(0,\mathbf{I})$, $t^+=t+(1/T)t$, 1-NFE Euler (App. F.1 says 2 NFE/step); Sec. 2.5 keeps known $\rvy$ fixed as clean $\rvy$. | **`unified_ctime_diffusion.py:173-191,471-498`**: prior scales by $\sigma_{\max}=80$; perturbs via `S_churn=1`, `t_hat = min_i inverse_to_t(sigma_num_hat)` clamped at `1`; 2nd-order Heun runs only on numericals for `i>0` (**`2T-1 = 99` NFE**, discarding 2nd-call cat logits & feeding pre-unmasked `x_cat_hat_oh`). Imputation defaults to **`--impute_condition x_t`** (`main.py:33`, `unified_ctime_diffusion.py:571-574`, RePaint noisy replacement, NOT fixed clean $\rvy$). | **MEDIUM-HIGH (Sampler/NFE mismatch)** |
| **7** | **Optimizer, EMA, LR schedule, checkpoint gate & backbone** | App. D: Adam, 8000 epochs, lowest train loss ckpt, 2-layer Transformer + positional encodings + 5-layer MLP (1-layer for `y_only`). | **`trainer.py:58-61,222-265`**, **`tabdiff_configs.toml:44-56`**: `AdamW`, `ReduceLROnPlateau(factor=0.9, patience=50)`, **EMA (`0.997`)**, ckpt saved **only after `epoch > 4000`**. **`transformer.py:10-228`** has **zero column positional encodings** and dead `head`/`last_normalization`; **`main_modules.py:35-45`** `y_only` (`use_mlp=False, dim_t=128`) has **2 Linear layers**, not 1. | **MEDIUM (Undisclosed training tricks)** |
| **8** | **Dataset row/column counts & split artifacts** | Table 6: Beijing `43,824` rows; Default `# Cat=11`; Diabetes `# Cat=27`; Table 10 claims "all datasets" (omits Magic). | **`process_dataset.py:37,52`** drops Beijing NaNs (`43,824 → 41,757`); **`data/Info/default.json`** has `9+1=10` cat cols (not 11); **`data/Info/diabetes.json`** has `27+1=28` cat cols incl. target + pre-split full-data `OrdinalEncoder` on `age` (`L162`); **`magic.json`** `header='infer'` drops row 1 (`19,020 → 19,019`); `magic_dcr.json` is absent; `process_dataset.py:461-482` overwrites `col_info['type'/'max'/'min']` on outer dict; `trainer.py:551-553` overwrites imputed test cat cols with train rows if unseen category appears. | **MEDIUM (Schema/data discrepancies)** |
| **9** | **Evaluation space quirks & missing baseline scripts** | App. A.2 omits scaling for $\alpha$-Precision/$\beta$-Recall & DCR; Table 1–14 report 8 baselines. | **`eval/eval_quality.py:61-106`** feeds **unscaled raw numericals + OHE** to SynthCity `AlphaPrecision` (`_naive` only); **`tabdiff/metrics.py:194-229`** uses L1 DCR with `real+test`-fit OHE (`2:1` cat-vs-num weight); **`trainer.py:419`** requires CSV float64 round-trip to prevent SDMetrics collapse; **zero baseline code** in repo (`main.py:11`). | **MEDIUM (Eval sensitivity & baseline absence)** |

---

## Stage 4: Static-vs-Temporal Boundary Positioning & DISB Comparison

### 4.1 Mixed-Type Codec & Diffusion Architecture vs. DISB

* **What TabDiff Contributes as a Static Mixed-Type Boundary Reference:**
  * Demonstrates that **direct data-space mixed-type continuous-time diffusion** (VE Gaussian + absorbing `[MASK]` categorical) without a lossy VAE bottleneck (TabSyn) can outperform latent-space diffusion on static mixed tables — especially on high-cardinality categorical schemas like Diabetes (`# Max Cat = 716`), where TabSyn's VAE exhibits high multi-run variance (Table 14) and discrete-time TabDDPM suffers training-loss collapse (Figs. 10–11).
  * Introduces two concrete mixed-type mechanisms worth contrasting with DISB: (1) **per-feature learnable noise schedules** ($\rho_i, k_j$) trained end-to-end via Gumbel-Softmax straight-through estimation to balance heterogeneous column error rates (Figs. 8–9, Table 13); and (2) **coupled forward-restart stochastic sampling** (`S_churn` + categorical re-masking) to enable self-correction of prematurely committed discrete tokens.
* **Key Structural Contrasts with DISB (Direct–Inverse Schrödinger Bridge):**
  1. **Unpaired noise-to-data diffusion vs. Direct–Inverse Schrödinger Bridge:** TabDiff integrates a unidirectional prior-to-data diffusion ($p_1 = \mathcal{N}(0, \sigma_{\max}^2 I) \otimes \delta_{\rvm} \to p_0$) requiring `99` NFE (50 steps × 2nd-order Heun) plus Gumbel-Softmax schedule gradients and EDM preconditioning. DISB learns a structured mixed-type Schrödinger Bridge with direct–inverse transport and explicit blockwise recoupling across modalities and time.
  2. **Flat fixed-width row MLP (`T_seq = 1`) vs. Axial Panel/Sequence Architecture:** Despite being marketed as "parameterized by a transformer", `99.7%–99.95%` of TabDiff's `~10.6M` parameters reside in a flat single-row `MLPDiffusion` over concatenated column tokens (`4M → 1024 → 2048 → 2048 → 1024 → 4M`), with **zero temporal axis, zero positional encoding, zero variable-length masking, and zero entity/roster conditioning**. It cannot represent $(p, q)$ static-vs-dynamic panel covariates, cross-step autocorrelation, irregular missing masks, or variable horizon extrapolation.
  3. **Noisy RePaint imputation + broken CFG vs. Native Paired / Frozen-SMC Conditioning:** TabDiff's conditional imputation relies on RePaint-style noisy replacement (`impute_condition="x_t"`) plus an auxiliary `y_only` model whose learned-schedule transfer is broken in code (`tabdiff/main.py:170-184`), and only targets single-column static imputation — unsuitable for causal forecasting, longitudinal trajectory completion, or metadata-conditioned synthesis.

### 4.2 Static-vs-Temporal Boundary & Zero Overlap with Paper 4 Pipelines (`P01`–`P07`)

* **Shared-Pipeline Overlap Count with Temporal Pipelines `P01`–`P07`: `0` (ZERO).**
* **Explicit Boundary Clarification on `Beijing` (TabDiff vs. `P05` Beijing Air Quality):**
  * Although TabDiff evaluates on UCI `Beijing` (`PRSA_data_2010.1.1-2014.12.31.csv`, single US-Embassy station, 2010–2014, `43,824` raw / `41,757` post-`dropna` hourly rows), it **destroys all temporal structure**: `year`, `month`, `day`, `hour` are cast as unordered categorical columns (`data/Info/beijing.json`), rows are randomly shuffled across 5 years via an i.i.d. 90/10 split (`process_dataset.py:315-346`), and metrics (`Shape`, `Trend`, `C2ST`, `α-Precision`, `β-Recall`, `MLE`) score purely row-exchangeable single-timestamp snapshots.
  * By contrast, Paper 4's **`P05` Beijing Air Quality** uses multi-station temporal windows ($W=96$) under `STATION_MONTH_HOLDOUT` (`460/58/58` disjoint station-months) with temporal/metadata-conditioned evaluators (`J-FTSD`, response-only FTSD, same-hour correlation, masked-missing diagnostics). Therefore, TabDiff's `Beijing` numbers are **strictly non-comparable** to `P05` (and to every other temporal pipeline `P01`–`P07`).
* **Evaluation-Protocol Lessons for DISB:**
  1. **Always score in the decoded physical observation domain** (matching TabDiff's CSV inverse-transform practice), while avoiding float32 truncation artifacts (`trainer.py:419`).
  2. **Never evaluate primary fidelity solely on the training set (`real.csv`)**: TabDiff's `Shape`, `Trend`, `C2ST`, `α-Precision`, and `β-Recall` all compare synthetic rows to the exact training split, failing to detect memorization without a separate 50/50 DCR retrain.
  3. **Avoid three upstream metric pitfalls uncovered here:** (a) never use `roc_auc_score(y_oh, p_oh, average='micro')` on binary imbalanced targets (`eval_impute.py:62`); (b) never feed unscaled mixed-magnitude numericals + OHE into Euclidean `α-Precision`/`β-Recall` (`eval/eval_quality.py:68-97`); and (c) always apply identical target transforms across `train`, `val`, and `test` in downstream regression evaluators (`eval/mle/mle.py:659-679`).

### 4.3 Explicit DISB Adaptation & Packing Decision (Stage 4 Questions)

1. **Does DISB need TabDiff's splits for a fair head-to-head comparison?** **No.** TabDiff is a Category E **static single-row tabular reference only** (0 overlap with temporal benchmarks `P01`–`P07`); no temporal DISB benchmark should adopt TabDiff's shuffled i.i.d. row splits or `real.csv`-only fidelity scoring.
2. **Do TabDiff's original splits/evaluators contain methodological flaws requiring a clean variant if ever referenced?** **Yes** — specifically: (i) in-sample `real.csv` fidelity scoring, (ii) `eval_impute.py:62` micro-averaged 2-col binary ROC-AUC + Table 4 `/4` aggregation bug, (iii) `eval/mle/mle.py:659-679` un-logged `y_valid` + `L189-200` `cmin/cmax` overwrite bug, (iv) unscaled numericals in `eval_quality.py`, and (v) Beijing `dropna()` + shuffled temporal columns.
3. **DISB Packing Contract:** **Not applicable (`N/A` — Category E reference only, excluded from temporal `pipelines/`).** If DISB were ever benchmarked on static mixed-type tables in a separate ablation, it would reduce to $W=1$ static packing (`p` numerical + `q` categorical columns, active mask $m=\mathbf{1}$, no temporal design $D$, blockwise recoupling across mixed column groups) evaluated under a leak-free held-out test split with corrected macro ROC-AUC and physical-unit RMSE.

---

## Stage 5: Reproducibility Verdict (Per Experiment)

*Note: Category E works are audited as static boundary references and are **NOT** scheduled for temporal smoke-test execution or packaging under `pipelines/`. Verdicts strictly follow `AGENT_INSTRUCTIONS.md` Section 3 Stage 5 criteria; overlap with `P01`–`P07` is **`0`** across all rows.*

| Experiment (`Paper, Dataset, Task`) | Paper Tables | Temporal Overlap (`P01`–`P07`) | Verdict | Exact Forensic Evidence & Required Fixes / Blockers |
| :--- | :---: | :---: | :--- | :--- |
| **TabDiff — Unconditional Synthesis (`Shape`, `Trend`, `C2ST`, `α-Precision`, `β-Recall`, `MLE`) on 7 UCI datasets (`Adult`, `Default`, `Shoppers`, `Magic`, `Beijing`, `News`, `Diabetes`)** | Tables 1–3, 5, 7–9, 11–14 | **0** *(static i.i.d. rows; Beijing ≠ `P05`)* | **`ALMOST_SURELY_REPRODUCIBLE`** | Clean repo (`5ecdb335...`, MIT, 22 `.py` files, 0 AST errors, 0 custom CUDA extensions) + public UCI download URLs (`download_dataset.py`), full training/sampling/eval scripts. Requires small documented fixes: pin `scikit-learn<1.6` (for `squared=False` at `eval/mle/mle.py:678,711`), pin `xgboost<2.0` or replace `tree_method='gpu_hist'` (`mle.py:74,116,142`), maintain dual conda envs (`tabdiff.yaml` + `synthcity.yaml`), account for Beijing `dropna()` (`41,757` rows) & `mle.py` un-logged `y_valid`/`cmin-cmax` bugs. *(Not smoke-tested: Category E reference only.)* |
| **TabDiff — DCR Privacy on 6 UCI datasets (`Adult`, `Default`, `Shoppers`, `Beijing`, `News`, `Diabetes`)** | Table 10 | **0** | **`ALMOST_SURELY_REPRODUCIBLE`** | Dedicated `*_dcr.json` configs, 50/50 split code (including commit `5ecdb335` Diabetes DCR fix), and `evaluate_dcr` (`tabdiff/metrics.py:154-245`) all exist and parse cleanly; requires same env pinning as above. *(Not smoke-tested: Category E reference only.)* |
| **TabDiff — DCR Privacy on `Magic`** | *(omitted from Table 10)* | **0** | **`BLACK_BOX_AVOID`** | `magic_dcr` appears in `download_dataset.py:19`, but `data/Info/magic_dcr.json` is missing, `magic_dcr` is omitted from `process_dataset.py:634-642`, and `Magic` is completely omitted from Table 10 despite App. E.2 claiming "all datasets". |
| **TabDiff — Missing Value Imputation + CFG (`Adult`, `Default`, `Shoppers`, `Magic`, `Beijing`, `News`, `Diabetes`)** | Table 4 | **0** | **`BLACK_BOX_AVOID`** | **Unresolvable paper-vs-code metric & aggregate contradiction:** (1) `eval_impute.py:62` scores generative imputation with `roc_auc_score(..., average='micro')` on 2-col one-hot targets while Table 4 compares directly against XGBoost's macro ROC-AUC (`mle.py:610`), severely inflating imbalanced datasets (Default/Shoppers); (2) Table 4 `Avg. Improv.` divides the 7-dataset sum by **4** instead of **7** (`+5.60%` vs. true `+3.20%`); (3) `tabdiff/main.py:170-184` fails to load learned schedule weights into `y_only` (and `LogLinearNoise` ignores `k`). |
| **Published Baselines in TabDiff (`CTGAN`, `TVAE`, `GOGGLE`, `GReaT`, `STaSy`, `CoDi`, `TabDDPM`, `TabSyn`)** | Tables 1–5, 7–14 | **0** | **`BLACK_BOX_AVOID`** | **No baseline code released in this repo** (`main.py:11`: *"Currently we only release our model TabDiff"*); non-Diabetes baseline scores are copied from TabSyn (Zhang et al., 2024) and TabSyn/Diabetes runs lack reproduction scripts in this repo. |
