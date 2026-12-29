# Paper Audit: 3MSBM (`34_3msbm`)

* **Paper ID:** `34_3msbm` (Category D, Roster #34)
* **Title:** *Momentum Multi-Marginal Schrödinger Bridge Matching*
* **arXiv Version Audited:** `arXiv:2506.10168v2` (`stat.ML` primary, `cs.LG`; v1: `2025-06-11`, v2: `2025-11-25`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repo `https://github.com/panostheo98/3MSBM` (`master`, commit `8b2c57ea66c7afbef1f3d3c83a7cabe9c8667dc9`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2506.10168.pdf`, `src/{arxiv,Introduction,Methodology,Experiments,Discussion,Appendix}.tex`, `src/neurips_2025.bib`, `src/neurips_2025.sty`, and `src/Images/*.png`). No GitHub repositories, external websites, or network resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `theodoropoulos20253msbm`).
* **Authors:** Panagiotis Theodoropoulos$^{1}$, Augustinos D. Saravanos$^{1}$, Evangelos A. Theodorou$^{1,*}$, Guan-Horng Liu$^{2,*}$ ($^*$ Equal advising).
* **Affiliations:** $^1$Georgia Institute of Technology; $^2$FAIR at Meta.
* **Commented-Out Emails (`arxiv.tex:80–81`):** `{ptheodor3, asaravanos3, evangelos.theodorou}@gatech.edu`, `ghliu@meta.com`.
* **Venue & Formatting Provenance:**
  * Compiled PDF (`2506.10168.pdf`, 31 pages) carries the official camera-ready footer **`39th Conference on Neural Information Processing Systems (NeurIPS 2025).`** (enabled via `\usepackage[final]{neurips_2025}` in `arxiv.tex:19` and `neurips_2025.sty:56–58`) and arXiv margin stamp `arXiv:2506.10168v2 [stat.ML] 25 Nov 2025`.
  * `arxiv_meta.xml` lists `stat.ML` (primary) and `cs.LG`, with `published = 2025-06-11T20:41:23Z` (v1) and `updated = 2025-11-25T20:04:51Z` (v2); no `arxiv:comment` or `arxiv:journal_ref` field is populated in the Atom feed.
  * Funding acknowledgement (`arxiv.tex:137–139`): DARPA AIQ program (`HR00112520010`) and A. Onassis Foundation Scholarship.
* **Paper-Claimed Code & Data URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Code (Page 1 Abstract Footnote 1, `arxiv.tex:120`):** `https://github.com/panostheo98/3MSBM` (no license stated in paper).
  * **No explicit URLs are given in the paper for any baseline or dataset** beyond academic citations:
    * `Lotka-Volterra (LV)` & `Gulf of Mexico (GoM)`: *"used the dataset from [Shen et al., 2024]"* (`SBIRR`, `arXiv:2408.06277`, App. E.2–E.3).
    * `Beijing Air Quality (BAQ)`: cites UCI Beijing Multi-Site Air Quality (`Chen, 2017`, *"slightly different setup than Rohbeck et al. [2024]"*, Sec. 4.3 & App. E.4).
    * `Embryoid Body (EB-100)`: cites preprocessed 100D PCA dataset from TrajectoryNet / PHATE (`Tong et al., 2020; Moon et al., 2019`, Sec. 4.4 & App. E.5).
    * Baselines (`DMSB`, `SBIRR`, `MMFM`, `Smooth SB`, `MIOFlow`, `DeepRUOT`): App. E.1 (`Appendix.tex:815`) claims *"We used the official implementations of all compared methods, with default hyperparameters"* — without listing any URLs or commit hashes.

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **3MSBM (Momentum Multi-Marginal Schrödinger Bridge Matching)** is a **second-order (underdamped / phase-space) multi-marginal Schrödinger Bridge Matching** algorithm for **population trajectory inference from unpaired cross-sectional snapshots** $\{q_n(x_n)\}_{n=0}^N$ at discrete time points $t_0 < t_1 < \dots < t_N$ (NOT paired multivariate time-series window generation!).
  * **State space:** Augments continuous position $x_t \in \mathbb{R}^d$ with an unobserved latent velocity $v_t \in \mathbb{R}^d$ to form phase-space state $m_t = [x_t, v_t]^\top \in \mathbb{R}^{2d}$.
  * **Reference & Controlled SDE (Section 2.2, Eq. 2):**
    $$dm_t = \begin{bmatrix} 0 & I \\ 0 & 0 \end{bmatrix} m_t\,dt + \begin{bmatrix} 0 \\ a_t \end{bmatrix} dt + \begin{bmatrix} 0 & 0 \\ 0 & \sigma I \end{bmatrix} dW_t, \qquad x_{t_n} \sim q_n(x_n), \; n = 0,\dots,N,$$
    minimizing expected path acceleration energy $\min_{a_t} \int \mathbb{E}_{p_t}[\|a_t\|^2]\,dt$ (producing smooth, minimum-curvature measure-valued stochastic splines traversing all positional marginals without prescribing intermediate velocities).
  * **Mixed-Type / Categorical / Static Handling:** **None.** Purely continuous Euclidean state $x_t \in \mathbb{R}^d$ (`d = 1` on BAQ, `d = 2` on LV & GoM, `d = 100` on EB-100); zero discrete/categorical encodings, zero static entity covariates, and zero missing-entry masks.
* **Exact Two-Step Alternating Matching Algorithm (Section 3 & Algorithm 1):**
  1. **Step 1 — Closed-Form Multi-Marginal Momentum Brownian Bridge (3MBB, Theorem 3.1 & Proposition 3.2, Eqs. 4–6):**
     * Given a multi-marginal positional coupling $\{\bar{x}_n\}_{n=0}^N \sim q(\{x_n\})$, formulates a linear-quadratic stochastic optimal control problem with soft quadratic terminal/intermediate penalties $R = \operatorname{diag}(1/c, c)$ as $c \to 0$ (enforcing exact positional pinning $x_{t_n} = \bar{x}_n$ while leaving $v_{t_n}$ unconstrained).
     * Backward Riccati/Lyapunov ODEs (Eq. 5) yield a closed-form linear-feedback conditional acceleration on each segment $t \in [t_n, t_{n+1})$:
       $$a_t^\star\big(m_t \mid \{\bar{x}_j : t_j \ge t\}\big) = C_1^{(n)}(t)(x_t - \bar{x}_{n+1}) + C_2^{(n)}(t) v_t + C_3^{(n)}(t) \sum_{j=n+1}^N \lambda_j^{(n)} \bar{x}_j,$$
       where $C_1^{(n)}, C_2^{(n)}, C_3^{(n)}$ depend only on time and the number of remaining marginals (via recursive scalars $\alpha^{(n)}, \beta^{(n)}$, Appendix B.2 Eq. 21), and $\lambda_j^{(n)}$ decays exponentially with lookahead distance $j - n$ (Fig. 10), permitting lookahead truncation to the next $k \approx 3\text{–}4$ marginals (Sec. 4.5).
     * **Velocity Profile Estimation (Alg. 1 lines 4–9, Fig. 4):** Because initial/intermediate velocity conditionals $\pi_n(v_n \mid x_n)$ are unobserved, 3MSBM initializes $v_0 \sim \mathcal{N}(0, I)$ and alternates forward ($0 \to T$) and backward ($T \to 0$) SDE rollouts (`sdeint`) under $a_{t \mid \{\bar{x}_n\}}$ for $J$ inner iterations (*"at most ~10 iterations in our experiments"*, without backpropagation) to equilibrate $\pi_n(v_n \mid x_n)$.
     * **Conditional Gaussian Path Sampling (Eq. 10 & Appendix C):** Since the conditional 3MBB SDE is linear-Gaussian, $p_{t \mid \{\bar{x}_n\}} = \mathcal{N}(\mu_t, \Sigma_t)$ is sampled via Cholesky factor $L_t$ of $\Sigma_t$ (where the covariance ODEs in Eq. 31 are integrated once via Euler integration at the start of training because they are independent of $\{\bar{x}_n\}$; mean ODEs Eq. 29 are solved analytically/numerically per segment).
  2. **Step 2 — Simulation-Free Markovian Projection / Bridge Matching (Proposition 3.3, Eq. 9 & Alg. 1 lines 10–11):**
     * Regresses parameterized acceleration network $a_t^\theta(t, m_t)$ onto conditional bridge target $a_{t \mid \{\bar{x}_n\}}$ via MSE loss $\min_\theta \mathbb{E}_{q(\{x_n\})}\mathbb{E}_{p_{t \mid \{\bar{x}_n\}}}[\int \|a_{t \mid \{\bar{x}_n\}} - a_t^\theta\|^2\,dt]$.
     * Rolls out $a_t^\theta$ to draw a refined multi-marginal coupling $\{\bar{x}_n\} \sim q^\theta(\{x_n\})$ for the next outer iteration. Theorem 3.4 proves monotone KL convergence to the unique $\mathbb{P}^{\text{mmSB}}$.
* **Backbone, Optimizer, Parameter Count & NFE (Appendix E.1–E.5):**
  * **Backbone:** *"ResNet architectures from Chen et al. (2023b), Dockhorn et al. (2021)"* (`Appendix.tex:816`). **Zero** architectural specifics (layer count, hidden dim, activation, time-embedding dims, or parameter counts) are stated anywhere in the paper!
  * **Optimizer & EMA:** `AdamW` with `EMA(decay=0.999)` (`Appendix.tex:816`).
  * **Reported Per-Dataset Hyperparameters:**
    * `LV`: $\sigma = 0.3$, `lr = 1e-4` (`batch_size` omitted).
    * `GoM`: `batch_size = 32`, $\sigma = 0.3$, `lr = 2e-4`.
    * `BAQ`: `1000` samples, `batch_size = 64`, $\sigma = 0.2$, `lr = 5e-5`.
    * `EB-100`: `1000` samples, `batch_size = 64`, $\sigma = 0.1$, `lr = 1e-4`.
  * **Omitted Hyperparameters:** Network depth/width & parameter counts, number of outer matching iterations, inner epochs per matching stage, exact inner velocity-burn-in iterations $J$, SDE solver & NFE (`K` in Alg. 1), lookahead truncation $k$ actually used per dataset, weight decay, and all random seeds.
* **Sequence Length & Extrapolation Contract:**
  * Operates over a fixed number of discrete snapshot marginals $N + 1$ (`5` on EB-100, `9` on LV & GoM, `13` on BAQ) with **unit-spaced** segment formulas in Appendix B.2 ($\Delta t_n = 1$). Supports continuous-time **interpolation** between observed snapshot times $t_0 \dots t_N$, NOT out-of-horizon forecasting beyond $t_N$ and NOT conditioning on observed individual sample paths (unpaired cross-sectional marginals only).

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (12 Numbered Tables Total: 7 Main Body + 5 Appendix; Plus 2 Commented-Out Raw Resource Tables)

All 12 numbered tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (**12 CSV files, 151 total data rows, 1,020 cells; 604/604 empirical table cells verified programmatically via Python `csv.reader` against `.tex` source with 0 mismatches**):

| Table # | CSV File | PDF Location | LaTeX Label | Rows | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 1, p. 2 | `tab:method_comp` | 6 | Qualitative taxonomy: `DMSB`, `MMFM`, `SBIRR`, `MMSFM`, `Smooth SB`, `3MSBM` × 3 properties (`Simulation-Free Training`, `Smooth Trajectories`, `Global Coupling`). |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 4.1, p. 7 | `tab:LV_comp` | 6 | **Lotka-Volterra (LV)** main benchmark: SWD (`mean±SD`, 5 seeds) at `t_1, t_3, t_5, t_7` + `Rest SWD` × 6 models. **Bold error:** `3MSBM` (`0.15±0.02`) bolded over `Smooth SB` (`0.11±0.02`) at `t_5`! Caption omits `DMSB`. |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 4.2, p. 8 | `tab:GoM_comp` | 6 | **Gulf of Mexico (GoM)** main benchmark: SWD (`mean±SD`, 5 seeds) at `t_1, t_3, t_5, t_7` + `Rest SWD` × 6 models. |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | Sec. 4.3, p. 8 | `tab:BW_comp` | 3 | **Beijing Air Quality (BAQ)** main benchmark: SWD (`mean±SD`, 5 seeds) at `t_2, t_5, t_8, t_11` + `Rest SWD` × 3 models (`MMFM`, `DMSB`, `3MSBM(ours)`). |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | Sec. 4.4, p. 8 | `tab:EB_comp` | 4 | **Embryoid Body (EB-100)** main benchmark: `MMD` & `SWD` (`mean±SD`, 5 seeds) at `t_1, t_3` + `Rest MMD`, `Rest SWD` × 4 models (`SBIRR`, `MMFM`, `DMSB`, `3MSBM(ours)`). Stray italics on `MMFM` `MMD t_3 = 0.35`. |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | Sec. 4.6, p. 10 | `tab:abl_marg` | 2 | Per-epoch training time (`773s, 789s, 812s`) & `%` increase (`--, 2.1, 5.1`) for `Num. of marginals = 3, 4, 5` (dataset unnamed in table). |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | Sec. 4.6, p. 10 | `tab:cond_bridge_vs_bm` | 2 | Runtime breakdown `%`: `Cond. Bridge` vs `Bridge Matching` on `EB-100` (`3.3% / 96.7%`) and `GoM` (`7.4% / 92.6%`). |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | App. A, p. 15 | `tab:notation` | 18 | Summary of mathematical notation (18 symbols). |
| **Table 9** | [`tables_paper/table_9.csv`](tables_paper/table_9.csv) | App. E.2, p. 28 | `tab:LV_comp_app` | 28 | Expanded LV 4-subtable means (`SWD, MMD, W_1, W_2`) × 7 models (adds `DeepRUOT`, omits SDs & `Rest`). **Contradicts Table 2 SWD** on `3MSBM`, `Smooth SB`, `SBIRR`, `MIOFlow`! Caption omits `DMSB`. |
| **Table 10** | [`tables_paper/table_10.csv`](tables_paper/table_10.csv) | App. E.3, p. 29 | `tab:gom_full` | 28 | Expanded GoM 4-subtable means (`SWD, MMD, W_1, W_2`) × 7 models (adds `DeepRUOT`, omits SDs & `Rest`). Minor `0.01` diffs vs Table 3 (`MIOFlow t_7`, `DMSB t_1`). Caption omits `DMSB`. |
| **Table 11** | [`tables_paper/table_11.csv`](tables_paper/table_11.csv) | App. E.4, p. 29 | `tab:baq_full` | 24 | Expanded BAQ 4-subtable means (`SWD, MMD, W_1, W_2`) × 6 models (omits `SBIRR`). **Wrong column headers** printed `t_1, t_3, t_5, t_7` (instead of `t_2, t_5, t_8, t_11`); **1D `SWD ≠ W_2` mathematical contradiction** for `3MSBM`, `DMSB`, `MMFM`! Caption omits `DMSB`. |
| **Table 12** | [`tables_paper/table_12.csv`](tables_paper/table_12.csv) | App. E.5, p. 30 | `tab:eb_comp_app` | 24 | Expanded EB-100 4-subtable means (`SWD, MMD, W_1, W_2`) × 6 models (`t_1, t_3`). Caption erroneously lists `Smooth SB` (absent) and omits `DMSB` (present). |
| *(Commented out)* | *(recorded in `figures_paper.md`)* | `Experiments.tex:191–219` | `tab:time_hours_min`, `tab:memory` | — | Raw training wall-clock time (`hh:mm`) & EB-100 VRAM (`GB`, incl. `BS=1024`) replaced by normalized bar charts Figs. 11–12. |

* **Boldface (Best) Highlights Recorded (Main Tables 2–5; Appendix Tables 9–12 have no boldface):**
  * **Table 2 (LV):** `SBIRR` bold at `t_1` (`0.17±0.03`) and tied bold on `Rest SWD` (`0.18±0.02`); `3MSBM` bold at `t_3` (`0.13±0.01`), `t_5` (`0.15±0.02` — **INCORRECT**, since `Smooth SB` is `0.11±0.02`!), `t_7` (`0.36±0.03`), and `Rest SWD` (`0.18±0.02`).
  * **Table 3 (GoM):** `3MSBM` bold at `t_1` (`0.14±0.02`), `t_5` (`0.08±0.01`), `t_7` (`0.06±0.01`), `Rest SWD` (`0.05±0.01`); `SBIRR` bold at `t_3` (`0.11±0.02`).
  * **Table 4 (BAQ):** `MMFM` bold at `t_2` (`17.51±2.41`); `3MSBM(ours)` bold at `t_5` (`9.78±1.58`), `t_8` (`22.23±3.64`), `t_11` (`32.23±3.76`), `Rest SWD` (`21.25±1.63`).
  * **Table 5 (EB-100):** `3MSBM(ours)` bold in all 6 columns (`0.18, 0.48, 0.14, 0.38, 0.11, 0.36`).

#### Compiled Figures (14 Figures Covering All 14 Unique PNGs in `src/Images/`)

Full per-figure audit (separating Caption/Text Claims vs direct `read_file` visual inspection and pixel-calibrated numeric readings for Figures 9, 10, 11, 12, and 14) is documented in [`figures_paper.md`](figures_paper.md):
* **Conceptual & Method Schematics (Figures 1–4, pp. 2–6):** 4-marginal synthetic `3MSBM` vs `Vanilla SB` (Fig. 1), backward ODE dynamic programming diagram with internal formula typos (Fig. 2), 3-point momentum bridge realizations (Fig. 3), and forward/backward velocity quiver propagation (Fig. 4).
* **Empirical Trajectory & PCA Visualizations (Figures 5–8, 13, pp. 7–9, 30):** LV trajectories (Fig. 5), GoM trajectories (Fig. 6), EB-100 `PC1–PC4` scatters (Fig. 7), GoM 1-point vs 4-point bridge ablation (Fig. 8), and GoM $\sigma \in \{0.05, 0.4, 1.0\}$ trajectories (Fig. 13).
* **Empirical Quantitative Curves & Resource Charts (Figures 9–12, 14, pp. 9–10, 31):** GoM $\mathcal{W}_2$ vs pinned points `1..4` (Fig. 9 — pixel-calibrated `0.310, 0.176, 0.150, 0.140`), $|\lambda_j|$ decay (Fig. 10), relative training time `%` vs DMSB (Fig. 11), relative GPU VRAM `%` vs DMSB (Fig. 12), and EB/GoM SWD vs $\sigma$ curves (Fig. 14 — conflicting with Tables 3 & 5!).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (4 Unpaired Cross-Sectional Snapshot Datasets)

| Dataset | Domain / Type | Dim ($d$) | Total Snapshots ($N+1$) | Train Marginals | Held-Out Validation Marginals | Samples per Snapshot | Paper-Claimed Source |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **Lotka-Volterra (LV)** | Synthetic predator-prey nonlinear ODE | `2` *(from Fig. 5)* | `9` (`t_0..t_8`) | `5` even (`t_0, t_2, t_4, t_6, t_8`) | `4` odd (`t_1, t_3, t_5, t_7`) | `50` | SBIRR (`Shen et al., 2024`, App. E.2) |
| **Gulf of Mexico (GoM)** | Real ocean-current velocity/vortex snapshot field | `2` *(from Fig. 6)* | `9` (`t_0..t_8`) | `5` even (`t_0, t_2, t_4, t_6, t_8`) | `4` odd (`t_1, t_3, t_5, t_7`) | `300` *(ambiguous: "300 samples across 5 train and 4 val times")* | SBIRR *"big vortex dataset"* (`Shen et al., 2024`, App. E.3) |
| **Beijing Air Quality (BAQ)** | Real hourly PM2.5 at **1 single monitoring site** (Jan 2013 – Jan 2015, every other month) | **`1`** *(PM2.5 at 1 site)* | `13` (`t_0..t_12`) | `9` (`t_0, t_1, t_3, t_4, t_6, t_7, t_9, t_10, t_12`) | `4` (`t_2, t_5, t_8, t_11`) | `1000` *(total or per-snapshot unstated; 1 month has only 672–744 hourly obs!)* | UCI Beijing Multi-Site Air Quality (`Chen, 2017`; modified from MMFM `Rohbeck et al., 2024`, Sec. 4.3 & App. E.4) |
| **Embryoid Body (EB-100)** | Real single-cell RNA-seq differentiation (27-day, 5 intervals) | `100` *(PCA space)* | `5` (`t_0..t_4`) | `3` even (`t_0, t_2, t_4`) | `2` odd (`t_1, t_3`) | `1000` *(per snapshot or total unstated)* | Preprocessed 100D PCA from TrajectoryNet / PHATE (`Tong et al., 2020; Moon et al., 2019`, Sec. 4.4 & App. E.5) |

* **Critical Data-Pipeline Distinction vs Paper 4's Shared Time-Series Pipelines (`P01`–`P07`):**
  * **NO paired individual time-series trajectories exist in training.** Even on **Beijing Air Quality (BAQ)** — which shares the same upstream UCI dataset (`Chen, 2017`) as `P05_airquality_cond_w96` (Time Weaver / WaveStitch / CSDI / SSSD) — 3MSBM collapses a **single unspecified monitoring station**'s hourly **univariate PM2.5** into **13 unordered monthly empirical point clouds** (dropping all other 11 stations, all other pollutants/meteorology, all hourly sequential ordering within each month, and all static metadata!). It therefore has **zero protocol overlap** with `P05_airquality_cond_w96` (which models 6 pollutants + 5 meteorological channels across 12 stations as paired 96-hour continuous trajectories under a 460/58/58 station-month holdout).

#### Data Preprocessing, Normalization & Masking

* **Normalization / Scaling:** **Completely undocumented in the paper prose.** No scaling transform (standardization, MinMax, log-transform, or raw units) is stated for any dataset. Based on metric magnitudes:
  * `BAQ`: `SWD` / $\mathcal{W}_1$ / $\mathcal{W}_2$ are `~10–85`, consistent with **raw unnormalized PM2.5 $\mu\text{g/m}^3$ units**.
  * `EB-100`: `W_1, W_2 ~ 13–21` and `SWD ~ 0.38–0.94`, consistent with raw 100D PCA coordinates from TrajectoryNet (where $\mathcal{W}_2 \approx \sqrt{d} \cdot \mathrm{SWD} \approx 10 \times \mathrm{SWD}$ for isotropic high-D noise!).
  * `LV` & `GoM`: `SWD ~ 0.05–1.53`, `W_1/W_2 ~ 0.07–2.77`, consistent with SBIRR's pre-scaled 2D coordinates.
* **Missing-Value Handling & Filtering (BAQ):** Completely undocumented. Which of the 12 UCI Beijing stations is selected, how `NA` hourly PM2.5 readings are handled, and how a 28–31 day month (~672–744 hourly readings) yields *"a total number of samples of 1000"* (`Appendix.tex:1012`) are all unstated.

#### Split Topology & Authors' Exact Motivation

* **Split Topology Classification:** **`LEAVE_OUT_MARGINAL_INTERPOLATION` (Cross-Sectional Time-Snapshot Holdout — `NO_ENTITY_OR_TRAJECTORY_HOLDOUT`)**.
  * Across all 4 datasets, the total ordered set of $N + 1$ cross-sectional time snapshots $\{q_0, \dots, q_N\}$ is partitioned along the **time-marginal axis** into observed training snapshots (always including endpoints $t_0$ and $t_N$: even-indexed `{t_0, t_2, t_4, t_6, t_8}` on LV/GoM, `{t_0, t_2, t_4}` on EB-100, and 9 of 13 snapshots on BAQ) and **left-out intermediate validation snapshots** (`{t_1, t_3, t_5, t_7}` on LV/GoM, `{t_1, t_3}` on EB-100, and `{t_2, t_5, t_8, t_11}` on BAQ).
  * **No within-snapshot sample holdout** is mentioned: `Rest SWD` / `Rest MMD` measures distance between generated trajectories at training times and the training snapshots themselves (testing marginal preservation, not unseen samples at training times).
* **Authors' Exact Motivation:**
  * Section 1 (p. 2) & Sections 4.1–4.4 (pp. 7–9): Real-world population systems (single-cell RNA-seq destroys cells upon measurement; ocean buoys/pollutant monitors yield sparse cross-sectional snapshots) only provide **unpaired cross-sectional snapshots at coarse time intervals**. Holding out intermediate time snapshots tests whether the learned stochastic dynamics accurately **interpolate unseen intermediate distributions** (capturing curvature, momentum, and long-range temporal dependencies across snapshots) while simultaneously **preserving the observed training marginals** (`Rest SWD`/`Rest MMD`).

#### Evaluation Protocol (Section 4 & Appendix E)

* **Metrics:**
  * Main body (Tables 2–5): **Sliced Wasserstein Distance (SWD)** on all 4 datasets, plus **Maximum Mean Discrepancy (MMD)** on EB-100; evaluated separately at each held-out validation time point plus the average over observed training time points (`Rest SWD`, `Rest MMD`).
  * Appendix E (Tables 9–12): Adds **MMD**, **1-Wasserstein ($\mathcal{W}_1$)**, and **2-Wasserstein ($\mathcal{W}_2$)** at each held-out validation time point (omitting SDs and `Rest` averages).
  * **Critical omissions:** Paper never specifies the **number of random projections** or order $p \in \{1, 2\}$ for SWD, the **kernel family and bandwidth(s)** for MMD (notice LV/GoM MMD values reach `4.33–7.09` — far above `[0, 2]` for standard single RBF kernel with unit weight, suggesting a multi-scale sum of RBF kernels or unnormalized/scaled MMD!), whether $\mathcal{W}_1/\mathcal{W}_2$ uses exact POT EMD (`ot.emd2`) or Sinkhorn, or how many generated trajectories are sampled per evaluation.
* **Hardware, Replicates & Seeds:**
  * **Hardware (`Appendix.tex:816`):** Single **Nvidia RTX 4090 GPU (24 GB VRAM)**.
  * **Replicates (`Appendix.tex:816`):** All results averaged over **5 random seeds** (`mean ± SD` in Tables 2–5; means only in Tables 9–12).
  * **Random Seeds:** **Zero** seed values are reported anywhere in the paper.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **CRITICAL — Main Table 2 vs Appendix Table 9a Contradiction & Wrong Boldface on Lotka-Volterra (Sec. 4.1 p. 7 vs App. E.2 p. 28):**
   * In **Table 2**, at `SWD t_5`, **`Smooth SB` achieves `0.11±0.02`** (strictly best!), yet **`3MSBM` (`0.15±0.02`) is bolded** as best instead of `Smooth SB` (`Experiments.tex:47–48`).
   * Even more severely, **Table 2 (SWD means)** and **Appendix Table 9a (SWD means)** — supposedly the exact same 5-seed LV experiment — report **different numbers for 4 of 6 models**:
     * `3MSBM`: Table 2 = **`(0.23, 0.13, 0.15, 0.36)`** vs Table 9a = **`(0.29, 0.13, 0.11, 0.37)`** (remarkably, `0.29, 0.11, 0.37` in Table 9a match `Smooth SB`'s Table 2 row `0.29, 0.18, 0.11, 0.37`!).
     * `Smooth SB`: Table 2 = **`(0.29, 0.18, 0.11, 0.37)`** vs Table 9a = **`(0.49, 0.18, 0.13, 0.37)`**.
     * `SBIRR`: `t_3 = 0.16` (Table 2) vs `0.18` (Table 9a); `MIOFlow`: `t_5 = 1.22` (Table 2) vs `1.23` (Table 9a).
   * Minor `0.01` mismatches also appear between GoM Table 3 and Table 10a (`MIOFlow t_7`: `0.96` vs `0.97`; `DMSB t_1`: `0.22` vs `0.23`).
2. **CRITICAL — Mathematical Impossibility in BAQ Appendix Table 11 (`SWD` vs `W_2` on 1D Data) + Wrong Column Headers (Sec. 4.3 p. 8 vs App. E.4 p. 29):**
   * **Wrong column headers:** Table 11 (`Appendix.tex:1026, 1044, 1065, 1083`) prints column headers **`t_1, t_3, t_5, t_7`** (copy-pasted from LV/GoM) instead of the actual held-out BAQ marginals **`t_2, t_5, t_8, t_11`** (Table 11a's numbers for `MMFM`, `DMSB`, `3MSBM` are identical to Table 4's `t_2, t_5, t_8, t_11`).
   * **Mathematical impossibility (`SWD ≠ W_2` on 1D PM2.5):** BAQ models univariate (`d = 1`) PM2.5 at a single site. For any 1D distribution, $\mathrm{SWD}_2 \equiv \mathcal{W}_2$ **identically** (the unit sphere $S^0 = \{-1, +1\}$ has only one line). Indeed, in Table 11a vs Table 11d, **`DeepRUOT`** (`13.67, 52.60, 71.34, 84.67` vs `13.67, 52.59, 71.35, 84.67`), **`MIOFlow`** (`46.64, 79.06, 76.06, 60.87` — exact match), and **`Smooth SB`** (`28.61, 28.81, 35.79, 32.90` — exact match) confirm $\mathrm{SWD} \equiv \mathcal{W}_2$ to `0.00–0.01`! Yet for **`3MSBM`**, **`DMSB`**, and **`MMFM`**, Table 11a and Table 11d contradict each other catastrophically:
     * **`3MSBM` at 2nd held-out marginal (`t_5`, printed `t_3`):** `SWD = 9.78` (best in Table 4!) vs **$\mathcal{W}_1 = 57.44$** and **$\mathcal{W}_2 = 79.36$** (**8.1× larger than SWD, worst of all 6 methods**, alongside `MMD = 0.85`!).
     * **`DMSB` at 1st held-out marginal (`t_2`):** `SWD = 21.10` vs $\mathcal{W}_1 = 58.79$, $\mathcal{W}_2 = 60.19$ (`2.85×` larger).
     * **`MMFM` at all 4 marginals:** `SWD = (17.51, 23.94, 32.56, 39.98)` vs $\mathcal{W}_2 = (26.42, 29.95, 43.49, 49.96)$.
     * Thus `Table 11a` (`SWD`) and `Table 11b–d` (`MMD, W_1, W_2`) for `3MSBM`, `DMSB`, and `MMFM` **could not have been computed on the same 1D sample distributions** (strongly suggesting disparate runs, mismatched snapshots, or multi-site vs single-site mixing between main Table 4 and Appendix Table 11!).
3. **CRITICAL — Figure 14 (`ablation_study.png`) Contradicts Main Tables 3 & 5 on Both EB-100 and GoM (App. E.6 p. 31 vs Tables 3 & 5 p. 8):**
   * On **EB-100** at the reported $\sigma = 0.1$ (`Appendix.tex:1100`), Figure 14 plots Validation SWD `≈ 0.317` (minimum `0.255` at $\sigma = 0.3$, NOT `0.1`) and Training SWD `≈ 0.112`, contradicting Table 5's `SWD t_1 = 0.48, t_3 = 0.38` (mean `0.43`) and `Rest SWD = 0.36` (**3.2× larger**!).
   * On **GoM** at the reported $\sigma = 0.3$ (`Appendix.tex:916`), Figure 14 plots Validation SWD `≈ 0.201` and Training SWD `≈ 0.034`, contradicting Table 3's validation mean `0.105` (**~2× lower**) and `Rest SWD = 0.05`.
4. **HIGH — Selective Omission of Unfavorable Appendix Results in Prose:**
   * Appendix E.5 (`Appendix.tex:1099`) claims *"3MSBM consistently outperforms the state-of-the-art algorithms in the high-dimensional EB-100 task across all metrics"*, yet in **Table 12c ($\mathcal{W}_1$) & 12d ($\mathcal{W}_2$) at `t_1`**, `3MSBM` (`13.89 / 14.51`) loses to **`MIOFlow` (`13.20 / 13.66`)**, **`DeepRUOT` (`13.45 / 13.64`)**, and **`MMFM` (`13.61` on $\mathcal{W}_1$)**.
   * On **LV `MMD` (Table 9b)**, `3MSBM` at `t_1` scores **`4.33`** (2nd worst of 7 methods, ~`10×` worse than `SBIRR 0.44` and `MMFM 0.52`).
   * On **GoM `MMD` (Table 10b)**, **`MMFM`** (`0.91, 1.20, 0.49, 0.51`) beats `3MSBM` (`3.99, 2.92, 0.87, 0.52`) at **all 4 time points**; `SBIRR` (`0.82, 0.35`) and `Smooth SB` (`0.28`) also beat `3MSBM` at `t_3` and `t_7`.
   * On **BAQ (Table 11c–d)**, `3MSBM` is worst of all 6 methods at the 2nd marginal (`W_1 = 57.44`, `W_2 = 79.36`) and loses to `DeepRUOT` (`10.49`) at the 1st marginal and `Smooth SB` (`24.70 / 28.61`) at the 3rd–4th marginals on $\mathcal{W}_1$.
5. **HIGH — Mathematical & Formula Errors in Proofs, Examples, and Figure 2:**
   * **Unit-spacing assumption ($\Delta t_n = 1$) silently baked into Proposition 3.2:** Appendix B.2 `z_1..z_8` (`Appendix.tex:207–215`) hardcode integer shifts `-3, -4, +3, +4`, assuming uniform unit inter-marginal spacing $t_{n+1} - t_n = 1$ (contradicting Intro's claim of handling *"irregular observations"* without specifying time-reparameterization).
   * **Figure 2 (`dyn_princ.png`) internal formula errors:** Prints `P_k = (P_{k+} - R)^{-1}` (wrong minus sign & missing inverse on `P_{k+}`) and `r_k = P_k (P_{k+} r_{k+} - R \bar{m}_k)` (missing inverse on `P_{k+}`), contradicting Eq. (5).
   * **Closed-form example typos (`Appendix.tex:345, 364–366, 391, 397`):** 3-, 4-, and 5-marginal bridges repeat wrong sign `-18t - 18t_k - 12` (should be `-18t + 18t_k + 12` per Eq. 7 at $t_1=1$), write `(t-1)^2` instead of `(t-t_1)^2`, write `3/(T-2)^2` instead of `3/(T-t)^2` (4-marginal last segment), and write `6t - 6t_1 - 7` instead of `6t - 6t_2 - 7` (5-marginal `t \in [t_1, t_2)`).
   * **Symmetric Cholesky matrix typo (`Methodology.tex:188`, `Appendix.tex:749`):** Writes $L_t = \begin{bmatrix} L_t^{xx} & L_t^{xv} \\ L_t^{xv} & L_t^{vv} \end{bmatrix}$ instead of lower-triangular $\begin{bmatrix} L_t^{xx} & 0 \\ L_t^{xv} & L_t^{vv} \end{bmatrix}$.
   * **Additional proof/equation typos:** Eqs. (4) & (9) integrate $\int_0^1$ instead of $\int_0^T$; Appendix B.1 Eq. (15) writes $-(\sigma^2/2)(t-T)^3$ instead of $-(\sigma^2/3)(t-T)^3$; Appendix B.4 (`lines 518, 545, 575, 586`) has broken telescoping indices and missing conditioning bars in KL factorization; Appendix C (`line 726`) copy-pastes `"mean ODE system, we obtain the following two ODEs"` before listing the 3 **Covariance** ODEs (`line 729–731`).
6. **MEDIUM — Broken Cross-References, Duplicate Labels, Missing Captions & Truncated Prose:**
   * **Duplicate `\label{fig:ablation}`** (`Experiments.tex:158` & `Appendix.tex:1200`): Causes Section 4.5 (p. 9) to print **`"Figure 14 demonstrates..."`** when referring to **Figure 9**!
   * **Duplicate `\label{eq:3margCondaccel}`** (`Methodology.tex:149`, `Appendix.tex:341`, `Appendix.tex:382`).
   * **Copy-pasted table reference (`Appendix.tex:1099`):** EB-100 Section E.5 prints **`"Table 10a demonstrates..."`** (`\ref{tab:GoM_comp_app}`, the GoM table!) right before referencing Table 12.
   * **Mismatched table captions vs table rows:** Tables 2, 9, 10, 11, and 12 ALL omit `DMSB` from their captions despite containing `DMSB` rows; Table 12 caption erroneously includes `Smooth SB` despite `Smooth SB` being absent from Table 12.
   * **Truncated sentence & unnamed dataset in Table 6 (`Experiments.tex:186`):** Ends abruptly with *"...is independent of $N$, and crucially."* Table 6 does not state whether the `773s / 789s / 812s` per-epoch times are on EB-100 or GoM (and `773 s/epoch ≈ 12.9 min/epoch` is puzzling next to the commented-out total training time of `2h 18m` on EB-100 and `0h 34m` on GoM!).
   * **Case-mismatch asset call (`Experiments.tex:24`):** `\includegraphics{Images/GoM_comp.png}` vs disk file `src/Images/gom_comp.png`.
   * **BAQ sample count ambiguity (`Appendix.tex:1012`):** Claims *"a total number of samples of 1000"* on single-site monthly-aggregated hourly PM2.5 (`~672–744` hourly rows/month; `13` months = `~9,500` hourly rows total) without clarifying whether 1,000 is total or resampled per snapshot, nor naming which of the 12 stations was used.
   * **Major hyperparameter/architecture omissions:** Zero ResNet depths/widths/param counts, zero NFE (`K`), zero outer/inner epoch counts, zero metric hyperparameters (SWD projections, MMD kernels/bandwidths), and zero random seeds.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, License, File Tree, AST Check & Dependencies

| Attribute | Verified Value (`panostheo98/3MSBM`) |
| :--- | :--- |
| **GitHub URL** | `https://github.com/panostheo98/3MSBM` (`git remote -v`; matches Paper p. 1 footnote verbatim; HTTP 200) |
| **Branch** | `master` (`origin/master`) |
| **Verified Commit SHA (`HEAD`)** | `8b2c57ea66c7afbef1f3d3c83a7cabe9c8667dc9` (`2026-11-30 16:45:19 -0500`, `"configs"`) |
| **Camera-Ready Historical Commit** | `d4d26614aca55234e504fe605c2f348d26f034e0` (`2025-11-29`, `"final push"`, 4 days after arXiv v2; datasets & `evaluate.py` were added later in `fa66634e` on `2026-11-28`, `Co-Authored-By: Claude Opus 5.5`) |
| **License** | **UNSPECIFIED (No `LICENSE` file anywhere in repository — All Rights Reserved by default).** *Additional legal flag:* unused `dataset/spiral.py:2–3` contains third-party notice `Copyright (C) 2024 Apple Inc. All Rights Reserved.` |
| **Static AST Check (`python3 -B`)** | **16 / 16 `.py` files pass `ast.parse`, 0 syntax errors** |
| **Custom C++/CUDA Extensions** | **None** (`0` `.cu`/`.cpp`/`.c`/`.pyx`/`setup.py` files; pure PyTorch + NumPy + SciPy + POT) |

* **Complete Repository File Tree (16 `.py`, 6 `.yaml`, 1 `.ipynb`, 5 bundled data files = `27 MB`):**
  * **Root:** `train.py` (Hydra + PL trainer), `multimarg_runner.py` (`MomMultiMargSBM` LightningModule), `acceleration.py` (3MBB closed-form acceleration), `mean_ODEs.py` (closed-form segment mean polynomials), `Cov_ODEs.py` (Euler covariance ODE solver), `utils.py` (`get_zs`, `get_coefficients`, `find_ab`, `get_r2` up to 9 points), `evaluator.py` (`SWD`, `W1`, `W2`, `MMD_loss`), `evaluate.py` (re-score/regenerate CLI), `nb.ipynb` (scratch notebook loading a local `/home/ptheodor3/.../traj_3.pt` path), `README.md`, `requirements.txt`, `environment.yml`.
  * **`configs/` (6 YAMLs):** `train.yaml` (base Hydra config) + `experiment/{LV,GoM,BW,EB,EB5}.yaml` (note `EB5.yaml` is an undocumented 5-PC EB variant not reported in the paper).
  * **`data/` (5 bundled data binaries + checksums):** `LV_data.npy`, `GoMvortex_data.npy`, `eb_velocity_v5.npz`, `eb_data.npy`, `dingling_pm25_tensor_trimmed.npy`, `MD5SUMS` (**all 5 MD5 checksums verified matching on disk**), `README.md`.
  * **`dataset/` (6 `.py`):** `get_dataset.py`, `pair_data.py`, `RNA_seq.py`, `Gaussians.py` (unused toy), `spiral.py` (unused Apple-copyrighted toy), `__init__.py`.
  * **`networks/` (2 `.py`):** `get_network.py` (`network_wrapper`), `network.py` (`ResNet`).
* **Dependencies & Portability Risks (`requirements.txt:1–18`, `environment.yml:1–9`):**
  * Tightly pinned to Python `3.10`, `torch==2.4.1` (CUDA 12.1), `torchvision==0.19.1`, **`pytorch-lightning==1.8.5.post0`** (legacy PL 1.x requiring `setuptools<70`), `torchmetrics==1.4.0.post0`, `numpy==1.24.0`, `scipy==1.13.1`, `pandas==2.2.3`, `scikit-learn==1.5.1`, `matplotlib==3.7.0`, `POT==0.9.3`, `hydra-core==1.2.0`, `omegaconf==2.3.0`, `torch-ema==0.3`, `pytorch-warmup==0.2.0`, `prefetch-generator==1.0.3`, `rich==13.7.1`.
  * **Hardcoded CUDA calls (crashes on CPU / Apple Silicon MPS without patching):**
    1. `train.py:79`: `accelerator="gpu"` hardcoded in `pl.Trainer`.
    2. `mean_ODEs.py:11`: `torch.zeros(..., device='cuda')` hardcoded.
    3. `multimarg_runner.py:137`: `timesteps = torch.linspace(..., device='cuda')` hardcoded.
    4. `multimarg_runner.py:190–192`: `torch.tensor(self.interp_{y,z,h}(t), device='cuda')` hardcoded.
    5. `multimarg_runner.py:371`: `torch.cuda.empty_cache()` called unconditionally.

---

### 2.2 Data Acquisition, Loaders, Splits & Alignment Audit (All 4 Paper Datasets + `EB5`)

All 5 data files are committed directly inside `data/` (`MD5SUMS` verified 5/5) — zero external downloads required. **Zero normalization or scaling** is applied to any dataset in `dataset/get_dataset.py` or `dataset/RNA_seq.py` (all models train and evaluate in the raw coordinate space stored in the `.npy`/`.npz` files).

| Dataset (`experiment=`) | Bundled File & Verified MD5 | Actual Tensor Shape & Raw Range | Train Marginals (`dists`) | Val Marginals (`dists_val`) | Verified Stage 2 Code Findings (`file:line`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`LV`** | `data/LV_data.npy` (`aede10bd53d741240d48af8ef698ab76`) | `(9, 50, 2)` float64, `[0.995, 10.158]` (`0` NaNs) | `[0, 2, 4, 6, 8]` (`5 × 50 × 2`) | All `9` (`0..8`) | Matches paper `50` samples/snapshot & even/odd split (`get_dataset.py:23–26`). |
| **`GoM`** | `data/GoMvortex_data.npy` (`438e89598c2c6ef3effcbf30b3b5b95a`) | **`(9, 111, 2)`** float64, `[-1.053, 1.222]` (`0` NaNs) | `[0, 2, 4, 6, 8]` (`5 × 111 × 2`) | All `9` (`0..8`) | **Sample-count mismatch:** Actual file has **`111` samples/marginal** (`999` total), NOT `300` as claimed in Paper App. E.3 (`Appendix.tex:913`)! (`get_dataset.py:19–22`). |
| **`BW` (BAQ)** | `data/dingling_pm25_tensor_trimmed.npy` (`9d8ddbe97270695745de1571f6e4657e`) | `(48, 619)` float64 → sliced `[:25][::2]` = **`(13, 619, 1)`**, `[3.0, 881.0]` (`0` NaNs) | `[0, 1, 3, 4, 6, 7, 9, 10, 12]` (`9 × 619 × 1`) | All `13` (`0..12`), held-out `[2, 5, 8, 11]` | **Station identified:** **Dingling** station PM2.5 (`data/README.md:9`), **`619` samples/month** (NOT `1,000` as Paper App. E.4 claims!). **SEVERE NON-UNIFORM TIME-GRID MISALIGNMENT BUG** (`get_dataset.py:27–32` vs `evaluator.py:111–117`, detailed below). |
| **`EB` (EB-100)** | `data/eb_velocity_v5.npz` (`c47d71150b8008cef8179e341ee308f7`) | `pcs`: `(16819, 100)`, `sample_labels` counts `{0: 2381, 1: 4163, 2: 3278, 3: 3665, 4: 3332}`, `[-14.46, 57.29]` | `[0, 2, 4]` (`3 × 1000 × 100`) | All `5` (`0..4`, `1000` cells each) | **`RNA_seq.py:22, 43` & `get_dataset.py:15–18`:** Splits each snapshot 85/15 via `train_test_split`, **discards the 15% `test_sample` completely unused**, draws `1,000` cells **with replacement** using a fresh `torch.Generator(device='cpu')`, and passes the **exact same 1,000-cell tensors** to both `dists` and `dists_val`. |
| **`EB5`** *(undocumented)* | `data/eb_data.npy` (`2654f5db3d970ffddd9a349225998863`) | `(5, 300, 5)` float64, `[-4.493, 3.869]` | `[0, 2, 4]` (`3 × 300 × 5`) | All `5` (`0..4`) | Undocumented 5-PC EB experiment absent from paper (`get_dataset.py:11–14`, `configs/experiment/EB5.yaml`). |

* **CRITICAL BUG #1 — Non-Uniform Time-Grid Misalignment on `BW` (`get_dataset.py:31–32`, `multimarg_runner.py:59`, `evaluator.py:111–117`):**
  * `dists_val` contains `13` uniformly spaced bi-monthly snapshots (`t_0, t_1, ..., t_{12}`). Omitting `t_2, t_5, t_8, t_{11}` leaves `9` training marginals `[0, 1, 3, 4, 6, 7, 9, 10, 12]` with **alternating physical time gaps `(1, 2, 1, 2, 1, 2, 1, 2)`**.
  * However, `MomMultiMargSBM` sets `self.T = self.num_marginals - 1 = 8` (`multimarg_runner.py:59`) and feeds all `9` training marginals into unit-spaced ($\Delta s \equiv 1$) closed-form formulas (`utils.py:1–18`, `acceleration.py:9–10`, `mean_ODEs.py:13`), pinning `t_0, t_1, t_3, t_4, t_6, t_7, t_9, t_{10}, t_{12}` at model times `s = 0, 1, 2, 3, 4, 5, 6, 7, 8`.
  * At evaluation time, `evaluator.py:111–117` slices the `s ∈ [0, 8]` trajectory **uniformly into 12 equal intervals** (`Δs = 8 / 12 = 2/3`), evaluating training marginals `t_1, t_4, t_7, t_{10}` at `s = 0.667, 2.667, 4.667, 6.667` instead of `s = 1, 3, 5, 7` (off by `1/3` segment!) and held-out marginals `t_2, t_5, t_8, t_{11}` at `s = 1.333, 3.333, 5.333, 7.333` instead of the midpoint `s = 1.5, 3.5, 5.5, 7.5`! Thus **8 of 13 marginals on `BW` are scored at misaligned timestamps**.

---

### 2.3 Model Architecture, Closed-Form Math, Training Loop & Critical Code Bugs

* **Exact Network Architecture & Parameter Counts (`networks/network.py:15–55`, `networks/get_network.py:5–29`):**
  * **Two separate identically sized networks** (`self.fwd_net` and `self.bwd_net`, `multimarg_runner.py:73–74`) — NOT a single network $a_t^\theta$ as Algorithm 1 (`Methodology.tex:218–235`) depicts!
  * Each `ResNet` (`network.py:15–55`) is a **20-hidden-layer residual MLP** (`hidden_dim = 128`, `n_hidden_layers = 20`, `SiLU` activation, `index_dim = 1` concatenating **`torch.log(t)`** at every layer, and **zero-initialized final linear layer** `zero_module` at `line 42`). Note `network_wrapper.forward` (`get_network.py:28`) feeds **`self.opt.T - t`** into `torch.log(t)` (where `opt.T = 5` on LV/GoM/EB/EB5 and `opt.T = 8` on BW, rather than `self.T = num_marginals - 1 = 4, 2, 8`).
  * **Exact analytical parameter counts (omitted from paper):**
    * `BW` (`d = 1`): **`333,442`** per net (`666,884` total for `fwd_net + bwd_net`).
    * `LV` / `GoM` (`d = 2`): **`333,828`** per net (`667,656` total).
    * `EB5` (`d = 5`): **`334,986`** per net (`669,972` total).
    * `EB-100` (`d = 100`): **`371,656`** per net (`743,312` total).
* **Exact Closed-Form 3MBB Verification (`utils.py`, `acceleration.py`, `mean_ODEs.py`, `Cov_ODEs.py`):**
  * Programmatic verification against exact backward Riccati/Lyapunov integration proves `utils.py:1–30` (`get_zs`, `get_coefficients`, `find_ab`) and `mean_ODEs.py:22–41` are **mathematically exact to `1.8e-15`** for unit-spaced segments ($\Delta t = 1$) — confirming that the code is *more accurate* than the paper's buggy Appendix B.2 equations (which swapped $\alpha^{(n)} \leftrightarrow \beta^{(n)}$ at `Appendix.tex:232–233, 378` and introduced sign errors in the 3/4/5-marginal formulas at `lines 345, 368, 391`).
  * `utils.py:33–62` (`get_r2`) hardcodes exact $\lambda_j$ weights for lookahead `i = 1..8+` (up to 9 future points); **no truncation knob `k` exists** to reproduce Section 4.5 / Figs. 8–9.
  * `Cov_ODEs.py:47–106` (`solve_cov`) runs `1,000`-step forward Euler integration per unit segment (`eps = 1e-3`) once at initialization, then fits cubic `scipy.interpolate.interp1d` splines (`multimarg_runner.py:65–68`).
  * `multimarg_runner.py:209–223` (`sample_batch`) allocates `(b, b, D)` Cartesian tensors in `mean_ODEs` and `compute_acceleration` and slices the diagonal `[arange(b), arange(b)]` — mathematically paired on the diagonal, but wasting $O(b^2 D)$ compute/memory (`64×` overhead at `match_batch=64`).
* **CRITICAL BUG #2 — Ground-Truth Marginals Completely Abandoned After Sanity Check (Unanchored Self-Distillation Drift, `multimarg_runner.py:300–349`):**
  * In `compute_coupling` (`lines 300–326`), the `batch` from `val_dataloader` (containing ground-truth `self.marginals`) is ONLY used during the initial sanity check (`if self.direction is None:`, `line 304–305`).
  * For **every training epoch `0, 1, ..., max_epochs - 1`** (`else:`, `lines 306–325`), `compute_coupling` **ignores `batch` completely**, loads `m0 = self.train_data.m[0 or -1]` (which after Epoch 0 is already a **model-generated drifted endpoint** from the prior epoch!), rolls out `mt` via `self.generate(...)`, and then `validation_step` (`lines 334–343`) slices `xs` from `mt` and feeds those **un-anchored model-generated positions** into `reciprocal_proj(xs, vs, iterations)` to build the next epoch's `self.train_data`!
  * Consequently, after Epoch 0's sanity check, **ground-truth training marginals `self.marginals` are NEVER re-injected** (not even the start/end marginal!). On `LV`, `GoM`, `BW`, `HEAD` mitigates this by capping **`max_epochs: 2`** (training `bwd_net` for 1 epoch and `fwd_net` for 1 epoch — only ONE single forward-backward pass!), whereas on `EB` (`max_epochs: 40`), the model iterates 39 times purely on self-generated drifted couplings, directly contradicting Theorem 3.4 & Paper Abstract's claim of preserving marginals throughout training!
* **CRITICAL BUG #3 — EMA Updated Every Step But NEVER Used (`multimarg_runner.py:75–76, 133, 291, 405`, `evaluate.py:70–79`):**
  * `self.fwd_ema` and `self.bwd_ema` (`decay = 0.999`) are updated in `optimizer_step` (`line 405`), but **`average_parameters()` / `copy_to()` is never called anywhere in the entire repository** — all training rollouts, `run_langevin`, `sample`, `evaluate()`, and `evaluate.py` use raw un-averaged weights (and EMA buffers are not even loaded in `evaluate.py`).
* **CRITICAL BUG #4 — Undisclosed Inference-Time Langevin Refinement With Wrong `bwd_net` Velocity Sign & Zero-Init `fwd_net` (`multimarg_runner.py:120–129, 287–298`):**
  * Completely unmentioned in the paper: at sampling/evaluation time, `generate()` runs **`langevin_steps = 30`** Langevin updates on initial velocity `v` using `score = (self.fwd_net(m, t) + self.bwd_net(m, self.T - t)) / self.sigma` (`line 291`), where `m = torch.cat([x, v], dim=-1)`.
  * **Two mathematical bugs in `line 291`:** (i) `bwd_net` was trained on **backward velocities `v_bwd = -v_fwd`** (explicitly negated in `reciprocal_proj` at `lines 278, 282`), yet `run_langevin` passes **un-negated `[x, +v]`** to `bwd_net` instead of `[x, -v]`; (ii) Nelson's second-order score relation divides by `sigma**2`, not `sigma` (partially masked by the adaptive step-size normalization `eps_temp = 2 * (0.15 / score_norm)**2` at `line 293`). Furthermore, during Epoch 0 validation (`direction == 'bwd'`), `fwd_net` is still untrained and identically zero (`zero_module` at `network.py:42`).
* **Additional Undisclosed Training Details & Config Mismatches (`configs/experiment/*.yaml`, `multimarg_runner.py`):**
  * **Inner velocity-burn-in iterations (`multimarg_runner.py:329`):** Runs **`31` or `32`** full `propagate_sde` passes (`iterations = 30` or `31` in `while cntr < iterations:` from `cntr = -1`), **3× more** than Paper Sec. 3.3's *"at most ~10 iterations"* (`Methodology.tex:243`).
  * **NFE & `exp_f` (`configs/experiment/*.yaml`):** Uses `nfe = 1001` (`LV`, `GoM`, `EB`) with `init_nfe = 2001` (`LV`, `GoM`) or `nfe = 4001` (`BW`, `EB5`), and huge dataset repetition `exp_f ∈ {10000, 20000, 30000}` (`17k–193k` gradient steps per single epoch — explaining Table 6's `773–812 s/epoch`!).
  * **Optimizer & LR Scheduler (`multimarg_runner.py:385–401`):** Undisclosed `CosineAnnealingLR(T_max=2000000)` stepped every batch (cycles `>3×` over `EB`'s `6.25M` steps!). `build_optimizer_sched` (`lines 38–46`) is dead code referencing nonexistent `opt.num_itr`.
  * **Hyperparameter divergences vs Paper Appendix E (`HEAD` commit `8b2c57ea`):**
    * `GoM.yaml:9`: `match_batch: 64` (Paper App. E.3: `32`); `max_epochs: 2`.
    * `BW.yaml:15,18`: `sigma: 0.05`, `max_epochs: 2` (Paper App. E.4: `sigma = 0.2`; note original commit `d4d26614` had `sigma = 0.2`).
    * `EB.yaml:11,15,18`: `lr: 2e-4`, `sigma: 0.05`, `max_epochs: 40` (Paper App. E.5: `lr = 1e-4`, `sigma = 0.1`; even original commit `d4d26614` had `lr = 2e-4, sigma = 0.05, microbatch = 256`!).
  * **Missing experiments in repo:** Zero baseline code (`DMSB`, `SBIRR`, `MMFM`, `Smooth SB`, `MIOFlow`, `DeepRUOT`), zero pinned-point ablation `K=1..4` (Figs. 8–9), zero marginal-count/runtime/VRAM profiling scripts (Tables 6–7, Figs. 11–12), zero $\sigma$ sweep script (Figs. 13–14), and zero multi-seed aggregation runner.

---

### 2.4 Evaluation Code Forensic Audit (`evaluator.py`, `evaluate.py`)

* **Metric Definitions Verified (`evaluator.py:12–120`):**
  * **`SWD` (`lines 84, 103–104`):** `ot.sliced.sliced_wasserstein_distance(xs[i], refx[i], n_projections=50, seed=self.seed)` (POT default **`p = 2`**, i.e., **$\mathrm{SWD}_2$** with 50 projections).
  * **`W1` & `W2` (`lines 62–79`):** Exact earth mover's distance via `ot.emd2` on Euclidean (`W1`) and squared-Euclidean (`sqrt(ot.emd2)`, `W2`) cost matrices.
  * **`MMD` (`lines 12–59`):** Multi-scale sum of **`kernel_num = 5`** Gaussian RBF kernels (`kernel_mul = 2.0`, median-heuristic-like mean pairwise squared L2 bandwidth) — NOT normalized by `kernel_num`, so $K(x, x) = 5.0$ and `MMD` spans `[0, 10]`, **explaining Stage 1's observation that LV/GoM MMD values reach `4.33–7.09`!** Note biased estimator includes diagonal $i = j$ terms in `XX` and `YY`.
  * **STAGE 1 ANOMALY #2 100% PROVED BY CODE:** Because `evaluator.py:103–106` computes `SWD` with POT's default `p = 2` ($\mathrm{SWD}_2$) and `W2` with exact `sqrt(ot.emd2(..., M**2))`, on **1D** `BW` (`data_dim = 1`), `SWD_i` and `W2_i` are **mathematically identical** (`|SWD_i - W2_i| < 1e-6`), proving Paper Table 11a (`3MSBM SWD = 9.78`, `DMSB = 21.10`, `MMFM = 17.51`) and Table 11d (`3MSBM W2 = 79.36`, `DMSB = 60.19`, `MMFM = 26.42`) could **not** have been produced from the same `evaluator.py` run!
* **Evaluation Trajectory Extraction & Initial Condition (`multimarg_runner.py:307–311`, `evaluate.py:60–82`):**
  * During training validation, `compute_coupling` evaluates `self.generate(xinit, vinit)` starting from **`self.train_data.m[0/-1]`** (NOT ground-truth `self.marginals` after Epoch 0, and initializing `vinit` from the previous epoch's `reciprocal_proj` rather than `N(0, I)`!).
  * `evaluate.py` (`--run_dir`) supports `--rescore` (re-scoring saved `trajectories/epochXXX_<dir>.pt`) or checkpoint regeneration (reusing saved `x_init, v_init_pre_langevin` when direction matches).
  * `plot_trajectories` (`multimarg_runner.py:417–419`) plots indices `0` and `1` of `mt` (`2*j, 2*j+1`), silently plotting phase-space `(x, v)` on 1D `BW` rather than 2D positions.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2506.10168v2`) | Stage 2 (Verified Repo Reality, `8b2c57ea`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Dataset Sample Counts, Station & Splits** | `GoM`: *"300 samples across 5 train and 4 val times"*; `BAQ`: unspecified single site, *"total number of samples of 1000"*; `EB-100`: `1000` samples, even train / odd val. | All 5 files bundled in `data/` (`MD5SUMS` verified 5/5), zero scaling applied. **`GoMvortex_data.npy`** is **`(9, 111, 2)`** (`111`/marginal, not `300`); **`BW`** is **Dingling** station **`(13, 619, 1)`** (`619`/marginal, not `1,000`); **`EB`** (`RNA_seq.py:22, 43`, `get_dataset.py:17–18`) discards 15% of cells unused, draws `1,000` cells with replacement via unseeded `torch.Generator`, and shares identical draws for `dists` & `dists_val`; extra undocumented `EB5` (`5×300×5`) included. | **HIGH** — Sample counts and `EB` sampling differ from paper prose; zero holdout within training snapshots. |
| **Non-Uniform Time-Grid Misalignment (`BW`)** | Sec. 4.3 & App. E.4 hold out `[t_2, t_5, t_8, t_11]` from 13 bi-monthly snapshots (`gaps = 1,2,1,2,1,2,1,2`) and score SWD/W1/W2/MMD at those exact times (App. Table 11 mislabels headers `t_1, t_3, t_5, t_7`). | `get_dataset.py:31–32` drops `[2,5,8,11]`, leaving 9 marginals that `multimarg_runner.py:59` + `utils.py` place on **uniform integer times `s = 0..8`**, while `evaluator.py:111–117` slices `s ∈ [0, 8]` into **12 uniform steps (`Δs = 2/3`)** — misaligning **8 of 13 marginals** (`t_1, t_2, t_4, t_5, t_7, t_8, t_10, t_11`) by `1/6–1/3` segment! | **CRITICAL (Bug)** — Invalidates `BW` timestamp alignment between training and evaluation. |
| **Marginal Preservation vs Unanchored Coupling Drift** | Abstract, Intro, Alg. 1 & Thm. 3.4 claim *"learns transport maps that preserve intermediate marginals throughout training"* ($\int \mathbb{P}_n^i dv_n = q_n$ at every iterate). | `multimarg_runner.py:304–343`: Ground-truth `self.marginals` is used **ONLY** in initial sanity check (`direction=None`). Every epoch `0..max_epochs-1` ignores `batch`, rolls out from `train_data.m[0/-1]` (previous epoch's drifted endpoint!), and feeds un-anchored generated `xs` back into `reciprocal_proj`. `LV/GoM/BW` cap **`max_epochs: 2`** (1 single bwd+fwd pass!), while `EB` drifts for 40 epochs. | **CRITICAL (Algorithmic)** — Contradicts core theoretical claim of marginal-preserving IMF; causes pure self-distillation drift for `max_epochs > 2`. |
| **Two-Network Alternation, Langevin Velocity Refinement & Unused EMA** | Alg. 1 trains a **single** $a_t^\theta$, runs *"at most ~10"* velocity-burn-in steps, uses **EMA (`0.999`)**, never mentions inference-time Langevin refinement, and omits network size & NFE. | Trains **two** 20-layer `ResNet` MLPs (`fwd_net` + `bwd_net`, `667k–743k` total params, `log(opt.T - t)` time embedding) alternating epochs; runs **`31–32`** `propagate_sde` passes (`line 329`); **`EMA` is updated (`line 405`) but NEVER applied** anywhere; inference runs undisclosed **`langevin_steps = 30`** (`line 291`) with **un-negated `+v` passed to `bwd_net`** (trained on `-v`), dividing by `sigma` instead of `sigma^2`, and querying zero-init `fwd_net` at Epoch 0; `nfe = 1001/4001`, `CosineAnnealingLR(T_max=2M)` undisclosed. | **CRITICAL** — Major undocumented sampling stage with sign bug, dead EMA, and 3× burn-in mismatch. |
| **Closed-Form Math & Hyperparameters** | App. B.2 swaps $\alpha^{(n)} \leftrightarrow \beta^{(n)}$ (`line 232–233, 378`) & has sign errors in 3/4/5-marginal formulas (`lines 345, 368, 391`); App. E reports `GoM BS=32`, `BW σ=0.2`, `EB lr=1e-4, σ=0.1`. | **`utils.py` & `mean_ODEs.py` are mathematically EXACT** to `1.8e-15` (fixing paper Appendix B.2's typos!). Shipped `HEAD` configs diverge: `GoM.yaml` `match_batch=64`, `BW.yaml` `sigma=0.05`, `EB.yaml` `lr=2e-4, sigma=0.05` (even camera-ready commit `d4d26614` had `EB lr=2e-4, sigma=0.05, microbatch=256`). | **HIGH** — Code math fixes paper typos, but shipped hyperparameters diverge from paper text. |
| **Evaluator, 1D `SWD = W_2` Proof & Missing Scripts** | Paper omits SWD projections & MMD kernel; Table 2 contradicts Table 9a (LV); Table 11a (`SWD`) contradicts Table 11d (`W_2`) on 1D `BW`; Fig. 14 contradicts Tables 3 & 5; reports 6 baselines + 5 ablations. | `evaluator.py:12–108` uses POT `SWD_2` (`n_projections=50`), exact `ot.emd2` (`W1`, `W2`), and 5-kernel unnormalized `MMD_loss` (`max=10.0`, explaining `4.3–7.1` values) — **proving 1D `BW` must satisfy `SWD ≡ W2`** (confirming Table 11 is internally corrupted!). **Zero** baseline, pinned-point `K`, runtime/VRAM, $\sigma$-sweep, or 5-seed scripts exist; **no `LICENSE` file**; 5 hardcoded CUDA calls. | **CRITICAL** — Proves Table 11 (`BW`) corruption and blocks direct reproduction of ablations/baselines. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Does DISB Need 3MSBM's Exact Split for a Fair Head-to-Head Comparison? (Shared Pipeline Overlap Check)

* **Shared Pipeline Overlap with Paper 4 (`P01`–`P07`):** **NONE (`0` overlap).**
  * Although 3MSBM evaluates on **Beijing Air Quality (`BW`)** derived from the same UCI archive (`Chen, 2017`) as **`P05_airquality_cond_w96`**, 3MSBM collapses a single station (`Dingling`) and single pollutant (`PM2.5`, `d = 1`) into 13 unordered bi-monthly point clouds (`13 × 619`), discarding all 11 other stations, all other 10 pollutant/weather channels, all hourly trajectory continuity, and all station-month metadata. It therefore has **zero overlap** with `P05_airquality_cond_w96` or any other shared pipeline `P01`–`P07`.
* **Decision for Paper 4:** **NO — DISB should NOT adopt 3MSBM's unpaired `LEAVE_OUT_MARGINAL_INTERPOLATION` split as a core benchmark.**
  * **Paradigm boundary rationale:** DISB (Direct–Inverse Schrödinger Bridge) is a **paired sequential mixed-type tabular / multivariate time-series generator** transporting entire trajectories/windows $X_{1:W}$ with continuous, categorical, and static covariates. By contrast, 3MSBM targets **unpaired cross-sectional population snapshot interpolation** (where individual entity trajectories are unobserved across time, e.g., destructive scRNA-seq). Thus, 3MSBM serves as a **Category D Schrödinger-bridge literature positioning reference** contrasting paired window-level bridges (DISB) against unpaired multi-marginal phase-space bridge matching (`3MSBM`, `DMSB`, `SBIRR`, `MMFM`, `Smooth SB`, `MMSFM`).
  * Only if Paper 4 adds an optional auxiliary cross-sectional trajectory-inference experiment on `LV`, `GoM`, or `EB-100` would matching the even/odd `LEAVE_OUT_MARGINAL_INTERPOLATION` split be necessary for apples-to-apples comparison (and **`BW` must be excluded** due to its broken time-grid alignment).

### 4.2 Q2: Upstream Methodological Flaws Requiring a Clean Variant (If Ever Benchmarked)

If `3MSBM` is ever executed in a clean auxiliary multi-marginal benchmark alongside DISB or other Category D baselines (`DMSB`, `SBIRR`, `MMFM`), **six verified upstream flaws** must be repaired:

1. **Fix Unanchored Coupling Drift (`multimarg_runner.py:306–343`):** Re-anchor observed training marginals `self.marginals` (at least the starting boundary marginal, and for true marginal-preserving multi-marginal IMF, project/couple back to true observed `self.marginals` rather than rolling out un-anchored self-generated endpoints across epochs).
2. **Exclude / Fix `BW` Non-Uniform Time-Grid Misalignment (`get_dataset.py:31–32`, `evaluator.py:111–117`):** Never evaluate unit-spaced `3MSBM` (`Δs = 1`) on non-uniformly omitted snapshots `[2, 5, 8, 11]` sliced uniformly at `Δs = 2/3`. Either use uniform even/odd omission or implement general non-uniform $\Delta t_n$ Riccati coefficients and slice evaluation at exact physical timestamps.
3. **Fix Dead EMA & `run_langevin` Velocity Sign (`multimarg_runner.py:75–76, 290–291, 405`):** Wrap evaluation/sampling inside `with self.ema.average_parameters():`, pass negated velocity `torch.cat([x, -v], dim=-1)` to `self.bwd_net` in `run_langevin` (with `1 / self.sigma**2`), and skip `fwd_net` contribution (or pre-train both directions) before using the two-sided score.
4. **Fix `EB-100` Disjoint Cell Holdout & Seeded Sampling (`RNA_seq.py:22, 43`, `get_dataset.py:17–18`):** Evaluate training-marginal fidelity (`Rest SWD/MMD`) against the held-out 15% `test_sample` cells (currently discarded!) rather than the exact same 1,000-cell training draw, and pass explicit `seed` to both `train_test_split` and `torch.Generator`.
5. **Remove Hardcoded CUDA & Add Multi-Seed Harness (`train.py:79`, `mean_ODEs.py:11`, `multimarg_runner.py:137, 190–192, 371`):** Replace `'cuda'` literals with `opt.device` and run ≥5 explicit seeds computing `mean ± SD` directly from `final_metrics.json` (never copying Paper Tables 2, 9, 11, or Fig. 14).
6. **Legal License Verification:** Because `panostheo98/3MSBM` ships with **no `LICENSE` file** (All Rights Reserved) and contains an Apple-copyrighted `dataset/spiral.py`, do not vendor/redistribute upstream 3MSBM code inside `paper4_repro_bench/models/` without explicit author permission or an upstream open-source license.

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (Cross-Paradigm Boundary Specification)

*(Because 3MSBM solves **unpaired** cross-sectional snapshot interpolation, DISB's paired `WindowAxial` bridge does not apply directly to raw unpaired snapshots without an outer OT/Sinkhorn trajectory coupling step; the table below documents the exact packing contract if DISB is evaluated in a paired-trajectory or OT-coupled auxiliary comparison against 3MSBM.)*

| Dataset | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Continuous Codec & Blockwise Recoupling Grouping | Conditioning Mode (vs. 3MSBM) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`LV` (Lotka-Volterra) & `GoM` (Gulf of Mexico)** *(optional auxiliary)* | `LEAVE_OUT_MARGINAL_INTERPOLATION` (even `{0,2,4,6,8}` observed; odd `{1,3,5,7}` held out; requires paired trajectories or outer multi-marginal OT coupling of snapshots) | `W = 9`; observed mask `m = [1,0,1,0,1,0,1,0,1]` at inference (`m ≡ 1^9` during unconditional paired training) | `p = 0`; `q = 2` continuous (`predator, prey` or `x, y` drifter coords); `D` = normalized snapshot time `t_k / 8 ∈ [0, 1]` | Train-only standardized continuous codec (inverse-mapped to raw physical coordinates for exact `SWD_2`, `W_1`, `W_2`, `MMD` evaluation). Single joint recoupling block `{q_0, q_1}`. | **Paired conditional DISB** (masking odd snapshots) OR **frozen unconditional DISB + Algorithm 11 SMC** conditioning on even snapshots (NOT directly comparable to unpaired snapshot training unless paired with an outer OT coupling loop). |
| **`EB-100` (Embryoid Body scRNA-seq)** *(optional auxiliary)* | `LEAVE_OUT_MARGINAL_INTERPOLATION` (`{0,2,4}` observed, `{1,3}` held out; clean disjoint 85/15 cell holdout at observed times; requires outer OT/3MBB coupling since single-cell snapshots are destructively unpaired) | `W = 5`; `m = [1,0,1,0,1]` at inference | `p = 0`; `q = 100` continuous PCA features; `D` = day midpoint `[1.5, 7.5, 13.5, 19.5, 25.5] / 27` | Train-only per-PC standardization, inverse-mapped to raw 100D PCA space for `SWD_2` / `W_1` / `W_2` / `MMD`. Blockwise recoupling grouped by PC variance tiers (`PC 1–10 \| PC 11–30 \| PC 31–100`). | **OT-coupled paired DISB + Algorithm 11 SMC** on `{0, 2, 4}` (auxiliary boundary experiment only; primary single-cell unpaired trajectory inference is outside Paper 4's core scope). |
| **`BW` (Beijing Air Quality)** | **EXCLUDE 3MSBM's univariate Dingling setup** (broken time-grid alignment & corrupted Table 11); route all Beijing Air Quality evaluation in Paper 4 exclusively through canonical **`P05_airquality_cond_w96`** | `P05`: `W = 96`, `m ≡ 1^{96}` (`460/58/58` station-month holdout) | `P05`: `p = 1` static (`station_id`), `q = 11` continuous (`6` pollutants + `5` meteorology), `D` = calendar/diurnal harmonics | Canonical `P05_airquality_cond_w96` train-only physical codec & evaluator (`J-FTSD`, marginal `W_1`, masked-missing diagnostics). | Canonical `P05` metadata-conditioned DISB (`1` run benchmarks against `Time Weaver`, `CSDI`, `SSSD`, `WaveStitch`). |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`3MSBM, Dataset, Task`) | Verdict | Strict Evidence (`file:line`) & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **`(3MSBM, Lotka-Volterra (LV), 9-Marginal Leave-Out Interpolation — Table 2, Table 9, Fig. 5)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(Linux CUDA GPU; missing-LICENSE legal caveat; cannot reconcile Table 2 vs Table 9a)* | Official code (`train.py`, `multimarg_runner.py`, `evaluate.py`, `evaluator.py`), bundled data (`data/LV_data.npy`, `(9, 50, 2)`, MD5 `aede10bd53d741240d48af8ef698ab76`), and `configs/experiment/LV.yaml` all exist, pass 16/16 AST, and use pure PyTorch + POT (`0` C++/CUDA extensions). Requires documented fixes: (1) Linux CUDA GPU (or patching 5 hardcoded `'cuda'`/`accelerator='gpu'` calls in `train.py:79`, `mean_ODEs.py:11`, `multimarg_runner.py:137, 190–192, 371`); (2) apply unused EMA (`multimarg_runner.py:405`), fix un-negated `+v` velocity sign in `run_langevin` (`line 291`), and wrap a 5-seed runner; (3) note `max_epochs: 2` (`LV.yaml:19`) avoids unanchored drift (`lines 306–343`) and Paper Table 2 contradicts Table 9a on 4/6 models; (4) no `LICENSE` file in repo (All Rights Reserved). |
| **`(3MSBM, Gulf of Mexico (GoM), 9-Marginal Leave-Out Interpolation — Table 3, Table 10, Fig. 6)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(Linux CUDA GPU; missing-LICENSE legal caveat)* | Complete pipeline + bundled `data/GoMvortex_data.npy` (`(9, 111, 2)` vs paper's *"300 samples"*, MD5 `438e89598c2c6ef3effcbf30b3b5b95a`) + `configs/experiment/GoM.yaml` (`match_batch=64` vs paper's `32`, `max_epochs=2`) exist and pass AST. Same CUDA, dead-EMA, `run_langevin` `+v` sign, 5-seed wrapper, and missing-LICENSE caveats as LV. |
| **`(3MSBM, Embryoid Body (EB-100), 5-Marginal 100D PCA Leave-Out Interpolation — Table 5, Table 12, Fig. 7)`** | **`ALMOST_SURELY_REPRODUCIBLE`** *(Linux CUDA GPU; severe unanchored-drift & compute/config caveats)* | Complete pipeline + bundled `data/eb_velocity_v5.npz` (`16,819 × 100`, MD5 `c47d71150b8008cef8179e341ee308f7`) + `configs/experiment/EB.yaml` exist and pass AST. Requires documented fixes/harmonization: (1) harmonize `EB.yaml:11,15` (`lr=2e-4, sigma=0.05`) vs Paper App. E.5 (`lr=1e-4, sigma=0.1`); (2) **`max_epochs: 40`** (`EB.yaml:18`, `6.25M` steps cycling `CosineAnnealingLR(T_max=2M)` 3+ times) triggers **unanchored coupling drift** (`multimarg_runner.py:306–343`) where ground-truth marginals are never re-used after Epoch 0 sanity check; (3) `RNA_seq.py:22, 43` discards 15% of cells unused and reuses identical replacement draws for `dists` & `dists_val`; (4) same CUDA, dead-EMA, `run_langevin` `+v`, 5-seed, and missing-LICENSE caveats. |
| **`(3MSBM, Beijing Air Quality (BW / BAQ), 13-Marginal Univariate PM2.5 — Table 4 & Table 11)`** | **`BLACK_BOX_AVOID`** *(Upstream Non-Uniform Time-Grid Bug & Corrupted 1D Table 11)* | **Two irreconcilable defects:** (1) `get_dataset.py:31–32` drops `[2,5,8,11]` creating alternating physical gaps `(1,2,1,2,1,2,1,2)`, yet `multimarg_runner.py:59` + `utils.py` place all 9 training marginals at uniform integer times `0..8` while `evaluator.py:111–117` slices `[0, 8]` into 12 uniform steps (`Δs=2/3`), misaligning **8 of 13 marginals**; (2) `evaluator.py:103–106` proves 1D `SWD_2 ≡ W_2` identically, making Paper Table 4/11a (`3MSBM SWD = 9.78`) vs Table 11d (`W_2 = 79.36`) mathematically impossible from a single run (plus `BW.yaml:15` sets `sigma=0.05` vs paper's `0.2`, `619` vs `1,000` samples, `max_epochs=2`). |
| **`(3MSBM, All Ablations & Scalability Profiling — Tables 6–7, Figs. 8–14)`** | **`BLACK_BOX_AVOID`** | **Zero implementation in repository:** No lookahead truncation parameter `k` exists in `utils.py:33–62` (Figs. 8–9), no marginal-count timing script (Table 6), no 3MBB-vs-Matching profiler (Table 7), no DMSB runtime/VRAM benchmark (Figs. 11–12), and no $\sigma$-sweep runner (Figs. 13–14, whose curves contradict Tables 3 & 5). |
| **`(External Baselines in Paper Tables 2–5, 9–12 & Figs. 5–7, 11–12: DMSB, SBIRR, MMFM, Smooth SB, MIOFlow, DeepRUOT)`** | **`BLACK_BOX_AVOID`** *(via 3MSBM repo)* | **Zero baseline implementations or wrapper scripts** exist in `panostheo98/3MSBM`. |
