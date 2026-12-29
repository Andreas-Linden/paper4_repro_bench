# Paper Audit: MSBM (`33_msbm`)

* **Paper ID:** `33_msbm` (Category D, Roster #33)
* **Title:** *Multi-Marginal Schrödinger Bridge Matching*
* **arXiv Version Audited:** `arXiv:2510.16587v2` (`stat.ML`, `cs.LG`; v1: `2025-10-18`, v2: `2026-10-04`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repo `https://github.com/bw-park/MSBM` (`main`, commit `e4a30de245923d0172f2a8aa14709e1f9b5e22a4`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2510.16587.pdf`, `src/main.tex`, `src/main.bib`, `src/math.tex`, `src/00README.json`, and `src/Figure/*.pdf`). No GitHub repositories, external websites, or network resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `park2026msbm`).
* **Authors:** Byoungwoo Park, Juho Lee.
* **Emails:** `bw.park@kaist.ac.kr`, `juholee@kaist.ac.kr`.
* **Affiliation:** KAIST (Korea Advanced Institute of Science and Technology).
* **Venue & Formatting Provenance:**
  * Compiled PDF (`2510.16587.pdf`, 26 pages) uses `\usepackage[accepted]{tmlr}` (`main.tex` L43) with camera-ready header **`Published in Transactions on Machine Learning Research (10/2026)`**, OpenReview URL `https://openreview.net/forum?id=AbOuxBMTog` (`main.tex` L80–82), and arXiv margin stamp **`arXiv:2510.16587v2 [stat.ML] 4 Oct 2026`**.
  * `arxiv_meta.xml` lists `published = 2025-10-18T17:21:19Z`, `updated = 2026-10-04T17:51:00Z`, primary category `stat.ML`, secondary category `cs.LG`, with no `arxiv:comment` or `arxiv:journal_ref`. Notably, the `arxiv_meta.xml` `<summary>` omits the final sentence of the compiled PDF abstract (`"Code is available at https://github.com/bw-park/MSBM."`).
* **Paper-Claimed Code, Baseline & Dataset URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Code (Abstract, p. 1, `main.tex` L91):** `https://github.com/bw-park/MSBM` (no license stated in paper).
  * **OpenReview Forum (Page 1 Header, `main.tex` L82):** `https://openreview.net/forum?id=AbOuxBMTog`.
  * **Baseline & Processed-Data Repositories (Appendix C, pp. 24–25, `main.tex` L1116–1120):**
    * `DMSB` (Chen et al., 2023): `https://github.com/TianrongChen/DMSB` *(paper notes MIT license)*
    * `TrajectoryNet` (Tong et al., 2020): `https://github.com/KrishnaswamyLab/TrajectoryNet` *(paper notes Non-Commercial License Yale Copyright)*
    * `SBIRR` (Shen et al., 2024): `https://github.com/YunyiShen/SB-Iterative-Reference-Refinement` *(no license stated)*
    * `NLSB` (Koshizuka & Sato, 2022): `https://github.com/take-koshizuka/NLSB` *(paper notes MIT license)*
    * *(Note: No URL is listed for `OT-CFM`, `WLF-SB`, `MIOFlow`, `Neural SDE`, `IPF (GP)`, `IPF (NN)`, `SB-FBSDE`, or `Metric Flow Matching` [Kapusniak et al., 2024], from which CITE/MULTI baseline numbers are copied.)*

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **MSBM (Multi-Marginal Schrödinger Bridge Matching)** solves the **dynamic multi-marginal Schrödinger Bridge problem (`mSBP`)** for **unpaired population-level cross-sectional snapshots** $\{\rho_{t_i}\}_{i=0}^k$ observed at $k+1$ discrete timestamps $\mathcal{T} = \{t_0, t_1, \dots, t_k\}$ ($0 = t_0 < t_1 < \dots < t_k = T$) in continuous Euclidean state space $\mathbf{X}_t \in \mathbb{R}^d$ (NOT longitudinal paired panel/window time series!).
  * Specifically, MSBM minimizes $\mathrm{KL}(\mathbb{P} \mid \mathbb{Q})$ over continuous path measures $\mathbb{P} \in \mathcal{P}(C([0, T], \mathbb{R}^d))$ subject to marginal constraints $\mathbb{P}_{t_i} = \rho_{t_i}$ for all $t_i \in \mathcal{T}$, relative to a Markov reference SDE $d\mathbf{X}_t = f_t(\mathbf{X}_t)\,dt + \sigma\,d\mathbf{W}_t$ (Brownian motion $f_t \equiv 0$ in practice).
  * **Mixed-Type / Tabular Handling:** **None.** Strictly continuous $\mathbb{R}^d$ coordinates (2D synthetic or 5-dim / 100-dim PCA projections of scRNA-seq gene expression counts). No categorical variables, static entity covariates, missing-value masks, or entity IDs.
* **Algorithm — Local-Interval Multi-Marginal IMF with Shared Global Drift Parameterization (Sections 3–4, Algorithm 1, Eq. 21):**
  * Extends 2-marginal Iterative Markovian Fitting (IMF / DSBM: Shi et al., 2024; Peluchetti, 2023) to $k+1$ marginals by defining multi-marginal reciprocal projection $\mathcal{R}^{\texttt{mm}}(\mathbb{P}, \mathcal{T}) = \mathbb{P}_{\mathcal{T}} \prod_{i=1}^k \mathbb{Q}_{|t_{i-1}, t_i}$ (Prop. 2) and multi-marginal Markov projection $\mathcal{M}^{\texttt{mm}}(\Pi, \mathcal{T})$ (Prop. 3).
  * To prevent intermediate-marginal drift/error accumulation of naive global-endpoint IMF (Fig. 1 Left), MSBM decomposes `[0, T]` into $k$ local sub-intervals $\mathcal{T}_i = \{t_{i-1}, t_i\}$ and runs **parallel local IMF** over each sub-interval while sharing a **single global neural forward drift $v_\theta(t, \mathbf{x})$** and **single global neural backward drift $u_\phi(t, \mathbf{x})$** across all $t \in [0, T]$:
    $$\tilde{\mathcal{L}}(\theta) = \sum_{i=1}^k \mathcal{L}(\theta, \mathcal{T}_i, \Pi_{\mathcal{T}_i}), \qquad \tilde{\mathcal{L}}(\phi) = \sum_{i=1}^k \mathcal{L}(\phi, \mathcal{T}_i, \Pi_{\mathcal{T}_i}),$$
    where each local bridge-matching loss regresses $v_\theta(t, \mathbf{X}_t)$ onto $\sigma^2 \nabla \log \mathbb{Q}_{t_i \mid t}(\mathbf{X}_{t_i} \mid \mathbf{X}_t)$ (and symmetrically $u_\phi$ backward onto $\sigma^2 \nabla \log \mathbb{Q}_{t \mid t_{i-1}}(\mathbf{Y}_t \mid \mathbf{Y}_{t_{i-1}})$) under cached local couplings $\Pi_{\mathcal{T}_i}$ updated via local backward/forward SDE simulation at each of $N$ outer IMF iterations (Algorithm 1, p. 7).
  * **Forward Trajectory Inference (Algorithm 2, p. 7):** Given test/initial samples $\mathbf{X}_0 \sim \rho_0$, integrates the learned forward SDE $d\mathbf{X}_t^\star = [f_t + v_{\theta^\star}(t, \mathbf{X}_t^\star)]\,dt + \sigma\,d\mathbf{W}_t$ over $[0, T]$ (or from $\rho_{t_{i-1}}$ over $[t_{i-1}, t_i]$ for 1-step-ahead benchmarks).
* **Backbone Architecture & Parameter Counts (Appendix C, pp. 24–25):**
  * Forward ($v_\theta$) and backward ($u_\phi$) controls use the **residual MLP networks from DMSB** (Chen et al., 2023) across all datasets; exact layer widths, depths, activations, and time embeddings are not written in the paper.
  * **Reported Parameter Counts:**
    * `Petal` & `EB (100-dim)`: **`~1.28M`** total parameters (matching DMSB).
    * `hESC (5-dim)`: **`~24k`** total parameters (matching SBIRR).
    * `EB (5-dim)`, `CITE (5/100-dim)`, `MULTI (5/100-dim)`: **Not reported** (prose states same residual network type as DMSB / EB 5-dim).
* **Optimization, Hyperparameters & NFE (Appendix C & Table 5, p. 25):**
  * **Optimizer:** Adam with EMA (`decay = 0.999`), batch size `256` across all datasets.
  * **Training schedule (`N` outer IMF iterations × `S` inner steps, Table 5):**
    * `Petal`: LR `1e-3`, `N=20`, `S=1,000`, `# Discretization = 30`, `T = 4`.
    * `hESC`: LR `1e-3`, `N=100`, `S=1,000`, `# Discretization = 30`, `T = 5`.
    * `EB (100-dim)`: LR `2e-4`, `N=10`, `S=1,000`, `# Discretization = 100`, `T = 4`.
    * `EB (5-dim)`: LR `2e-4`, `N=3`, `S=50,000`, `# Discretization = 100`, `T = 4`.
    * `CITE (5/100-dim)` & `MULTI (5/100-dim)`: LR `1e-4`, `N=50`, `S=2,000`, `# Discretization = 100`, `T = 3`.
  * **Inference NFE:** Equal to the SDE discretization step count (Table 5 lists `30` for Petal/hESC and `100` for EB/CITE/MULTI, though it is ambiguous whether `# of Discretization` is per interval or total over `[0, T]`).
  * **Critical Omitted Hyperparameters:** Diffusion scale **`σ`** (never stated for ANY dataset!), base drift $f_t$, initial coupling choice (independent vs minibatch OT), SDE solver scheme (Euler-Maruyama vs Heun), exact timestamp grids $\mathcal{T}$ vs Table 5's $T$, network dimensions, cache size, and random seeds.
* **Conditioning, Length & Extrapolation Contract:**
  * Operates on continuous physical time $t \in [0, T]$ anchored at a fixed finite set of marginal snapshot times $\mathcal{T}$; naturally evaluates continuous-time **interpolation** at held-out intermediate timestamps $t_i \in (0, T)$ (leave-one-timepoint-out). Does **NOT** model variable-length multivariate time-series sequences, lags/autocorrelations beyond 1st-order Markov dynamics in $\mathbf{X}_t$, static entity conditioning, or prospective extrapolation beyond $T$.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (8 Numbered Tables Total: 4 Main Body + 4 Appendix)

All 8 numbered tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (**8 CSV files, 40 total data rows; all cells verified programmatically against `main.tex` with 0 mismatches**):

| Table # | CSV File | PDF Location | LaTeX Label | Rows | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 6.2, p. 10 | `tab:hESC` | 3 | Main-body 5-dim `hESC`: $\mathcal{W}_2 \downarrow$ at $t_1, t_3$ + Runtime (h) for `DMSB`, `SBIRR`, `MSBM`. Prints MSBM $t_1 = \mathbf{1.09}$ (contradicts Table 7's `1.083 ± 7e-3`!). Undefined `*` on SBIRR `0.36 (0.38)*`. |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 6.2, p. 10 | `table:RNAsc-NLSB` | 5 | Main-body 5-dim `EB`: $\mathcal{W}_1 \downarrow$ at $t_1..t_4$ & Mean for `NLSB`, `IPF (GP)`, `IPF (NN)`, `SB-FBSDE`, `MSBM`. Prints `IPF (NN)` $t_1 = \mathbf{0.74}$ (contradicts Table 8's `0.73`!). |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 6.2, p. 11 | `table:RNAsc-DMSB` | 3 | Main-body 100-dim `EB`: `MMD` $\downarrow$ & `SWD` $\downarrow$ (`Full`, $t_1, t_2, t_3$) for `NLSB`, `DMSB`, `MSBM`. Prints MSBM `SWD Full = 0.11` (contradicts Table 6's `0.129 ± 3e-3`!) and truncates `0.049→0.04`, `0.1895→0.18`, `0.1772→0.17`, `0.1997→0.19`. |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | Sec. 6.2, p. 11 | `table:cite-multi` | 4 | 5-dim & 100-dim `CITE` / `MULTI` leave-one-timepoint-out $\mathcal{W}_1 \downarrow$ (`mean±SD`) + CITE 100-dim RTX 3090 Runtime (h) for `OT-CFM`, `WLF-SB`, `DMSB`, `MSBM`. |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | App. C, p. 25 | `table:training_hyperparameters` | 8 | Training hyperparameters (LR, `N`, `S`, `# of Discretization`, Batch Size, `T`) across datasets. Verbatim typos: **`MUITI(5-dim)`** and duplicate **`MULTI(5-dim)`** (missing `MULTI(100-dim)`). Omits $\sigma$ and architecture specs. |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | App. C, p. 25 | `table:RNAsc-DMSB_appx` | 4 | Full 3-seed `100-dim EB` (`MMD` & `SWD`): adds `MIOFlow` and MSBM `± SD`. Reveals `SWD Full = 0.129±3e-3` (vs Table 3's `0.11`) and `MMD t1 = 0.049±3e-2` (still bolded despite `> DMSB 0.04`!). |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | App. C, p. 25 | `tab:hESC_appx` | 4 | Full 3-seed `5-dim hESC` ($\mathcal{W}_2$ & Runtime): adds `TrajectoryNet` and MSBM `± SD` (`1.083±7e-3`, `1.304±3e-2`, `0.09±1e-2`). |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | App. C, p. 26 | `table:RNAsc-NLSB_appx` | 9 | Full 3-seed `5-dim EB` ($\mathcal{W}_1$): adds `Neural SDE`, `TrajectoryNet`, `OT-CFM`, `WLF-SB` and MSBM `± SD`. Contains `IPF (NN) t1 = 0.73`, impossible `OT-CFM†` (2022) citation footnote, and broken bold/blue highlights. |

* **Best (Bold/Highlighted) & Second-Best (Blue in App. Tables 6–8) Highlights Recorded:**
  * **Table 1 & Table 7 (`hESC`):** `SBIRR` best at $t_1$ (`1.08`), `MSBM` best at $t_3$ (`1.30` / `1.304±3e-2`) and Runtime (`0.09` h vs `0.36 (0.38)*` SBIRR, `15.54` DMSB).
  * **Table 2 & Table 8 (`EB 5-dim`):** `SB-FBSDE` best at $t_1$ (`0.56`); `MSBM` best at $t_2$ (`0.73`), $t_3$ (`0.72`), $t_4$ (`0.73`), and `Mean` (`0.71`). *(Table 8 erroneously also bolds `WLF-SB` `0.75` at $t_4$ and colors `WLF-SB` `0.79` blue instead of `OT-CFM` `0.76` at $t_2$.)*
  * **Table 3 & Table 6 (`EB 100-dim`):** `MSBM` bold on `MMD Full` (`0.02` / `0.018`), `MMD t1` (`0.04` / `0.049` [sic!]), `MMD t2` (`0.04` / `0.038`), `SWD Full` (`0.11` / `0.129`), `SWD t1` (`0.18` / `0.1895`), `SWD t2` (`0.17` / `0.1772`); `DMSB` bold on `MMD t1, t2, t3` (`0.04`) and `SWD t3` (`0.18` vs MSBM `0.19` / `0.1997`).
  * **Table 4 (`CITE` / `MULTI`):** `WLF-SB` best on `CITE 5-dim` (`0.80±0.02` vs MSBM `0.87±0.05`); `OT-CFM` best on `CITE 100-dim` (`45.39±0.42` vs MSBM `45.93±0.37`); `MSBM` best on `MULTI 5-dim` (`0.91±0.22`), `MULTI 100-dim` (`54.75±6.21`), and Runtime (`0.08` h vs `0.51` WLF-SB, `2.16` DMSB).

#### Compiled Figures (4 Figures Total; 4 Unique PDF Assets, 0 Unused)

Full per-figure audit (separating Caption/Text Claims vs direct `read_file` Plot-Read Observations and vector-calibrated numeric tables for Figure 3) is documented in [`figures_paper.md`](figures_paper.md):
* **Figure 1 (p. 7, `semicircle.pdf`):** 2D 4-cluster U-path toy comparing `Naïve` multi-marginal SBM vs `MSBM` (bundled with Algorithms 1 & 2).
* **Figure 2 (p. 9, `petal_plot.pdf`):** 2D Petal qualitative trajectories (`MIOFlow`, `DMSB`, `MSBM`, `Ground Truth` [raw PDF typo `Groud Truth` patched via `overpic`]).
* **Figure 3 (p. 10, `petal_distance.pdf`):** **Empirical $\mathcal{W}_2$ and `MMD` line plots** across $t_0..t_4$ (`DMSB`, `MIOFlow`, `MSBM` — vector-calibrated to `< 1.3e-9` precision in `figures_paper.md`, revealing DMSB beats MSBM at $t_3$ and $t_0$!).
* **Figure 4 (p. 11, `rnasc_plot.pdf`):** 2D PC1–PC2 qualitative trajectories on 100-dim `EB` (`DMSB`, `MSBM`, `Ground Truth` [raw PDF typo `Groud Truth` patched via `overpic`]).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (1 Toy + 1 Synthetic + 4 Real scRNA-seq Datasets; 7 Tabulated Benchmark Configurations)

| Dataset | Type | State Dim ($d$) | Snapshots ($\mathcal{T}$) | Paper Description & Claimed Source | Tasks & Tables/Figs |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **4-Cluster U-Path ("semicircle")** | Synthetic Toy | 2 | 4 ($t_0..t_3$) | Undocumented 4-corner 2D cluster toy (`Figure/semicircle.pdf`) | Naive SBM vs MSBM sanity check (Fig. 1) |
| **Petal** | Synthetic | 2 | 5 ($t_0..t_4$; $T=4$) | Bifurcating/re-merging 4-petal synthetic population dynamics (MIOFlow, Huguet et al., 2022; setup from DMSB) | Full trajectory rollout from $\rho_{t_0}$ (Figs. 2–3) |
| **hESC** | Real scRNA-seq | 5 (PCA) | 6 raw (0, 12, 24, 36, 72, 96h); drops final point → 5 ($t_0..t_4$; Table 5 lists $T=5$!) | Human embryonic stem cell differentiation (Chu et al., 2016); preprocessed via TrajectoryNet, inherited from SBIRR repo | Train on $\{t_0, t_2, t_4\}$, interpolate held-out $\{t_1, t_3\}$ (Tables 1, 7) |
| **EB (5-dim)** | Real scRNA-seq | 5 (PCA) | 5 ($t_0$:0–3d, $t_1$:6–9d, $t_2$:12–15d, $t_3$:18–21d, $t_4$:24–27d; $T=4$) | Embryoid body differentiation (Moon et al., 2019); preprocessed via TrajectoryNet, protocol from NLSB | Train/test split $\rho^{\texttt{tr}}_\mathcal{T}/\rho^{\texttt{te}}_\mathcal{T}$; 1-step rollout $\rho^{\texttt{te}}_{t_{i-1}} \to \hat{\rho}_{t_i}$ (Tables 2, 8) |
| **EB (100-dim)** | Real scRNA-seq | 100 (PCA) | 5 ($t_0..t_4$; $T=4$) | Same EB dataset in 100-dim PCA space; inherited from TrajectoryNet, protocol from DMSB (`85%/15%` train/test split) | `Full` (all 5 times) + leave-one-out ($t_1, t_2, t_3$ held out); rollout from $\rho^{\texttt{te}}_{t_0}$ (Tables 3, 6; Fig. 4) |
| **CITE-seq (CITE)** | Real scRNA-seq | 5 & 100 (PCA) | 4 ($T=3$, exact timestamps unstated) | Multimodal single-cell CITE-seq (Burkhardt et al., 2022); protocol from OT-CFM (Tong et al., 2023/2024) | Leave-one-timepoint-out interpolation (`W1` from $\rho^{\texttt{te}}_{t_{i-1}}$) + 100-dim runtime (Table 4) |
| **Multiome (MULTI)** | Real scRNA-seq | 5 & 100 (PCA) | 4 ($T=3$, exact timestamps unstated) | Multimodal single-cell Multiome (Burkhardt et al., 2022); protocol from OT-CFM (Tong et al., 2023/2024) | Leave-one-timepoint-out interpolation (`W1` from $\rho^{\texttt{te}}_{t_{i-1}}$) (Table 4) |

#### Data Preprocessing, Normalization & Scaling

* **PCA & External Preprocessed Artifacts:** Paper states hESC and EB follow TrajectoryNet's preprocessing pipeline and are projected via PCA to 5-dim or 100-dim, directly **inheriting pre-processed files** from `TrajectoryNet` (for Petal, EB 5-dim, EB 100-dim) and `SBIRR` (for hESC). For CITE and MULTI, the paper cites OT-CFM (Tong et al., 2023/2024) without stating where preprocessed files come from, how many cells exist per timestamp, whether PCA is fit on train-only vs all cells/timestamps (major potential global PCA leakage!), or whether any additional rescaling/whitening is applied.

#### Split Topology & Authors' Exact Motivation

Because scRNA-seq measurements are destructive (each cell is observed once at a single snapshot $t_i$, never tracked longitudinally), all datasets are **unpaired cross-sectional snapshot populations** rather than paired time series. Across the 6 benchmarks, the paper mixes **three distinct split topologies** (inherited verbatim from upstream baselines):

1. **`NO_HOLDOUT_POPULATION` / Unspecified Sample Split — `Petal` (Figs. 2–3):**
   * *Claimed protocol:* Follows DMSB (Chen et al., 2023) on 5 snapshots $t_0..t_4$, simulating forward from $\rho_{t_0}$ and evaluating $\mathcal{W}_2$ and `MMD` at $t_0..t_4$. No cell/sample train/test split ratio is documented in text (yet Fig. 3 has non-zero $t_0$ error `~0.10` W2, implying either a separate test draw or empirical resampling).
   * *Authors' motivation:* Synthetic bifurcation-and-merge benchmark mimicking cellular differentiation where ground-truth visual trajectories can be directly inspected.
2. **Held-Out Intermediate Timestamp Interpolation (`LEAVE_TIMEPOINT_OUT`) — `hESC` (Tables 1, 7), `EB 100-dim` ($t_1, t_2, t_3$, Tables 3, 6), `CITE` & `MULTI` (Table 4):**
   * *Claimed protocol:*
     * `hESC`: Drops final snapshot ($t_5 = 96$h, misprinted as $t_6$ in text), trains on 3 snapshots $\mathcal{T} = \{t_0, t_2, t_4\}$, and evaluates $\mathcal{W}_2$ on the 2 completely unseen intermediate timestamps $\mathcal{T}_{\texttt{test}} = \{t_1, t_3\}$ by simulating forward from $\rho_{t_0}$ (whether $\rho_{t_0}$ is train or a held-out cell subset is unstated).
     * `EB (100-dim)`: Splits cells `85% / 15%` into train/test subsets (`main.tex` L1116), and evaluates BOTH `Full` (all 5 training snapshots available) and leave-one-timepoint-out ($t_1, t_2,$ or $t_3$ omitted from training), rolling out from test $\rho^{\texttt{te}}_{t_0}$ to compute `MMD` and `SWD` against $\rho^{\texttt{te}}_{t_i}$.
     * `CITE` & `MULTI`: Leave-one-timepoint-out across intermediate timestamps (train on all marginals except $t_i$, evaluate $\mathcal{W}_1$ between $\rho^{\texttt{te}}_{t_i}$ and $\hat{\rho}_{t_i}$ simulated from $\rho^{\texttt{te}}_{t_{i-1}}$ — note Table 4 caption specifies simulating from $\rho^{\texttt{te}}_{t_{i-1}}$ whereas Sec. 6.2 prose does not state which timepoints are averaged or whether cell-level train/test splitting is also applied).
   * *Authors' motivation:* Tests whether learned continuous-time dynamics genuinely interpolate unobserved biological developmental stages rather than memorizing observed snapshots.
3. **Cell-Level Random Split Across All Timestamps (`ENTITY_HOLDOUT` at cell level, 1-step-ahead) — `EB (5-dim)` (Tables 2, 8) & `EB (100-dim) Full` (Tables 3, 6):**
   * *Claimed protocol:* Divides cells at every timestamp into train/test subsets $\rho^{\texttt{tr}}_\mathcal{T} / \rho^{\texttt{te}}_\mathcal{T}$ (ratio `85%/15%` stated only for 100-dim EB; unstated for 5-dim EB, deferred to NLSB). Trains on all 5 training snapshots $\rho^{\texttt{tr}}_\mathcal{T}$. For `EB 5-dim`, computes $\mathcal{W}_1$ between test $\rho^{\texttt{te}}_{t_i}$ and $\hat{\rho}_{t_i}$ simulated 1 step forward from the *previous* test snapshot $\rho^{\texttt{te}}_{t_{i-1}}$ (Tables 2 & 8 captions); for `EB 100-dim Full`, simulates all the way from $\rho^{\texttt{te}}_{t_0}$.
   * *Authors' motivation:* Strict protocol parity with NLSB (Koshizuka & Sato, 2022) for 5-dim EB and DMSB (Chen et al., 2023) for 100-dim EB so copied baseline numbers can be compared directly.

#### Evaluation Protocol, Baselines & Compute

* **Metrics:**
  * $\mathcal{W}_1$ (1-Wasserstein / Earth Mover's Distance) on `EB 5-dim`, `CITE`, `MULTI`.
  * $\mathcal{W}_2$ (2-Wasserstein Distance) on `Petal`, `hESC`.
  * `MMD` (Maximum Mean Discrepancy) on `Petal`, `EB 100-dim`.
  * `SWD` (Sliced-Wasserstein Distance) on `EB 100-dim`.
  * **Major omissions:** Zero metric formulas, kernel bandwidths (`MMD`), slice/projection counts (`SWD`), exact vs Sinkhorn OT solver parameters (`W1`/`W2`), or evaluation sample sizes are specified in the paper.
* **Copied vs. Re-Run Baselines:**
  * Almost ALL baseline results are **copied directly from prior papers** (tagged `†` / `‡`): `DMSB` & `SBIRR` & `TrajectoryNet` on hESC from Shen et al. (2024); `Neural SDE`, `TrajectoryNet`, `IPF (GP)`, `IPF (NN)`, `SB-FBSDE`, `NLSB` on EB 5-dim from Koshizuka & Sato (2022); `WLF-SB` on EB 5-dim from Neklyudov et al. (2023b); `NLSB`, `MIOFlow`, `DMSB` on EB 100-dim from Chen et al. (2023); `OT-CFM` & `WLF-SB` on CITE/MULTI from Kapusniak et al. (2024).
  * Only `DMSB` on CITE/MULTI (Table 4, untagged) and `WLF-SB`/`DMSB` runtimes on CITE 100-dim (RTX 3090) and `MIOFlow`/`DMSB` on Petal (Figs. 2–3) appear to have been run by the authors.
* **Hardware, Replicates & Seeds:**
  * **Hardware (Appendix C, p. 25):** Single **NVIDIA A6000** for Petal, hESC, EB (5-dim & 100-dim) (`< 1 hour` each); single **NVIDIA RTX 3090** for CITE and MULTI (and CITE 100-dim runtime comparison: MSBM `0.08` h vs WLF-SB `0.51` h vs DMSB `2.16` h). Note hESC runtime (`0.09` h on A6000) is compared directly in Tables 1 & 7 against copied runtimes (`DMSB 15.54h`, `SBIRR 0.36h`) from Shen et al. (2024) on potentially different hardware!
  * **Replicates:** Section 6 & Appendix C claim **3 independent runs with different random seeds**; however, **zero random seeds** are reported anywhere in the paper, and Table 4's `± SD` on CITE/MULTI (`±6.21` on MULTI 100-dim!) could reflect either across-seed SD or across-left-out-timepoint SD (as in Kapusniak et al., 2024).

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **Severe Main-Body vs. Appendix Table Contradictions & Truncation Errors (Tables 1–3 vs. Tables 6–8):**
   * **EB 100-dim `SWD Full` contradiction (`> 6 SD` apart):** Main Table 3 (p. 11) reports MSBM `SWD Full = 0.11`, whereas Appendix Table 6 ("Full results over 3 different seeds", p. 25) reports **`0.129 ± 3e-3`** (which rounds to `0.13`, NOT `0.11`!).
   * **Systematic floor-truncation instead of rounding in Table 3 vs. Table 6:** Table 3 prints MSBM `MMD t1 = 0.04` (bolded tie with DMSB `0.04`), `SWD t1 = 0.18`, `SWD t2 = 0.17`, `SWD t3 = 0.19`, whereas Table 6 gives **`0.049 ± 3e-2`** (`0.05`, worse than DMSB `0.04`, yet still bolded in Table 6!), **`0.1895 ± 1e-2`** (`0.19`), **`0.1772 ± 2e-3`** (`0.18`), and **`0.1997 ± 4e-3`** (`0.20`).
   * **hESC rounding contradiction (Table 1 vs. Table 7):** Table 1 prints MSBM $t_1 = \mathbf{1.09}$, whereas Table 7 reports **`1.083 ± 7e-3`** (which rounds to `1.08`, tying SBIRR!).
   * **EB 5-dim baseline mismatch (Table 2 vs. Table 8):** `IPF (NN)` at $t_1$ is printed as **`0.74`** in Table 2 (p. 10) vs **`0.73`** in Table 8 (p. 26).
2. **Core Theoretical Subtlety / Error in Corollary 6's Continuity Hypothesis (Section 4, pp. 7–8 & Appendix B.5):**
   * For a 1st-order Markov reference $\mathbb{Q}$ (Brownian motion), `mSBP` with fixed marginals $\{\rho_{t_i}\}$ decouples into $k$ pairwise local SBs glued as a Markov chain, **BUT** its exact optimal drift $v^\star(t, \mathbf{x}) = \sigma^2 \nabla \log \overrightarrow{\Psi}(t, \mathbf{x})$ generically has **discontinuous jumps (kinks)** at every active intermediate timestamp $t_i$ because $\overrightarrow{\Psi}(t_i^-, \mathbf{x}) = \Psi_i(\mathbf{x})\overrightarrow{\Psi}(t_i^+, \mathbf{x})$ (e.g., 90° velocity turns at $t_1, t_2$ in Figure 1!).
   * Corollary 6 assumes $\lim_{t \uparrow t_i} v^i(t, \mathbf{x}) = v^{i+1}(t, \mathbf{x})$ and Proof B.5 claims sample-path continuity and $\mathrm{KL}(\mathbb{P} \mid \mathbb{Q}) < \infty$ hinge on drift continuity — both mathematically inaccurate (piecewise-continuous bounded drifts already yield continuous SDE sample paths with finite KL via Girsanov, and enforcing global neural continuity $v_\theta(t, \mathbf{x})$ across $t_i$ imposes an implicit smoothing regularization rather than exact optimality).
   * Likewise, Appendix A Proof of Theorem A.2 (`main.tex` L925) erroneously asserts $\Psi_i$ *"transitions smoothly"* at $t_i$ (ignoring the multiplicative jump in $\overrightarrow{\Psi}$ and $\overleftarrow{\Psi}$ even though their product $\rho_t = \overrightarrow{\Psi}\overleftarrow{\Psi}$ is continuous).
3. **Multiple Mathematical Equation Errors in Main Text & Proofs:**
   * **Eq. (7) (p. 4, `main.tex` L254):** Writes $v^\star(t, \mathbf{x}) = \frac{\sigma^2}{T - t}(\mathbb{E}_{\mathbb{Q}_{T \mid t}}[\mathbf{X}_T \mid \mathbf{X}_t = \mathbf{x}] - \mathbf{x})$ — contains **two errors**: (i) spurious $\sigma^2$ factor (cancels against $1/\sigma^2$ in Brownian score $\nabla \log \mathbb{Q}_{T \mid t}$), and (ii) wrong expectation measure $\mathbb{Q}_{T \mid t}$ instead of $\Pi_{T \mid t}$ (under Brownian $\mathbb{Q}_{T \mid t}$, $\mathbb{E}[\mathbf{X}_T \mid \mathbf{X}_t = \mathbf{x}] - \mathbf{x} \equiv 0$ identically!).
   * **Eq. (37) (`eq:fokker-planck-equation_appx`, p. 19, `main.tex` L933):** Prints **`-\frac{\sigma^2}{2}\sigma^2 \Delta \rho = 0`** (spurious extra $\sigma^2$, i.e. $\sigma^4/2$ instead of $\sigma^2/2$).
   * **Backward-time indexing inconsistency:** Eq. (16) (p. 6) uses reversed time $T - t$ in $-f_{T-t}(\mathbf{Y}_t^\star)$, but Eq. (17) (`main.tex` L378) indexes $u^\star(t, \mathbf{y})$ with forward-time intervals $\mathbf{1}_{(t_{i-1}, t_i]}(t)$ and $\mathbb{Q}_{t \mid t_{i-1}}$; similarly Eq. (32b) (`main.tex` L904) drops $T - t$ in $\nabla \log \overleftarrow{\Psi}(t, \overleftarrow{\mathbf{X}}_t)$.
   * **Appendix A & B off-by-one summations/products & inverted Bayes ratio:** Appendix A (`main.tex` L838–922) and Proof B.2–B.3 (`main.tex` L1026–1058) repeatedly sum/multiply over $i=0..|\mathcal{T}|$ ($k+2$ terms) or $i=1..|\mathcal{T}|$ ($k+1$ intervals) instead of $0..k$ and $1..k$. Proof B.2 (`main.tex` L1020) inverts the Bayes-rule fraction as $\frac{\rho_{t \mid \mathcal{T}_i}(\mathbf{x}_t)}{\rho_t(\mathbf{x}_t \mid \mathbf{x}_{\mathcal{T}_i})}$. Eq. (13) (`main.tex` L325) and Proof B.2 (`main.tex` L1014) mix $\rho_t$ and $p_t$.
   * **Broken cross-reference in Proof B.4 (`main.tex` L1093, p. 24):** Cites `\eqref{eq:IPF objective}`, which resolves to **Eq. (25)** (Appendix A IPF half-bridge) instead of Eq. (14) (IMF iteration) due to duplicate `\label{eq:IPF objective}`. Also `main.tex` has 8 duplicate equation labels (mostly in commented-out blocks) and `main.tex` L479 prints bare `"in 6"` (missing `"Corollary"`).
4. **Petal Plot-Read Contradiction vs. Prose Claim (Section 6.1 p. 10 vs. Figure 3):**
   * Prose claims *"MSBM consistently outperforms MIOFlow and DMSB"*, yet exact vector calibration of Figure 3 (`petal_distance.pdf`, residual `< 1.3e-9`) shows **`DMSB` beats `MSBM` at $t_3$ on BOTH $\mathcal{W}_2$ (`0.2566` vs `0.2651`) and `MMD` (`0.0079` vs `0.0083`)**, AND MSBM has the **worst initial $t_0$ discrepancy** on both metrics ($\mathcal{W}_2$: `0.1108` vs `0.1008`/`0.0959`; `MMD`: `0.0079` vs `0.0024`/`0.0021`).
5. **Table Typos, Missing Hyperparameters, Impossible Citation & Broken Highlighting:**
   * **Table 5 (`table:training_hyperparameters`, p. 25):** Prints **`MUITI(5-dim)`** and duplicate **`MULTI(5-dim)`** (missing `MULTI(100-dim)`), **omits $\sigma$ completely**, and lists `T = 5` for `hESC` despite Sec. 6.2 saying the 6th point (`t_5`, misprinted as `t_6`) is excluded leaving 5 time points (`t_0..t_4`, 4 intervals).
   * **Table 8 (p. 26):** Tags `OT-CFM` (Tong et al., 2024) with `†` (*"result from Koshizuka & Sato (2022)"* — chronologically impossible!), erroneously bolds `WLF-SB` (`0.75`) alongside better `MSBM` (`0.73`) at $t_4$, colors `WLF-SB` (`0.79`) blue instead of better `OT-CFM` (`0.76`) at $t_2$, and leaves tied 2nd-best `0.77` uncolored at $t_3$.
   * **Tables 1 & 7:** SBIRR runtime `0.36 (0.38)*` has an **undefined `*` footnote**; MSBM A6000 runtime (`0.09` h) is compared directly in the same column against copied runtimes from Shen et al. (2024) without hardware normalization.
6. **Citation, Asset & Prose Defects:**
   * **Section 1 (p. 1, `main.tex` L98):** Cites single-cell RNA-seq biology papers `(Moon et al., 2019; Chu et al., 2016)` as examples of *"meteorological systems"*.
   * **Section 6.2 (p. 10, `main.tex` L571):** Says `"excluded the final time point t_6"` two sentences after 0-indexing the 6 hESC snapshots as `t_0..t_5`.
   * **Section 6.2 (p. 10, `main.tex` L577):** Contradicts itself in consecutive sentences on EB 5-dim (`"predicting population dynamics from ρ^{tr}_{t_0}"` vs evaluating 1-step transitions from `"previous test snapshot ρ^{te}_{t_{i-1}}"`).
   * **Raw PDF asset typos patched by LaTeX `overpic`:** `Figure/petal_plot.pdf` and `Figure/rnasc_plot.pdf` spell `"Groud Truth"`, masked in compiled PDF via `\colorbox{white}{Ground Truth}` (`main.tex` L510–512, L701–703).
   * **Duplicate BibTeX entry:** `main.bib` contains both `debortoli2024schr` and `de2024schrodinger` for the identical NeurIPS 2024 paper (*Schrodinger Bridge Flow for Unpaired Data Translation*).
   * **Incomplete sentence fragment:** Section 4 (`main.tex` L453) *"Moreover, for each IMF iteration $n$, simulating Markov dynamics in (11) or (16) over the entire time interval $[0, T]$ to infer all the intermediate marginals..."* lacks a main verb.

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, License, File Tree, AST Check & Dependencies

| Attribute | Verified Value (`bw-park/MSBM`) |
| :--- | :--- |
| **GitHub URL** | `https://github.com/bw-park/MSBM` (`HTTP/2 200`, `git remote -v`: `https://github.com/bw-park/MSBM.git`) |
| **OpenReview Forum** | `https://openreview.net/forum?id=AbOuxBMTog` (`HTTP 200`) |
| **Branch** | `main` (`origin/main`) |
| **Verified Commit SHA (`HEAD`)** | `e4a30de245923d0172f2a8aa14709e1f9b5e22a4` (`2025-10-19 02:05:43 +0900`, `"initial commit"` — single commit in repo history) |
| **License** | **MIT License** (`LICENSE:1–21`; copied verbatim from `TianrongChen/DMSB` with `Copyright (c) 2023 Tianrong Chen` at `LICENSE:3`, no Park/Lee copyright line) |
| **Static AST Check (`python3 -B`)** | **31 / 31 `.py` files pass `ast.parse`, 0 syntax errors** *(note stray expression literal `3` at `configs/default_hesc_config.py:39`)* |
| **Custom C++/CUDA Extensions** | **None** (`0` `.cu`/`.cpp`/`.c`/`.pyx`/`setup.py` files; pure PyTorch + NumPy + SciPy + POT) |

* **Complete Repository File Tree (31 `.py`, 2 `.gif`, 3 root docs/metadata):**
  * **Root:** `main.py`, `options.py`, `data.py`, `runner.py`, `sde.py`, `policy.py`, `metrics.py`, `loss.py` *(unused legacy DMSB helper)*, `util.py`, `git_utils.py` *(commented out in `main.py:11`)*, `requirements.txt`, `LICENSE`, `README.md`.
  * **`configs/` (11 files):** `__init__.py`, `default_semicircle_config.py`, `default_petal_config.py`, `default_hesc_config.py`, `default_RNA_config.py` (`EB 100-dim`), `default_RNA5dim_config.py` (`EB 5-dim` NLSB protocol), `default_eb5_config.py` *(alternate unused `EB 5-dim` OT-CFM-style config)*, `default_cite5_config.py`, `default_cite100_config.py`, `default_multi5_config.py`, `default_multi100_config.py`.
  * **`models/` (10 files):** `toy_model/Toy.py` *(the ONLY active model class used by `options.py:28–29` and `policy.py:31–43`)*, `utils.py` (`ResNet_FCx`, `timestep_embedding`, `SiLU`, `zero_module`), plus 8 unused legacy DMSB/guided-diffusion files (`__init__.py`, `_Unet.py`, `ema.py`, `fp16_util.py`, `layers.py`, `network.py`, `nn.py`, `unet_idbm.py`).
  * **`assets/`:** `petal.gif`, `RNA.gif`.
  * **Data Directory:** **COMPLETELY ABSENT** (`./data/` does not exist; zero datasets and zero download/preprocessing scripts committed).
* **Dependencies, CLI & Portability Blockers (`requirements.txt:1–19`, `main.py`, `options.py`, `data.py`, `runner.py`):**
  * Listed in `requirements.txt`: `scipy==1.14.0`, `termcolor`, `easydict`, `ipdb`, `tqdm`, `scikit-learn==1.5.1`, `pandas==2.2.2`, `matplotlib`, `tensorboard`, `ml-collections==0.1.1`, `colored-traceback`, `prefetch_generator`, `torch-ema`, `gdown`, `POT`, `rich`, `geomloss`, `einops==0.8.1`.
  * **Four Missing Required Packages:**
    1. **`wandb` omitted from `requirements.txt`**, yet `main.py:12, 26` and `runner.py:24, 272` unconditionally import `wandb` and force **`wandb.init(project="msbm", config=opt, save_code=True, mode="online")`** (blocking offline execution without a W&B API key).
    2. **`scanpy` omitted from `requirements.txt`**, yet `data.py:14` unconditionally runs `import scanpy as sc` at module import time (crashing even synthetic `petal` / `semicircle` runs!).
    3. **`imageio` omitted from `requirements.txt`**, yet `runner.py:23` unconditionally imports `imageio`.
    4. **`torch` and `torchvision`** are not in `requirements.txt` (`data.py:5–6` and `util.py:12` unconditionally import `torchvision`).
  * **Broken README CLI (`README.md:33, 38` vs. `options.py:16, 66–77`):** `README.md:33` gives `python main.py --problem_name <PROBLEM_NAME>` (underscore) and lists `Petal` (capital `P`), whereas `options.py:16` defines **`--problem-name`** (hyphen) and `options.py:69` expects lowercase **`'petal'`** — crashing immediately on README commands.
  * **Hardcoded CUDA-Only Execution (`options.py:98, 102`, `runner.py:390`, `util.py:123`):** Despite defining `--cpu` (`options.py:22`), `options.py:98` unconditionally calls **`torch.set_default_tensor_type('torch.cuda.FloatTensor')`**, `options.py:102` hardcodes `opt.device = 'cuda'`, `runner.py:390` hardcodes `torch.amp.GradScaler('cuda', enabled=use_amp)`, and `util.py:123` hardcodes `with torch.cuda.device(opt.device):` — crashing immediately on CPU/MPS.
  * **Dead Config Key (`time_scale` vs. `t_scale`):** All 10 config files set `config.time_scale = 1` (`configs/default_*_config.py:21`), which is never read anywhere; `options.py:46` & `runner.py:86` instead read `opt.t_scale` (overridden to `3` only in `cite5`, `cite100`, `multi5`, `multi100`).

---

### 2.2 Data Acquisition, Loaders, Splits & Leakage Audit (All 7 Datasets)

* **Zero Datasets or Download Scripts Committed:** Every real dataset loader reads missing local files or literal `"..."` placeholder strings:
  1. **`semicircle` (Fig. 1, `data.py:140–150`, `configs/default_semicircle_config.py`):**
     * Self-contained 4-cluster 2D isotropic Gaussians (`var = 0.1`) at `[-2, 0], [-2, 4], [2, 4], [2, 0]` (`samp_bs = 2000`, `var = 0.2`, `interval = 100`, `num_stage = 100`, `num_itr = 200`, `lr = 1e-4`, `seed = 42`). **Zero Naïve-SBM baseline code** exists in the repo.
  2. **`petal` (Figs. 2–3, `data.py:153–169, 502–569`, `configs/default_petal_config.py`):**
     * Self-contained synthetic generator `make_diamonds(4000, 0.25, 5)` scaled by `× 5` (`data.py:165`), wrapped in `DataSampler(..., ratio=0.15)` (85/15 random split at `data.py:427`).
     * **Missing Figure 3 Evaluator:** `runner.py:273–276` only calls `save_trajectories_pdf` — **it NEVER calls `compute_metrics` for `petal`**, so the $\mathcal{W}_2$ and `MMD` evaluation code behind Figure 3 does **NOT exist** in the repo! Moreover, `evaluate()` (`runner.py:249`) initializes from `xs[:, :1, :]` (training samples from `__init__`, `runner.py:106`), NOT `test_sample`.
  3. **`hesc` (Tables 1 & 7, `data.py:172–186`, `configs/default_hesc_config.py`, `runner.py:77–79, 86, 200–204, 228–232`, `metrics.py:61–73`):**
     * Loads missing `./data/hESC_data.npy` (`data.py:173`), selects `tokens = [0, 2, 4]` (`line 179`), wraps in `DataSampler(..., ratio=0)` (`line 185` — **zero cell-level train/test split**!).
     * **SEVERE NON-UNIFORM TIMESTAMP DISTORTION:** Physical hESC snapshots are non-uniform (`0h, 12h, 24h, 36h, 72h`, where $t_3 = 36\text{h}$ lies at 25% of `[24h, 72h]`, NOT 50%!). Yet `runner.py:86` maps `{t_0, t_2, t_4}` onto uniform **`self.t_dists = [0., 1., 2.]`** (total horizon `2.0`, contradicting Table 5's `T = 5`!) and `metrics.py:62` evaluates `idxs = [15, 45]` — the exact **midpoints** of `[0, 1]` and `[1, 2]` (scoring `36h` cells as if they were at `48h`!).
  4. **`RNAsc` (`EB 100-dim`, Tables 3, 6 & Fig. 4, `data.py:189–202`, `configs/default_RNA_config.py`, `runner.py:103–108, 177–190, 233–239`, `metrics.py:84–118`):**
     * Loads missing `data/RNAsc/ProcessedData/eb_velocity_v5.npz` (`data.py:191`).
     * **Global `StandardScaler` Leakage (`data.py:193–195`):** Calls `StandardScaler().fit(datas)` on **100% of EB cells across all 5 timestamps** BEFORE `DataSampler`'s 85/15 split (`data.py:427`).
     * **Training-Set Target Leakage (`runner.py:106, 189, 238–239`):** Even in `test=True` mode (`runner.py:189`), `target_samples = self.xs_data_` — which was drawn at `__init__` (`runner.py:106`) from **`self.x_dists[i].sample()` (TRAINING DATA!)**, NOT `test_sample`! Directly contradicts Paper Tables 3 & 6 captions (*"computed between test $\rho^{\texttt{te}}_{t_i}$ and generated $\hat{\rho}_{t_i}$"*).
     * Default `LOO = 2` (`default_RNA_config.py:26`), `var = 0.5`, `t0 = 1e-2`, `T = 1.0`, `interval = 100`, `samp_bs = 4000`.
  5. **`RNA5dim` vs. `eb5` (`EB 5-dim`, Tables 2 & 8, `data.py:205–243, 337–379`, `configs/default_RNA5dim_config.py`, `configs/default_eb5_config.py`):**
     * **`RNA5dim` (matches Paper Table 5's `EB(5-dim)` row: `lr=2e-4, N=3, S=50000, interval=100, var=0.1`):** Loads missing `data/RNA5dim/{train,val,test}_rna.npz`. Fits `StandardScaler` **cleanly on `train_rna.npz` only** (`data.py:214–220`) — the **sole leak-free scaler** in the repo — and rolls out 1 step ahead from `test_dists[0..3]` (`runner.py:193–199, 220–227`) scored by exact `ot.emd2` $\mathcal{W}_1$ (`metrics.py:42–44`).
     * **`eb5` (alternate unreferenced config: `lr=1e-4, N=50, S=1000, var=0.5, LOO=-1`):** Hardcodes literal placeholder `np.load("...")` (`data.py:344`), fits global `StandardScaler` (`lines 350–351`), sets `test_datasets = frame_data` (100% train+val, `line 377`), and under `LOO=-1` `runner.py:241–244` indexes `test_dists[-2]` → `test_dists[-1]` (evaluating only $t_3 \to t_4$).
  6. **`cite5`, `cite100`, `multi5`, `multi100` (Table 4, `data.py:246–335`, `configs/default_{cite,multi}{5,100}_config.py`, `runner.py:205–212, 240–247`):**
     * **Literal `"..."` Placeholder Paths (`data.py:253, 298`):** `sc.read_h5ad("...")` for `"op_train_multi_targets_0.h5ad"` and `"op_cite_inputs_0.h5ad"` — crashes immediately out of the box!
     * **Global `StandardScaler` Leakage (`data.py:259–261, 304–306`):** `multi5` and `cite5` fit `StandardScaler` on **100% of cells across all timestamps** (including held-out LOO timepoints) before splitting; `multi100` and `cite100` apply **no scaling at all** (explaining Table 4's `~0.87` vs `~45.93`/`54.75` scale jump).
     * **CATASTROPHIC TRAIN-IN-TEST LEAKAGE (`data.py:276–289, 321–334`):** Splits each timestamp 90/10 into `train_data` and `val_data`, then appends **`test_datasets.append(frame_data)`** (**100% of cells = 90% train + 10% val!**) while `self.val_dists` is **never referenced anywhere in `runner.py`**! Thus `evaluate()` (`runner.py:241–243`) simulates from `test_dists[LOO-1]` (including all 90% training cells!) to score against `test_dists[LOO]`.

---

### 2.3 Core Algorithm, Architecture, Parameter Counts & Critical Training/SDE Bugs

* **CRITICAL BUG #1 — Independent Noise in `sample_bridge` vs. `sample_target` Destroys the Schrödinger Bridge Score Term (`sde.py:78–94`, `runner.py:405–406`):**
  * `sde.py:83` draws `z_t = torch.randn_like(x_0)` inside `sample_bridge`, returns `x_t`, and **discards `z_t`**. Then `sde.py:92` draws a **brand-new independent `z_t = torch.randn_like(x_0)`** inside `sample_target` (`x_t = (x_1 - x_0) - sqrt(var**2 * (ts - t0) / (tT - ts)) * z_t`)!
  * Because $Z_{\text{target}} \perp (X_0, X_1, X_t)$ has zero conditional mean, $\mathbb{E}[\text{target} \mid X_t = x] = \mathbb{E}[X_1 - X_0 \mid X_t = x]$ — which is the **Flow Matching (ODE velocity) target** plus pure zero-mean variance-exploding noise, **completely destroying the Brownian-bridge score term $+\frac{\sigma^2}{2}\nabla \log \rho_t(x)$ required by the Schrödinger Bridge Markov projection (Paper Eq. 12 / 15 / 18)**!
  * Furthermore, `sde.py:90–91` **omits `1 / (tT - t0)`** on both `mean_t = x_1 - x_0` and `var_t = var**2 * (ts - t0) / (tT - ts)`, causing velocity scaling errors of **`2×`** (on `LOO` gaps with `t_scale=1`), **`3×`** (`cite`/`multi` unit steps with `t_scale=3`), and **`6×`** (`cite`/`multi` `LOO` gaps of length `6.0`)!
* **CRITICAL BUG #2 — Zero `optimizer.zero_grad()`, Double `optimizer.step()`, and `GradScaler` Without `autocast` (`runner.py:390–420`):**
  * **`optimizer.zero_grad()` is NEVER called anywhere in `runner.py` (0 calls in the entire active codebase)!**
  * Every inner iteration executes `scaler.scale(loss).backward()` (`line 412`) → `scaler.step(optimizer)` (`line 416`, stepping AdamW once) → `scaler.update()` (`line 417`) → **`optimizer.step()` (`line 418`, stepping AdamW a SECOND time with un-zeroed gradients!)**.
  * `torch.amp.autocast` is **never used** anywhere in the repository; the sole reason gradients do not explode to $\infty$ when `use_amp=True` is the accidental side effect of `GradScaler`'s `65536.0` scale factor diluting the previous un-zeroed gradient by `1/65536` on the next iteration (disabling `--use-amp` causes unbounded gradient accumulation!).
* **CRITICAL BUG #3 — Broken LOO & `t_scale != 1` Simulation Horizon, Asymmetric Backward Time-Flip & Off-by-One Trajectory Saving (`runner.py:91, 98–99, 240–247, 296–329`, `sde.py:130–149`):**
  1. **Hardcoded Duration `1.0` in `sample_traj` (`runner.py:91, 247, 313, 321`):** All 10 configs set `config.T = 1.0`, so `self.ts` always spans `[t0, 1.0]`. Yet `cite5/100` & `multi5/100` set `config.t_scale = 3` (`t_dists = [0, 3, 6, 9]`, or `[0, 3, 9]` for `LOO=2` with interval lengths `3.0` and `6.0`), and `RNAsc` with `LOO=2` has interval lengths `1.0` and `2.0`. Calling `sample_traj(self.ts, ...)` ALWAYS integrates for duration **`1.0`**, never spanning `2.0`, `3.0`, or `6.0`!
  2. **Asymmetric Backward Flip Under LOO (`runner.py:301–302, 313, 327–328`):** Reversing `train_t0s.flip(dims=[0])` and `train_t1s.flip(dims=[0])` works only for uniform intervals; when `LOO != -1` creates unequal interval lengths (e.g., `[0, 1]` length `1` and `[1, 3]` length `2`), flipping assigns the **2-step time interval `[1, 3]` to the 1-step spatial transition `x_1 → x_0`** and the **1-step time interval `[0, 1]` to the 2-step LOO spatial transition `x_3 → x_1`**!
  3. **Off-by-One Trajectory Storage (`sde.py:130, 140–143`):** `xs[:, idx+1, ...] = x` saves `x` **before** applying `x = x + z * self.dt + var * dw`, duplicating `xs[:, 0] == xs[:, 1]` and dropping the final Euler-Maruyama update from `xs[:, -1]`!
  4. **`eval_ts` vs. `self.dt` Mismatch (`runner.py:91–99`, `sde.py:143`):** On `RNAsc` (`t0=0.01, T=1.0, interval=100`), `self.dt = 0.01`, whereas `self.eval_ts` spans `[0, 4]` in `396` steps of `1/99 = 0.010101...`.
* **CRITICAL BUG #4 — `num_stage` Counts Half-Iterations & Skips Final Even-Stage Evaluation/Checkpointing (`runner.py:164, 353–362`):**
  * Each `stage` trains only **one** direction (`odd` → backward `z_b`; `even` → forward `z_f`), so `num_stage = N` runs only **`floor(N / 2)`** forward trainings (`1` on `RNA5dim` `N=3`, `5` on `RNAsc` `N=10`), NOT $N$ full forward+backward cycles as Algorithm 1 specifies.
  * Because `self.evaluate(opt, stage, 'forward')` (which also triggers `save_checkpoint`) is called **only inside `if (stage % 2) != 0 and stage > 1`** (`runner.py:354–357`), for every config with **even** `num_stage` (`Petal 20`, `hESC 100`, `RNAsc 10`, `CITE/MULTI 50`, `semicircle 100`), **the final trained forward policy `z_f` at `stage = num_stage` is NEVER evaluated or saved!**
* **Undisclosed `var` ($\sigma$), Optimizer & Scheduler (`configs/default_*.py`, `runner.py:44–47`):**
  * Shipped `config.var` ($\sigma$, completely omitted from Paper Table 5): `0.1` (`petal`, `hesc`, `RNA5dim`), `0.2` (`semicircle`, `cite5`, `multi5`), `0.5` (`RNAsc`, `eb5`), `1.5` (`cite100`, `multi100`).
  * Uses **`AdamW`** (`weight_decay=0`) + **`StepLR(step_size=1000, gamma=0.999)`** stepped every inner iteration (`runner.py:420`), plus `ExponentialMovingAverage(decay=0.999)` (`runner.py:45`).
* **Exact Analytical Parameter Count Verification (`models/toy_model/Toy.py`, `models/utils.py:159–184`, `policy.py:34–43`):**
  * `ToyPolicy` is a 1-block (`num_ResNet=1`, except `semicircle` inheriting default `2`) `ResNet_FCx` MLP with 3-layer sinusoidal time MLP + 3-layer `out_module` (zero-initialized last layer except `petal`, `policy.py:29`). Total trainable params (`z_f` + `z_b` = 2 networks):

| Config (`configs/default_*.py`) | `d`, `hid`, `num_ResNet`, `var` ($\sigma$) | 1 Net Params | **2 Nets (`v + u`) Code Params** | Paper App. C Claimed Params | Discrepancy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`RNAsc` (`EB 100-dim`)** | `100, 256, 1, 0.5` | `643,428` | **`1,286,856`** | `~1.28M` | Exact match (`1.29M`) |
| **`petal`** | `2, 256, 1, 0.1` | `593,154` | **`1,186,308`** | `~1.28M` | `-94k` (`1.19M` vs `1.28M`) |
| **`hesc` (`5-dim`)** | `5, 36, 1, 0.1` | `12,353` | **`24,706`** | `~24k` | Exact match (`24.7k`) |
| **`RNA5dim` (`EB 5-dim`)** | `5, 256, 1, 0.1` | `594,693` | **`1,189,386`** | *Not reported* | — |
| **`cite5` / `multi5` / `eb5`** | `5, 16, 1, 0.2/0.5` | `2,613` | **`5,226`** | *"same way as in 5-dim EB"* | **228× smaller** than `RNA5dim` (`5.2k` vs `1.19M`)! |
| **`cite100` / `multi100`** | `100, 384, 1, 1.5` | `1,407,460` | **`2,814,920`** | *"same way as in 5-dim EB"* | **2.37× larger** than `RNA5dim` (`2.81M` vs `1.19M`)! |
| **`semicircle`** | `2, 64, 2, 0.2` | `50,178` | **`100,356`** | *Not reported* | — |

---

### 2.4 Evaluation Code Forensic Audit (`metrics.py`, `runner.py`)

* **`RNAsc` (`EB 100-dim`, `metrics.py:18–24, 84–155`):**
  * `SWD`: `ot.sliced.sliced_wasserstein_distance(pred, ref)` with POT defaults (`n_projections=50`, unseeded), `sample_size=1000` unseeded `np.random.choice(..., replace=False)` (`line 88`).
  * `MMD`: 5-scale Gaussian RBF kernel (`kernel_mul=2.0, kernel_num=5`, adaptive bandwidth `sum(L2) / (n^2 - n)`, `lines 125–155`) on `1,000` random samples.
  * Evaluates against **training-sampled `self.xs_data_`** (`runner.py:189, 238–239`) rather than `test_sample`.
* **`hESC` (`metrics.py:61–73, 158–208`):** Exact $\mathcal{W}_2 = \sqrt{\text{ot.emd2}}$ (`metric="sqeuclidean"`, `numItermax=1e7`) at trajectory indices `idxs = [15, 45]` (uniform midpoints of `[0, 1, 2]`, ignoring physical `0/12/24/36/72h` spacing) against full `self.gt[1], self.gt[3]` (no cell holdout).
* **`RNA5dim` (`EB 5-dim`, `metrics.py:34–60`):** Exact $\mathcal{W}_1 = \text{ot.emd2}$ with Euclidean `torch.cdist(ref, pred, p=2)` (prints label `"MDD"` typo at `lines 52, 60`). Cleanly evaluates 1-step transitions on `test_dists`.
* **`cite5`, `cite100`, `multi5`, `multi100` (`metrics.py:74–82, 311–338`):** Calls `wasserstein_distance(ref_data, pred_data, p=1)` (`p=1` is an unused kwarg absorbed by `**kwargs`, while `power=1` defaults to exact $\mathcal{W}_1$ via `ot.emd2`; prints `"MDD"` typo at `line 82`). Scores against `test_dists[LOO]` rolling out from `test_dists[LOO-1]` (`frame_data` = **90% train + 10% val**) for duration `1.0` (instead of `3.0` or `6.0`).
* **`petal` & `semicircle`:** **Zero evaluation code called** (`runner.py:273–276` only plots PDFs).
* **Multi-Seed Harness:** **Zero multi-seed runner script** exists (every config hardcodes `seed = 0`, except `semicircle` `seed = 42`).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2510.16587v2`) | Stage 2 (Verified Repo Reality, `e4a30de2`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Core Bridge-Matching Target & SB Optimality** | Eqs. (12), (15), (18): Regresses $v_\theta(t, \mathbf{X}_t)$ onto exact Brownian bridge score $\sigma^2 \nabla \log \mathbb{Q}_{t_i \mid t}(\mathbf{X}_{t_i} \mid \mathbf{X}_t) = \frac{\mathbf{X}_{t_i}-\mathbf{X}_t}{t_i-t}$ over arbitrary interval lengths `[t_{i-1}, t_i]`. | `sde.py:78–94`: **`sample_bridge` and `sample_target` draw TWO INDEPENDENT Gaussian noises `z_t`**, completely canceling the SB score term and collapsing the target conditional expectation to Flow Matching $\mathbb{E}[X_1 - X_0 \mid X_t]$ + variance-exploding noise; ALSO omits `1 / (tT - t0)` normalization! | **CRITICAL (Algorithm Bug)** — Shipped code does NOT implement Schrödinger Bridge Markov projection or multi-scale intervals. |
| **Optimizer Loop (`zero_grad` / Double Step / AMP)** | App. C: Standard `Adam` with `EMA (0.999)` for $N$ outer iterations × $S$ inner steps. | `runner.py:390–420`: **`optimizer.zero_grad()` is NEVER called** anywhere in active code; calls **`scaler.step(optimizer)` AND `optimizer.step()`** (2× updates/iter!) with `GradScaler('cuda', enabled=True)` and **zero `autocast`**; uses `AdamW` + `StepLR(1000, 0.999)`. | **CRITICAL (Training Bug)** — Un-zeroed gradients (masked only by `65536×` GradScaler division) + doubled optimizer steps every iteration. |
| **LOO Horizon, Backward Time-Flip & Stage Counting** | Sec. 3–4, Alg. 1: Supports arbitrary timestamps (Footnote 1); $N$ full backward+forward IMF loops; Table 5 lists `T = 4, 5, 3`. | `runner.py:86, 91, 240–247, 296–329, 353–362` & `sde.py:130–144`: `config.T = 1.0` everywhere so `sample_traj` **always integrates duration `1.0`** even for `LOO` (`2.0`) and `t_scale = 3` (`3.0`/`6.0` on CITE/MULTI); `train_t0s.flip(0)` swaps 1-step & 2-step (or 3- & 6-step) intervals under LOO; `xs[:, idx+1] = x` saves off-by-one before Euler step; `num_stage` counts **half-iterations** and **never evaluates/checkpoints final even stage**; `hesc` maps non-uniform `0/12/24/36/72h` onto uniform `[0, 1, 2]` (`idxs=[15,45]`). | **CRITICAL (Dynamics Bug)** — Breaks LOO, non-uniform timestamps (`hESC`), and `t_scale = 3` (`CITE`/`MULTI`). |
| **Dataset Files, Placeholder Paths & Train/Test Leakage** | Sec. 6 & App. C: `85%/15%` split on EB 100-dim; test evaluation $\rho^{\texttt{te}}_{t_i}$ on `hESC`, `EB`, `CITE`, `MULTI`. | **Zero datasets committed** (`./data/` absent); **`data.py:253, 298, 344` have literal `"..."` paths** for `MULTI`, `CITE`, `eb5`; **`data.py:287, 332, 377` set `test_datasets = frame_data` (90% train + 10% val!)** leaving `val_datasets` unused; global `StandardScaler` fit on 100% of cells before split on `RNAsc`, `cite5`, `multi5`, `eb5`; `RNAsc` evaluates against **training-sampled `xs_data_`** (`runner.py:189, 238–239`); `hesc` uses `ratio = 0` (zero cell holdout). | **CRITICAL (Leakage & Missing Data)** — Invalidates `CITE`/`MULTI`/`RNAsc` test claims and blocks out-of-the-box execution. |
| **Missing Evaluator, Parameter Counts & Paper Table Contradictions** | Fig. 3 plots `Petal` $\mathcal{W}_2$ & `MMD`; App. C claims CITE/MULTI use same parameterization as EB 5-dim and `~1.28M` for Petal/EB100; Main Tables 1–3 vs App. Tables 6–8. | **`runner.py:273–276` NEVER computes metrics on `Petal`** (Fig. 3 eval code absent); `policy.py:34–43` uses **`5,226` params** (`hid=16`) on `cite5`/`multi5` vs **`1,189,386`** (`hid=256`) on `RNA5dim` (**228× diff!**) and **`2,814,920`** (`hid=384`) on `cite100`/`multi100`; Table 3 `SWD Full = 0.11` contradicts Table 6 `0.129±3e-3` (`>6 SD` apart), Table 3 truncates `0.049→0.04`/`0.1895→0.18`/`0.1772→0.17`/`0.1997→0.19`, Table 1 `1.09` contradicts Table 7 `1.083±7e-3`, Table 2 `0.74` contradicts Table 8 `0.73`. | **CRITICAL** — Missing Petal evaluator, irreconcilable paper tables, and undisclosed `var` ($\sigma \in \{0.1, 0.2, 0.5, 1.5\}$). |
| **CLI, Missing Dependencies & Hardcoded CUDA** | Abstract claims code available at `bw-park/MSBM`; README gives `--problem_name Petal`. | `README.md:33` CLI crashes (`--problem-name petal` expected by `options.py:16, 69`); `requirements.txt` omits **`wandb`, `scanpy`, `imageio`, `torch`, `torchvision`**; `main.py:26` forces online `wandb.init`; `options.py:98, 102` force CUDA ignoring `--cpu`. | **HIGH** — Fails immediately on README instructions or offline/non-CUDA hosts. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Does DISB Need MSBM's Exact Splits for a Fair Head-to-Head Comparison?

* **NO for Paper 4's core shared pipelines (`P01`–`P07`) — ZERO shared pipeline overlap.**
  * MSBM's benchmarks (`semicircle`, `Petal`, `hESC`, `EB 5/100-dim`, `CITE 5/100-dim`, `MULTI 5/100-dim`) are **unpaired cross-sectional population-snapshot transport problems** (cells are destroyed upon measurement; there are NO paired longitudinal trajectories, NO sliding time-series windows `W`, NO mixed continuous+categorical tabular schemas, NO static entity covariates, and NO lags beyond 1st-order Markov Brownian bridges).
  * Consequently, MSBM overlaps with **none of `P01`–`P07`**, and Paper 4 should position MSBM in **Category D related work** as a multi-marginal population-transport Schrödinger Bridge method (contrasting DISB's paired-sequence, mixed-type `WindowAxial` Schrödinger Bridge against unpaired cross-sectional snapshot SBs like `MSBM`, `DMSB`, `SBIRR`, `3MSBM`, and `MMtSBM`).
* **DO NOT copy MSBM's published numbers or run `bw-park/MSBM` unpatched** even if an auxiliary Category D scRNA-seq trajectory-inference comparison were added: Stage 2 proved the official codebase does not actually solve the multi-marginal SB problem (`sde.py:83, 92` independent `z_t` + missing `/(tT - t0)`) and leaks 90%–100% training data into test evaluation on `CITE`, `MULTI`, `eb5`, and `RNAsc`.

### 4.2 Q2: Upstream Methodological & Implementation Flaws Requiring a Clean Variant

If Paper 4 ever evaluates DISB or an open Category D multi-marginal SB baseline on unpaired scRNA-seq snapshots (`EB 5-dim`, `EB 100-dim`, `hESC`, `CITE`, `MULTI`, `Petal`), a **clean, leak-free protocol** is mandatory to fix all 7 verified MSBM defects:
1. **Fix Bridge-Matching Coupling Noise (`sde.py:78–94`):** Share the exact same Brownian bridge noise $Z$ between $X_t$ and the target score $\frac{X_1 - X_t}{t_T - t}$ AND divide properly by interval length $(t_T - t_0)$.
2. **Fix Optimizer & Stage Loop (`runner.py:353–420`):** Add `optimizer.zero_grad(set_to_none=True)`, remove the duplicate `optimizer.step()` (`line 418`), wrap forward pass in `torch.amp.autocast` if AMP is enabled, run full paired backward+forward IMF iterations, and evaluate the final trained forward policy.
3. **Fix Multi-Scale / LOO Time Integration & Physical Timestamps (`runner.py:86–99, 296–329`, `sde.py:134–144`):** Integrate across the actual interval length $(t_{i} - t_{i-1})$ (fixing `LOO` 2-step gaps, `t_scale = 3` on `CITE`/`MULTI`, and exact non-uniform biological timestamps `[0, 12, 24, 36, 72]h` on `hESC`), fix `xs[:, idx+1] = x` to save *post*-step states, and map reversed time properly via $s = T - t$ without swapping asymmetric interval lengths.
4. **Eliminate Train-in-Test & Global Scaler Leakage (`data.py:193–377`, `runner.py:189, 238–239`):** Fit `StandardScaler` (and PCA!) **strictly on training cells from observed training timestamps**, evaluate exclusively on disjoint held-out test cells (`val_data` / `test_sample`, NEVER `frame_data` or training `xs_data_`), and introduce a true cell-level holdout on `hESC` and `Petal`.
5. **Restore Missing Petal Evaluator & Seeded Multi-Seed Reporting:** Implement exact $\mathcal{W}_2$ and fixed-bandwidth `MMD` evaluation on `Petal`, seed `SWD` projections and `MMD` subsampling deterministically, and report true multi-seed `mean ± SD` (fixing Table 3 vs. Table 6 truncation/contradictions).

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (Scope Positioning & Auxiliary Snapshot Reference)

*(DISB is NOT adapted to MSBM's defective repo on `P01`–`P07`, where MSBM has zero overlap; the contract below documents the exact domain boundary and how DISB's `WindowAxial` representation would cleanly pack an auxiliary multi-marginal snapshot task if ever included in an appendix.)*

| Task Regime | Split Topology | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Continuous Codec & Blockwise Recoupling Grouping | Conditioning Mode (vs. MSBM) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Core Paper 4 Benchmarks (`P01`–`P07`)** | Paired longitudinal / panel splits (`NO_HOLDOUT_POPULATION`, `ENTITY_HOLDOUT`, `CHRONOLOGICAL_SPLIT`, `STATION_MONTH_HOLDOUT`) | `W ∈ [24, 5040]` paired steps; entity/event mask `m` | Mixed continuous + categorical static `p` & dynamic `q`; full calendar/exogenous design `D` | Train-only quantile/MinMax continuous + simplex/categorical discrete codecs; physical subsystem blockwise recoupling | **1-pass Direct–Inverse SB** on paired trajectories (MSBM cannot operate here without discarding longitudinal pairing & discrete types). |
| **Auxiliary Unpaired Snapshot Positioning (`EB 5/100-dim`, `hESC`, `CITE`/`MULTI`, `Petal` — Clean Leak-Free Only)** | Disjoint cell holdout (`85/15` or `90/10` per snapshot) + `LEAVE_TIMEPOINT_OUT` on held-out timestamps | `W = |\mathcal{T}|` (`5` for Petal/EB/hESC; `4` for CITE/MULTI); active mask `m_i = 0` at held-out LOO timestamps, `m_i = 1` at observed timestamps | `p = 0`; `q = d` continuous (`2, 5, 100`); `D` = **exact normalized physical timestamps** (e.g., `[0, 12, 24, 36, 72] / 72` for hESC, fixing MSBM's uniform `[0, 1, 2]` distortion) | **Train-only** `StandardScaler` continuous codec (zero discrete features). Single continuous block `{all q}` (PCA components are globally orthogonalized). | **Pseudo-paired minibatch-OT initialization** across adjacent observed snapshots for joint `WindowAxial` training + **frozen-network Algorithm 11 SMC** (or direct masked-step conditioning) to interpolate held-out $m_i = 0$ snapshots without iterative IMF drift accumulation. |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

Every `(MSBM, Dataset, Task)` experiment is classified **`BLACK_BOX_AVOID`** under strict criteria due to **fatal core algorithm bugs in `sde.py` and `runner.py`**, **missing dataset files / literal `"..."` placeholder paths**, **missing Petal evaluator**, **severe train-in-test & global scaler leakage**, and **irreconcilable paper-vs-code and Table 3-vs-Table 6 contradictions**:

| Experiment (`MSBM, Dataset, Task`) | Verdict | Strict Evidence (`file:line`) & Exact Blocker Summary |
| :--- | :--- | :--- |
| **`(MSBM, 4-Cluster "semicircle" Toy, 4-Snapshot Dynamics — Fig. 1)`** | **`BLACK_BOX_AVOID`** | Synthetic generator exists (`data.py:140–150`, `configs/default_semicircle_config.py`), **but**: (1) **core SB algorithm is broken** (`sde.py:83, 92` independent `z_t` destroys the SB Markov projection score term; `runner.py:412–418` has 0 `zero_grad()` calls + double `optimizer.step()`; `runner.py:353–362` skips evaluating final even stage 100); (2) zero Naïve-SBM baseline or quantitative evaluator exists (`runner.py:273–276` only plots PDFs); (3) missing deps (`wandb`, `scanpy`, `imageio`) + forced online W&B (`main.py:26`) + hardcoded CUDA (`options.py:98, 102`). |
| **`(MSBM, Petal 2D Synthetic, 5-Snapshot Trajectory — Figs. 2–3)`** | **`BLACK_BOX_AVOID`** | Synthetic generator exists (`data.py:153–169, 502–569`), **but**: (1) **missing evaluator code** — `runner.py:273–276` never calls `compute_metrics` for `petal`, so Figure 3's $\mathcal{W}_2$/`MMD` evaluation does not exist in repo (and Fig. 3's vector-calibrated values contradict prose at $t_0, t_3$); (2) same fatal `sde.py:83, 92` & `runner.py:412–418, 353–362` training/SDE bugs; (3) broken README CLI (`--problem_name Petal` vs `--problem-name petal`), missing deps, hardcoded CUDA. |
| **`(MSBM, hESC 5-dim PCA, Held-Out Interpolation {t1, t3} — Tables 1 & 7)`** | **`BLACK_BOX_AVOID`** | (1) Missing dataset (`./data/hESC_data.npy`, `data.py:173`, zero download scripts); (2) **unresolvable timestamp & table contradictions**: maps non-uniform `0/12/24/36/72h` onto uniform `[0, 1, 2]` scoring midpoints `idxs=[15, 45]` (`runner.py:86`, `metrics.py:62` — treating `36h` as `48h`!), contradicts Table 5's `T=5` (`default_hesc_config.py:10` sets `T=1.0`), Table 1 prints `1.09` vs Table 7 `1.083±7e-3`, zero cell holdout (`ratio=0`, `data.py:185`); (3) fatal `sde.py:83, 92` & `runner.py:412–418, 353–362` bugs + missing deps + hardcoded CUDA. |
| **`(MSBM, EB 5-dim PCA, 1-Step-Ahead Rollout — Tables 2 & 8)`** | **`BLACK_BOX_AVOID`** | (1) Missing dataset (`data/RNA5dim/{train,val,test}_rna.npz`, `data.py:235–237`; alternate `eb5` has literal `"..."` path `data.py:344` + `test_datasets = frame_data` leak); (2) **fatal training/SDE bugs**: `sde.py:83, 92` independent `z_t`, `runner.py:412–418` missing `zero_grad()` + double `optimizer.step()`, `sde.py:141–143` off-by-one trajectory storage, and `num_stage=3` trains forward policy `z_f` only **once** (contradicting Paper Alg. 1 `N=3`); (3) Table 2 vs Table 8 baseline mismatch (`0.74` vs `0.73`), missing deps, hardcoded CUDA. |
| **`(MSBM, EB 100-dim PCA, Full & LOO {t1, t2, t3} — Tables 3, 6 & Fig. 4)`** | **`BLACK_BOX_AVOID`** | (1) Missing dataset (`data/RNAsc/ProcessedData/eb_velocity_v5.npz`, `data.py:191`); (2) **irreconcilable paper-vs-code & table contradictions**: Table 3 `SWD Full = 0.11` vs Table 6 `0.129±3e-3` (`>6 SD` apart!) + systematic truncation of `0.049`, `0.1895`, `0.1772`, `0.1997`; global `StandardScaler` leakage (`data.py:193–195`); evaluates against **training-sampled `xs_data_`** (`runner.py:189, 238–239`) instead of `test_sample`; (3) **broken LOO integration**: `sde.py:83, 90–92` independent `z_t` & missing `/(tT-t0)`, `runner.py:301–328` asymmetric backward flip swaps 1-step & 2-step durations, `sample_traj` always integrates duration `1.0`, `eval_ts` (`1/99`) mismatches `dt` (`0.01`), `runner.py:412–418` missing `zero_grad()` + double step, even `num_stage=10` skips final stage 10. |
| **`(MSBM, CITE-seq & Multiome 5/100-dim PCA, LOO — Table 4)`** | **`BLACK_BOX_AVOID`** | (1) **Literal `"..."` placeholder paths** (`data.py:253, 298`, zero datasets committed); (2) **catastrophic train-in-test & scaler leakage**: `data.py:287, 332` sets `test_datasets = frame_data` (90% train + 10% val, leaving `val_datasets` unused!) and fits global `StandardScaler` on `cite5`/`multi5` (`lines 260–261, 305–306`); (3) **broken `t_scale = 3` LOO dynamics**: `t_dists = [0, 3, 9]` (gaps `3.0` and `6.0`), yet `sde.py:90–91` omits `/(tT - t0)`, `runner.py:301–328` swaps 3- and 6-unit intervals on backward flip, and `sample_traj` ALWAYS integrates for `T = 1.0` (`runner.py:91, 247, 313, 321`); (4) fatal `sde.py:83, 92` & `runner.py:412–418, 353–362` bugs + `228×` param discrepancy vs Paper App. C (`5,226` vs `1,189,386`). |
| **`(External Baselines in Paper Tables 1–4, 6–8 & Figs. 2–4)`** | **`BLACK_BOX_AVOID`** *(via MSBM repo)* | Zero baseline training, sampling, or evaluation code exists in `bw-park/MSBM`; almost all baseline scores are copied from prior publications (with cross-hardware runtime comparisons in Tables 1 & 7 and a chronologically impossible 2022 source tag on 2024 `OT-CFM` in Table 8). |

