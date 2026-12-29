# Paper Audit: PaD-TS (`21_pad_ts`)

* **Paper ID:** `21_pad_ts` (Category C, Roster #21)
* **Title:** *Population Aware Diffusion for Time Series Generation*
* **arXiv Version Audited:** `arXiv:2501.00910v1` (`cs.LG`, `cs.AI`; submitted `2025-01-01`; accepted at **AAAI 2025**, Vol. 39, No. 17, DOI `10.1609/aaai.v39i17.34038`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 forensically verified against official repository `wmd3i/PaD-TS` (`main` @ `4ec60058b32d0731d729c046c36aecdb3ae0e471`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2501.00910v1.pdf`, `tex_src/PaD-TS-Arxiv.tex`, `tex_src/PaD-TS-Arxiv.bbl`, `tex_src/aaai25.bib`, and `tex_src/pics/*.pdf`). No GitHub repositories or external web resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `li2025padts`).
* **Authors:** Yang Li¹, Han Meng¹, Zhenyu Bi², Ingolv T. Urnes³, Haipeng Chen¹ *(note typographical extra comma in LaTeX superscript `Yang Li^{1,},` on p. 1)*.
* **Affiliations & Emails:**
  * ¹ William & Mary (`{yli102, hmeng, hchen23}@wm.edu`)
  * ² Virginia Tech (`zhenyub@vt.edu`)
  * ³ Generated Health (`ingolv.urnes@generatedhealth.com`)
* **Venue & Formatting Provenance:**
  * Compiled PDF (`2501.00910v1.pdf`, **15 pages** total: 8 pages main text, pp. 8–10 References, pp. 11–15 Appendices A–E) uses `aaai25.sty` with the page-1 AAAI copyright footer (`Copyright © 2025, Association for the Advancement of Artificial Intelligence (www.aaai.org). All rights reserved.`) and arXiv margin stamp `arXiv:2501.00910v1 [cs.LG] 1 Jan 2025`.
  * `arxiv_meta.xml` lists `<arxiv:comment>Accepted for publication at AAAI-2025, 8 pages</arxiv:comment>` (referring to the 8-page main body, excluding references and appendices) and `<arxiv:doi>10.1609/aaai.v39i17.34038</arxiv:doi>`.
  * Abstract in `arxiv_meta.xml` matches `2501.00910v1.pdf` / `PaD-TS-Arxiv.tex` verbatim.
* **Funding / Acknowledgements (p. 8):** Supported in part by Generated Health and The William & Mary Applied Research & Innovation Initiative Exploratory Award.
* **Paper-Claimed Code & Asset URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Code (Compiled PDF, p. 1 `\begin{links}` block):** `https://github.com/wmd3i/PaD-TS`
  * **Other URLs:** None. *(No dataset URLs, baseline repo URLs, or evaluator repo URLs appear in `2501.00910v1.pdf`; `PaD-TS-Arxiv.tex` L197–198 contains only commented-out AAAI template placeholder links `aaai.org/example/...`.)*
  * **Claimed Upstream Codebases (Appendix C, p. 13 — cited by paper only, no URLs given):**
    * Diffusion pipeline base: Improved DDPM (Nichol & Dhariwal, 2021)
    * Model blocks: Diffusion Transformer / DiT (Peebles & Xie, 2023) and iTransformer (Liu et al., 2024)
    * Data preprocessing & evaluation: TimeGAN (Yoon, Jarrett, & Van der Schaar, 2019) and Diffusion-TS (Yuan & Qiao, 2024)

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **Population-Aware Diffusion for Time Series (PaD-TS)** is a discrete-time **Denoising Diffusion Probabilistic Model (DDPM)** built on the Improved DDPM codebase (Nichol & Dhariwal, 2021) operating directly in continuous normalized multivariate time-series space $x^{1:L; 1:F} \in \mathbb{R}^{L \times F}$ (`-1 to 1` normalization per Table 8).
  * **Prediction target & noise schedule (Section 4 & Appendix C, Table 8):** Directly predicts the clean sample **$x^0$** (rather than noise $\epsilon^t$) under a **cosine variance schedule** $\beta^t$ with fixed reverse variance $\Sigma_\theta = \sigma_t^2 \mathbf{I} = \beta^t \mathbf{I}$ (Section 4, p. 3).
  * **DDPM vs. DDIM:** The paper formulates only standard **DDPM** Markov reverse sampling (Eqs. 4–6) with $T$ steps (`250` for Sines/Stocks; `500` for Energy at $L=24$). **DDIM is never mentioned** anywhere in the paper or appendices.
* **Population-Aware Training (PAT) Objective (Section 4, pp. 3–4, Eqs. 7–10):**
  * Combines standard $x^0$-reconstruction MSE loss $L_0(\theta) = \mathbb{E}_{t, x^0}[\|x^0 - x^0(\theta)\|^2]$ (Eq. 7) with a population-level distribution-matching regularizer $L_{\text{pop}}$:
    $$L_{\text{total}} = L_0 + \alpha \cdot L_{\text{pop}}$$
    where $\alpha$ is a scalar trade-off weight (`0.0005` on Sines & Energy, `0.0008` on Stocks at $L=24$; tuned over `[0, 0.05]`).
  * **Target functional dependency (Appendix A, Eqs. 17–19):** Lag-0 ($\tau = 0$) **Pearson cross-correlation (CC)** $\rho_{X_t Y_t} \in [-1, 1]$ computed over time $t \in [1, L]$ for all $M = \frac{F(F-1)}{2}$ distinct feature pairs $(i, j)$ per time-series sample in the mini-batch.
  * **Distribution divergence (Eqs. 8–9):** Multi-bandwidth RBF-kernel **Maximum Mean Discrepancy (MMD)** averaged across all $M$ pairwise CC distributions between real batch $x^0$ ($P_{\text{CC}}^{i,j}$) and predicted denoised batch $\hat{x}^0$ ($Q_{\text{CC}}^{i,j}$):
    $$L_{\text{pop}} = \frac{1}{M}\sum_{m=1}^{M} \text{MMD}_W\bigl(P_{\text{CC}}^{i,j}, Q_{\text{CC}}^{i,j}\bigr).$$
    *(Note: Eq. 8 as printed contains a critical sign/factor error — `+` instead of `-2` on the cross-expectation term — and the RBF bandwidth set $W$ is never specified; see Anomalies #1 and #9.)*
* **Same Diffusion Step Sampling (SSS, Section 4, p. 4 & Algorithm 1):**
  * Standard DDPM training samples an independent diffusion step $t_i$ per sample in a mini-batch of size $b$, mixing noise levels across the batch and making batch-level functional dependency distributions incomparable.
  * **SSS** draws a **single scalar step $t_1$ per mini-batch** and broadcasts $t = [t_1, t_1, \dots, t_1] \in \mathbb{R}^b$ across all $b$ samples so that $P_{\text{CC}}^{i,j}$ and $Q_{\text{CC}}^{i,j}$ are compared at a matched noise level. *(Paper notes step-coverage reduction as a limitation mitigated by more training epochs, and inconsistently writes both $t_i \in [0, T-1]$ and $t_1 \in [1, T-1]$.)*
* **Dual-Channel Encoder Architecture (Section 4, p. 5; Figure 2; Appendix B, Figure 6):**
  * Processes temporal and cross-dimensional structure in **two parallel, independent branches** (inspired by iTransformer + DiT), fused only at the final output addition:
    1. **Temporal Channel:** Takes temporal-first input $x_T \in \mathbb{R}^{b \times L \times F}$ → linear projection $W_T x_T + b_T$ + learned positional embedding $\text{pos}(x_T)$ → $h_T \in \mathbb{R}^{b \times L \times H}$ → `Num of Enc` (`1`) vanilla Transformer encoder block (4 heads) → $H_T$ → `Num of DiTs` (`3`) residual-connected **DiT blocks** (adaLN-Zero conditioning on $t_{\text{emb}}$ split into 6 chunks across 4 injection points per block, Appendix B Fig. 6) → sum all DiT block outputs $\sum_i O_T^i$ → linear projection $W_T^2(\cdot) + b_T^2$ back to signal shape.
    2. **Cross-Dim Channel:** Permutes input to feature-first $x_D \in \mathbb{R}^{b \times F \times L}$ → linear projection $W_D x_D + b_D$ (**no** positional embedding) → $h_D \in \mathbb{R}^{b \times F \times H}$ → `1` vanilla Transformer encoder block (4 heads) → $H_D$ → `3` residual-connected **DiT blocks** conditioned on $t_{\text{emb}}$ → sum all DiT block outputs $\sum_i O_D^i$ → linear projection $W_D^2(\cdot) + b_D^2$ back to signal shape.
    3. **Output Fusion (Eq. 16):** Elementwise addition of both channel outputs (implicitly transposing the cross-dim output back to match shape) to produce $x_{\text{out}} = \hat{x}^0$.
  * **Inter-block DiT skip rule (Eq. 15):** Intended Fibonacci-like residual recurrence $O^0 = \text{DiT}(H, t_{\text{emb}})$, $O^1 = \text{DiT}(O^0 + H, t_{\text{emb}})$, $O^i = \text{DiT}(O^{i-1} + O^{i-2}, t_{\text{emb}})$ for $i \ge 2$ *(printed with bug $\mathbf{1}_{i>0}$ instead of $\mathbf{1}_{i>1}$; see Anomaly #2)*.
  * **Diffusion step embedding $t_{\text{emb}}$:** Learned via dense layers (Fig. 2 shows a 2-layer MLP) and shared across both branches.
* **Optimization & Hyperparameters (Appendix C & Table 8):**
  * Optimizer: **AdamW**, learning rate `0.0001`, batch size `64`, `4` attention heads, `1` vanilla encoder + `3` DiT blocks per channel, hidden dim `H = 128` (`Sines`, `Stocks`) or `256` (`Energy`).
  * **Omitted from paper:** Total training epochs/steps (`E`), weight decay, EMA decay, dropout, FFN width multiplier, LR schedule, MMD RBF bandwidths $W$, and all hyperparameters for long-sequence `Energy` ($L \in \{64, 128, 256\}$), `fMRI`, and `Mujoco` (Table 9 defers `fMRI`/`Mujoco` hyperparameters to the code repo).
* **Conditioning & Sequence-Length Contract:**
  * **Strictly unconditional** multivariate time-series generation (Section 6 Conclusion explicitly lists conditional generation as future work).
  * **Fixed sequence length $L$ per trained model:** Because the Cross-Dim linear input projection $W_D$ maps $\mathbb{R}^L \to \mathbb{R}^H$ and the Temporal channel uses a learned positional embedding $\text{pos}(x_T)$ over $L$ steps, each model is tied to a fixed sequence length $L$ (`24`, `64`, `128`, or `256`), with no variable-length or extrapolation capability.
* **Parameter Count:** **Not reported** anywhere in the paper or appendices.
* **NFE / Forward Passes:**
  * **Training:** **1** forward pass per mini-batch at a single shared diffusion step $t_1$ (SSS).
  * **Generation:** Full DDPM reverse chain requires **$T$ network evaluations (NFE = $T$)** per batch: implicitly **250 NFE** for `Sines` and `Stocks`, and **500 NFE** for `Energy` at $L=24$ (Table 8); unreported for `Energy` $L \in \{64, 128, 256\}$, `fMRI`, and `Mujoco`. Generation/sampling wall-clock time is not reported.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (9 Tables Total: 7 in Main Text + 2 in Appendices)

All 9 compiled tables have been extracted verbatim into RFC-4180 CSV files under `tables_paper/` (**9 CSV files, 69 data rows total**):

| Table # | CSV File | PDF Location | LaTeX Label | Rows | Contents & Key Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 5, p. 6 | `Table:1` | 12 | Length-24 results (`VDS`, `FDDS`, `DA`, `Predictive score`) × 3 datasets (`Sines`, `Stocks`, `Energy`) × 4 models (`PaD-TS`, `Diffusion-TS`, `TimeGAN`, `TimeVAE`). |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 5, p. 7 | `Table:long-seq` | 12 | Long-sequence `Energy` results (`L ∈ {64, 128, 256}`) × 4 metrics × 4 models (header misspells `Pad-TS`). |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 5, p. 7 | `Table:sineTSG` | 6 | TSGBench 6 metrics (`MDD`, `ACD`, `SD`, `KD`, `ED`, `DTW`) on `Sines` (`PaD-TS` vs. `Diffusion-TS`; length unstated, context: 24). |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | Sec. 5, p. 7 | `Table:stockTSG` | 6 | TSGBench 6 metrics on `Stocks` (`PaD-TS` vs. `Diffusion-TS`; PaD-TS loses 4/6 metrics). |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | Sec. 5, p. 8 | `Table:energyTSG` | 6 | TSGBench 6 metrics on `Energy` (`PaD-TS` vs. `Diffusion-TS`). |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | Sec. 5, p. 8 | `Table:time` | 3 | Training time (`min`) for `PaD-TS` vs. `Diffusion-TS` on `Sines`, `Stocks`, `Energy`. |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | Sec. 5, p. 8 | `Table:ablation` | 5 | Component ablation (`FDDS` only) across `Sines`, `Stocks`, `Energy` for full `PaD-TS` and 4 ablations (`w/o Temporal`, `w/o Dimension`, `w/o PAT`, `w/o SSS`). |
| **Table 8** | [`tables_paper/table_8.csv`](tables_paper/table_8.csv) | App. C, p. 13 | `Table:parameter` | 11 | DM pipeline (5 params) and model (6 params) hyperparameters for length-24 `Sines`, `Stocks`, `Energy`. |
| **Table 9** | [`tables_paper/table_9.csv`](tables_paper/table_9.csv) | App. E, p. 15 | `Table:mujoco` | 8 | Length-24 results (`VDS`, `FDDS`, `DA`, `Predictive score`) on `fMRI` and `Mujoco` (`PaD-TS` vs. `Diffusion-TS`). **Contains bolding error on `Mujoco Predictive score`.** |

* **Boldface Highlight Audit Across All Empirical Tables (all metrics lower-is-better $\downarrow$):**
  * **Tables 1–5 & 7:** Every bolded cell correctly marks the minimum (or exact tie) across each row.
  * **Table 6:** No bolding applied.
  * **Table 9 (`Mujoco`, `Predictive score`):** **BOLDING ANOMALY** — BOTH `PaD-TS` (`0.008 ± 0.002`) and `Diffusion-TS` (`0.007 ± 0.001`) are bolded, even though `0.007 < 0.008` and the caption states *"Bold font (lower score) indicates the best performance"* (contrast Table 1 `Energy Predictive score`, where `0.251 ± 0.011` is NOT bolded alongside `0.250 ± 0.000` despite overlapping within SD).
* **Uncompiled Draft Tables:** None in `tex_src/PaD-TS-Arxiv.tex`.

#### Compiled Figures (8 Figures Total: 5 in Main Text + 3 in Appendices; 0 Unused Assets)

Complete visual inspection, Text/Caption vs. Plot-Read separation, and pixel-calibrated Figure 5 values are documented in [`figures_paper.md`](figures_paper.md):
* **Figure 1** (`CC_dist.pdf`, p. 1): 2×2 histogram of outside-vs.-kitchen temperature CC on `Energy` (4 models).
* **Figure 2** (`Model2.pdf`, p. 5): PaD-TS dual-channel architecture schematic.
* **Figure 3** (`TSN_sine.pdf`, p. 6): 2×2 t-SNE of CC values on `Sines` and `Stocks` (`PaD-TS`, `Diffusion-TS` only).
* **Figure 4** (`TSN.pdf`, p. 6): 2×2 t-SNE of CC values on `Energy` (4 models).
* **Figure 5** (`ablation.pdf`, p. 8): Dual-Y ablation plot of VDS and FDDS vs. $\alpha \in \{0.0, 0.0005, 0.001, 0.005, 0.01, 0.05\}$ on `Energy`.
* **Figure 6** (`DiT.pdf`, App. B p. 12): DiT `adaLN-Zero` block schematic.
* **Figure 7** (`TSN_VD.pdf`, App. D p. 14): 1×4 t-SNE of per-dimension average values on `Energy` (4 models; differing Y-scales).
* **Figure 8** (`VD.pdf`, App. D p. 14): 1×4 1D KDE plots of per-dimension average values on `Energy` (4 models; X-axis in `[0.25, 0.75]`).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (3 Core + 2 Appendix Datasets = 5 Total)

| Dataset | Paper Citation | Scope in Paper | Claimed Features ($F$) | Claimed Sample Count ($N$) | Evaluated Seq. Lengths ($L$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Sines** | Yoon et al. (2019) | Main (Tables 1, 3, 6, 7, 8; Fig. 3) | *Not reported* | *Not reported* | `24` |
| **Stocks** | Yoon et al. (2019) | Main (Tables 1, 4, 6, 7, 8; Fig. 3) | **`5`** *(prose p. 6; flag for Stage 2)* | *Not reported* | `24` |
| **Energy** | Candanedo et al. (2017) | Main + App. D (Tables 1, 2, 5, 6, 7, 8; Figs. 1, 4, 5, 7, 8) | **`28`** *(prose p. 6)* | *Not reported* | `24`, `64`, `128`, `256` |
| **fMRI** | Smith et al. (2011) | Appendix E (Table 9) | *Not reported* | *Not reported* | `24` |
| **Mujoco** | Tunyasuvunakool et al. (2020) | Appendix E (Table 9) | *Not reported* | *Not reported* | `24` |

* **Baselines (Section 5, p. 6):** `Diffusion-TS` (Yuan & Qiao, 2024), `TimeGAN` (Yoon et al., 2019), and `TimeVAE` (Desai et al., 2021). Note that `TimeGAN` and `TimeVAE` appear **only** in Tables 1–2 and Figures 1, 4, 7, 8; they are omitted from TSGBench comparisons (Tables 3–5), training-time comparison (Table 6), Appendix E (`fMRI`/`Mujoco`, Table 9), and `Sines`/`Stocks` t-SNE plots (Figure 3).

#### Data Preprocessing & Post-Processing
* **Code provenance (Appendix C, p. 13):** *"Finally, we modify code from TimeGAN (Yoon, Jarrett, and Van der Schaar 2019) and Diffusion-TS (Yuan and Qiao 2024) for data pre-processing and evaluation."*
* **Scaling:** Appendix C (p. 13) states normalization was tuned between `min-max` (`[0, 1]`) and `-1 to 1`, with Table 8 selecting **`-1 to 1`** for `Sines`, `Stocks`, and `Energy` at $L=24$. However, Figure 8 (`VD.pdf`, Appendix D p. 14) plots `Energy` average feature values strictly inside `[0.25, 0.75]`, implying evaluation/plotting occurs after mapping back to `[0, 1]` min-max scale (matching TimeGAN/Diffusion-TS convention).
* **Omitted details:** Sliding-window stride, handling of raw timestamps/date columns (e.g., `Energy` date column), synthetic `Sines` generation parameters (frequency/phase/amplitude ranges, sample count), baseline preprocessing parity, and any post-generation clipping/clamping are **not described** in the paper.

#### Split Topology & Authors' Exact Motivation
* **Generative Train / Val / Test Split Topology:** **`UNSPECIFIED_FULL_DATASET` (no generative holdout split reported).**
  * The word `split` (and `valid`/`validation`) appears **0 times** in `PaD-TS-Arxiv.tex`.
  * Section 3 (p. 3) defines the task on a single dataset $\mathcal{D}_{\text{orig}} = \{x_n\}_{n=1}^N$ and evaluates `VDS` and `FDDS` between $\mathcal{D}_{\text{orig}}$ and $\mathcal{D}_{\text{syn}}$ with no holdout partition.
  * For **`DA` (Discriminative Accuracy, Section 3 p. 3, Eq. 1):** Mentions a post-hoc classifier `clf` *"trained with the training set from original and synthetic datasets (with label real=1; synthetic = 0)"* and evaluated on a *"test set with size $S$"* — this is TimeGAN's internal post-hoc classifier train/test split (whose ratio, e.g., 80/20, and architecture details are not stated in this paper), NOT a holdout split of the generative model's training data.
  * For **`Predictive score` (Section 5 pp. 6–7):** *"the post-hoc RNN model is trained using synthetic TS data and evaluated on real TS data"* (TSTR — again evaluated against real data with no generative train/test split stated).
  * **No generative validation split** is mentioned for hyperparameter tuning (Appendix C tunes diffusion steps, batch size, normalization, $\alpha$, hidden dim, encoder count, and DiT count with no stated validation set or selection criterion).
* **Authors' Exact Motivation for Split / Benchmark Design:**
  * The authors provide **no explicit rationale** for data-splitting methodology or train/holdout leakage control. Their sole stated justification is adhering to prior benchmark conventions:
    * Section 5 (p. 7): *"we present the result for a benchmark setting that is commonly used in state-of-the-art TS generation models (Yuan and Qiao 2024; Yoon, Jarrett, and Van der Schaar 2019): TS generation with sequence length 24."*
    * Appendix C (p. 13): *"we modify code from TimeGAN (Yoon, Jarrett, and Van der Schaar 2019) and Diffusion-TS (Yuan and Qiao 2024) for data pre-processing and evaluation."*

#### Evaluation Protocol (Section 3, Section 5, Appendices A, D, E)
* **Population-Level Metrics (Proposed):**
  1. **`VDS` (Value Distribution Shift, Eq. 2, $\downarrow$):** Mean distribution distance $\frac{1}{F}\sum_{i=1}^F D(P_V^i, Q_V^i)$ across features.
  2. **`FDDS` (Functional Dependency Distribution Shift, Eq. 3, $\downarrow$):** Mean distribution distance $\frac{1}{M}\sum_{m=1}^M D(P_{\text{FD}}^{i,j}, Q_{\text{FD}}^{i,j})$ across all $M = \binom{F}{2}$ feature pairs using lag-0 Pearson CC (Appendix A, Eq. 19).
  * **Critical omission:** Section 3 gives `KL divergence` only as an illustrative example (`"e.g., KL divergence"`), and **never specifies which concrete distance estimator $D$** (e.g., histogram KL, KDE KL, Wasserstein, JSD, or MMD; bin count/epsilon) produced the numeric VDS and FDDS scores in Tables 1, 2, 7, 9 and Figure 5.
* **Individual-Level & Downstream Utility Metrics (TimeGAN):**
  3. **`DA` (Discriminative Accuracy, Eq. 1, $\downarrow$):** $|\text{acc}_{\text{test}} - 0.5|$ of a post-hoc binary classifier (exact architecture/hyperparameters/split ratio omitted; inherited from TimeGAN).
  4. **`Predictive score` (Section 5 pp. 6–7, $\downarrow$):** Next-step MAE of a post-hoc RNN trained on synthetic data and tested on real data (exact RNN cell type, hidden size, optimizer, and feature target specification omitted; inherited from TimeGAN).
  * **Replicate protocol (Section 5, p. 7):** *"Due to the unstable nature of the DA score and predictive score, we repeat the evaluation for 5 iterations and report the mean and standard deviation for robust results."* Crucially, these 5 iterations are **post-hoc evaluator re-runs on a single generated synthetic set** (NOT 5 full generative model training seeds); `VDS`, `FDDS`, TSGBench metrics, and training time report single point estimates with no SD.
* **TSGBench Metrics (Tables 3–5, citing Ang et al., 2023; all $\downarrow$):** `MDD` (Marginal Distribution Difference), `ACD` (AutoCorrelation Difference), `SD` (Skewness Difference), `KD` (Kurtosis Difference), `ED` (Euclidean Distance), and `DTW` (Dynamic Time Warping). Formulas, sequence length, and sample size are omitted from the paper.
* **Hardware & Seeds:**
  * Hardware (Section 5, p. 6): Rocky Linux server, AMD EPYC 7313 CPU, 128 GB RAM, 2× Nvidia A40 GPUs *(unclear whether single-GPU or dual-GPU training was used for Table 6 timings)*.
  * Synthetic sample volume $N_{\text{syn}}$ and **all random seeds** (data, training, sampling, evaluator) are **not reported**.

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Paper Text/Tables/Figures)

1. **CRITICAL Sign/Factor Error in MMD Formula (Eq. 8, p. 4):**
   * Eq. (8) writes $\text{MMD}_W(Q\|P) = \sum \mathbb{E}_{Q,Q}[\text{RBF}_{w_i}] \mathbf{+} \sum \mathbb{E}_{Q,P}[\text{RBF}_{w_i}] + \sum \mathbb{E}_{P,P}[\text{RBF}_{w_i}]$, replacing the required **$-2$** coefficient on the cross-term with **$+1$**. Under Eq. (8) as written, $\text{MMD}_W(P\|P) = 3\sum \mathbb{E}[\text{RBF}] > 0$ and gradient minimization pushes $Q$ *away* from $P$. Moreover, Eq. (8) uses $(Q\|P)$ while Eq. (9) uses $(P, Q)$ without defining the kernel bandwidth set $W$.
2. **CRITICAL Overlapping Indicator Error in DiT Recurrence (Eq. 15, p. 5):**
   * Eq. (15) writes $O^i = \mathbf{1}_{i=0}\text{DiT}(H, t_{\text{emb}}) + \mathbf{1}_{i=1}\text{DiT}(O^0+H, t_{\text{emb}}) + \mathbf{1}_{i>0}\text{DiT}(O^{i-1}+O^{i-2}, t_{\text{emb}})$. Because the third indicator says **`i > 0`** instead of **`i > 1`**, at $i = 1$ both the second and third terms activate simultaneously and reference an undefined $O^{-1}$.
3. **Algorithm 1 Omissions & Timestep Range Inconsistencies (Section 4, pp. 3–4):**
   * Algorithm 1 line 8 updates $\theta$ with $\nabla_\theta(L_0 + L_{\text{pop}})$, **omitting $\alpha$** from Eq. (10) ($L_0 + \alpha L_{\text{pop}}$).
   * Algorithm 1 omits the forward noising step $x^t \sim q(x^t \mid x^0)$ before predicting $\hat{x}^0$, and iterates `for i = 1 to E` drawing one mini-batch per loop index despite calling $E$ "epochs".
   * Section 4 (p. 4, L407–410) alternates between $t_i \in [0, T-1]$ and $t_1 \in [1, T-1]$ in consecutive sentences, while Eqs. (4)–(5) index $t = 1 \dots T$.
4. **Shape / Transpose & Index Overloading Errors in Eq. (16) & Figure 2 (p. 5):**
   * Eq. (16) sums $(W_D^2 \sum_{i=0}^N O_D^i + b_D^2) + (W_T^2 \sum_{i=0}^N O_T^i + b_T^2)$ without transposing the cross-dim branch back from $\mathbb{R}^{b \times F \times L}$ to $\mathbb{R}^{b \times L \times F}$, and overloads $N$ (dataset size in Section 3 vs. DiT upper index in Eq. 16, where `0..N` implies `N+1` blocks).
   * Figure 2 labels input `X^t` and output `X_out` as `Dim: F x L` whereas Section 4 prose defines $x \in \mathbb{R}^{b \times L \times F}$, and labels raw `t` before the MLP as `Dim: 1 x H`.
5. **Unspecified Evaluation Distance $D$ in VDS & FDDS (Sections 3 & 5):**
   * Despite introducing VDS and FDDS as primary contributions (Section 1, Contribution 1), the paper never specifies what concrete distribution distance $D$ (and binning/KDE hyperparameters) was used to produce the numbers in Tables 1, 2, 7, 9 and Figure 5. Furthermore, Section 4 (p. 4) explicitly argues that KL divergence and Wasserstein distance are *"inappropriate"* for arbitrary population-level distributions, whereas Section 3 (p. 3) cites *"e.g., KL divergence"* when defining VDS/FDDS.
6. **Arithmetic Mismatch in Long-Sequence FDDS Gain Claim (`6.1x`, Section 5 p. 7 vs. Table 2):**
   * Prose (p. 7) claims *"PaD-TS not only improved the FDDS score by **6.1x** on average but also made a significant improvement in the DA score by **3.4x** on average."*
   * From Table 2 (`Energy`, $L \in \{64, 128, 256\}$): DA mean ratio vs. Diffusion-TS is `(0.094/0.023 + 0.165/0.050 + 0.393/0.138)/3 = 3.41x` (matches `3.4x`), **but FDDS mean ratio is `(0.0476/0.0087 + 0.0112/0.0009 + 0.0038/0.0010)/3 = 7.24x` and ratio of means is `0.0626/0.0106 = 5.91x`** — neither equals `6.1x`.
   * Similarly in Table 1 ($L=24$), the claimed `5.9x` FDDS improvement matches the mean of per-dataset ratios `(10.333 + 3.131 + 4.156)/3 = 5.87x` (ratio of means is `3.59x`), while the claimed `5.7x` VDS improvement is actually `(1.400 + 12.724 + 3.158)/3 = 5.76x` (rounds to `5.8x`, not `5.7x`).
7. **Plot-Read vs. Text Contradiction in Figure 5 ($\alpha$ Ablation "Collapse", p. 8):**
   * Prose claims training *"collapses with large VDS and FDDS scores"* at $\alpha = 0.05$. Pixel-calibrated plot reading of Figure 5 yields `VDS ≈ 0.0047` and `FDDS ≈ 0.0317` at $\alpha = 0.05$ — **both better than `Diffusion-TS` in Table 1 (`VDS = 0.0060`, `FDDS = 0.1837`)**, and `FDDS ≈ 0.0317` is **better than PaD-TS's own reported main result (`0.0442` at $\alpha = 0.0005$)**! Moreover, $\alpha = 0.001$ outperforms $\alpha = 0.0005$ on both VDS (`0.00201` vs. `0.00210`) and FDDS (`0.0308` vs. `0.0468`) in Figure 5 without explanation for choosing `0.0005` in Table 8, and the X-axis uses misleading uniform categorical spacing across 2 orders of magnitude.
8. **Plot-Read vs. Caption Contradiction in Figure 1 (`TimeGAN` CC Distribution, p. 1):**
   * Figure 1 caption claims *"Previous models tend to generate data points with a CC score close to 1 or -1"*. In the actual plot, `TimeGAN` (bottom-right) **under-populates** both `-1` and `+1` and instead produces a spurious hump around `CC ∈ [0.0, +0.6]`; only `Diffusion-TS` and `TimeVAE` spike at `±1`.
9. **Severe Hyperparameter, Architecture & Dataset Reporting Gaps:**
   * Missing: training epochs/iterations $E$, MMD RBF window/bandwidth set $W$, parameter counts, dataset sample sizes $N$, feature counts for `Sines`/`fMRI`/`Mujoco`, all hyperparameters for `Energy` $L \in \{64, 128, 256\}$ and `fMRI`/`Mujoco`, random seeds, synthetic volume $N_{\text{syn}}$, generative split protocol, and sampling times.
   * **Dataset feature-count flag:** Section 5 (p. 6) states `Stocks` *"includes **5 features** such as Open, Close, Volume, etc."* (to be verified in Stage 2 against standard 6-feature TimeGAN/Diffusion-TS Google stock data).
   * Appendix C (p. 13) lists diffusion targets as `($x^0$, $x^t$ and $\epsilon^t$)` — `$x^t$` is a likely typo for `$x^{t-1}$` or `$\mu_\theta$`.
10. **Bolding Error in Table 9 (`Mujoco Predictive score`, Appendix E p. 15):**
    * Both `PaD-TS` (`0.008 ± 0.002`) and `Diffusion-TS` (`0.007 ± 0.001`) are bolded even though `0.007 < 0.008`, inconsistent with Table 1 (`Energy Predictive score`: `0.251 ± 0.011` is not bolded alongside `0.250 ± 0.000`).
11. **Extreme Variance (`SD > Mean`) on PaD-TS Discriminative Accuracy (Tables 1 & 2):**
    * Because $\text{DA} \ge 0$ (Eq. 1), reporting `SD > Mean` implies strong right-skewed instability across the 5 post-hoc classifier runs: `Stocks` $L=24$ (`0.055 ± 0.087`), `Energy` $L=128$ (`0.050 ± 0.080`), and `Energy` $L=256$ (`0.138 ± 0.174`).
12. **Prose Overstatements vs. Tables 4, 6 & 7:**
    * **Table 4 (`Stocks` TSGBench):** Prose (p. 7) states *"PaD-TS achieved comparable or better performance across Sines, Stocks, and Energy"*, whereas on `Stocks`, PaD-TS **loses to Diffusion-TS on 4 of 6 metrics** (`ACD` 4.0× worse: `0.111` vs. `0.028`; `KD` 1.94× worse: `4.290` vs. `2.207`; `ED` `1.135` vs. `1.093`; `DTW` `2.937` vs. `2.829`).
    * **Table 6 (Training Time):** Prose (p. 7) describes a **4.5× (`Sines`), 5.0× (`Stocks`), and 1.95× (`Energy`)** training-time increase (`77/75/117 min` vs. `17/15/60 min`) as *"slightly longer training time"*, without stating epoch/step budgets or GPU count.
    * **Table 7 (Ablations):** Prose (p. 8) generalizes that *"SSS strategy and temporal channel are the most useful components"*, whereas on `Sines`, `w/o Temporal` (`0.0005`) barely degrades vs. `PaD-TS` (`0.0003`) while `w/o Dimension` degrades 29× (`0.0087`); and on `Stocks`, `w/o PAT` (`0.2459`) degrades 2.5× more than `w/o SSS` (`0.0965`). Notably, `w/o SSS` (applying `L_pop` without SSS) is far worse than `w/o PAT` on both `Sines` (`0.0286` vs. `0.0007`) and `Energy` (`0.3626` vs. `0.0816`), indicating that mixed-step `L_pop` actively hurts training.
13. **Normalization Space Tension (Table 8 vs. Figure 8):**
    * Table 8 specifies `-1 to 1` normalization for training, whereas Figure 8 (`VD.pdf`, Appendix D) displays `Energy` density values strictly in `[0.25, 0.75]` (consistent with `[0, 1]` min-max scale), without stating the inverse-transform/rescaling pipeline between training and evaluation.
14. **Editorial, Notation & Typesetting Bugs in Compiled PDF:**
    * Section 3 (p. 3, L261): `"{x^{l;i}} for all l ∈ [1, L] as values in the l-th dimension"` (typo: `i`-th dimension, not `l`-th).
    * Table 2 header misspells `PaD-TS` as `Pad-TS`; Tables 3–5 captions misspell `PaD-Ts` and omit `\textbf` around `{Bold}`; Table 7 uses `\multirow{4}{*}{FDDS}` across 5 rows; Figure 3 top-right x-ticks clip against the bottom-right panel border on p. 6; `arxiv_meta.xml` comment states `"8 pages"` while compiled PDF has 15 pages; Section 2 p. 2 has `"persevation"`; p. 1 author list has stray superscript comma `Yang Li^{1,},`.
15. **Independent Per-Panel t-SNE Embeddings & Unequal Axis Scales (Figures 3, 4, 7):**
    * Each `(Original, Model)` panel runs an independent t-SNE fit (yielding different 2D shapes for the same `Original` data across panels), and Figure 7 uses wildly different Y-axis ranges across panels (`[-4, 3.5]` vs. `[-11, 13]`).

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Licensing, File Tree & Dependency / AST Risk

The official repository was audited read-only at local clone `/Users/alfa/.gemini/antigravity/brain/ad917800-e1ea-4d24-a7ef-d4b11008c8d1/scratch/catC_repos/21_pad_ts`:

| Field | Verified Value |
| :--- | :--- |
| **GitHub URL** | `https://github.com/wmd3i/PaD-TS` |
| **Branch** | `main` (`origin/main`) |
| **Verified Commit SHA (`HEAD`)** | `4ec60058b32d0731d729c046c36aecdb3ae0e471` (`2025-09-01 10:57:30 -0400`, Yang Li `<yli102@wm.edu>`, `"Update README.md"`) |
| **License** | **NONE — `LICENSE` file absent**; zero license declaration in `README.md` (`README.md:1–81`). Incorporates adapted code from `openai/improved-diffusion`, `thuml/iTransformer`, `facebookresearch/DiT`, `Y-debug-sys/Diffusion-TS`, and `jsyoon0823/TimeGAN` (`README.md:70–81`) without preserving upstream license files. |
| **Static AST Check (`python3 -B`)** | **28 / 28 `.py` files pass `ast.parse`, 0 syntax errors.** |
| **Custom C++/CUDA Extensions** | **None.** Core model and diffusion pipeline are pure PyTorch + `timm` (`Model.py:1–5`). |

* **Complete File Tree (42 non-git files: 28 `.py`, 1 `.ipynb`, 1 `.yml`, 1 `.md`, 6 shipped data files, 4 README images):**
  * **Root:** `README.md`, `PaD-TS.yml`, `Example.ipynb`, `__init__.py`, `run.py`, `training.py`, `Model.py`, `diffmodel_init.py`, `gaussian_diffusion_loss.py`, `losses.py`, `nn.py`, `resample.py`, `respace.py`, `eval_run.py`
  * **`configs/`:** `energy_config.py`, `stock_config.py`, `sine_config.py`, `fmri_config.py`, `mujoco_config.py`
  * **`data_preprocessing/`:** `__init__.py`, `real_dataloader.py`, `sine_dataloader.py`, `mujoco_dataloader.py`, `sampling.py`
  * **`eval_utils/`:** `__init__.py`, `MMD.py`, `discriminative_metric.py`, `predictive_metric.py`, `metric_utils.py`, `visualization.py`
  * **`dataset/`:** `energy_data.csv`, `stock_data.csv`, `fMRI/sim1.mat`, `fMRI/sim2.mat`, `fMRI/sim3.mat`, `fMRI/sim4.mat`
  * **`figs/` & `results/`:** `figs/{PaD-TS-Training.png, PaD-TS.jpg, Results24.png, Results-long.png}`, `results/__init__.py`
* **Dependencies & Build / Runtime Blockers (`PaD-TS.yml` & source imports):**
  * **No `requirements.txt`:** Ships only a Linux conda export `PaD-TS.yml` (`prefix: /sciclone/home/yli102/.conda/envs/PaD-TS`, `PaD-TS.yml:153`) pinned to EOL **Python `3.8.18`** (`line 16`), Linux-only glibc/CUDA-12 libs (`lines 8–12, 83–94`), **`torch==2.2.2`** (`line 139`), **`timm==0.9.16`** (`line 137`), **`tensorflow-gpu==2.10.0`** (`line 133`, `keras==2.10.0`, `protobuf==3.19.6`), **`mujoco==2.3.4`** (`line 79`) + **`dm-control==1.0.12`** (`line 38`) + `glfw==2.7.0` / `pyopengl==3.1.7`, `numpy==1.24.3`, `scipy==1.8.1`, `scikit-learn==1.1.2`, `seaborn==0.12.2`.
  * **Dual-framework PyTorch 2.2 + TF1-compat bomb:** `run.py:14–20` eagerly imports `eval_run.py` BEFORE training; `eval_run.py:9`, `eval_utils/discriminative_metric.py:25–26`, and `eval_utils/predictive_metric.py:23–25` require TensorFlow 1.x legacy APIs (`tf1.nn.rnn_cell.GRUCell`, `tf1.nn.dynamic_rnn`, `tf1.layers.dense`) co-resident with PyTorch in the same process. Notably, `discriminative_metric.py` omits `tf.compat.v1.disable_eager_execution()` and works only because `eval_run.py:20` subsequently imports `predictive_metric.py` (which executes it at `line 25`).
  * **Out-of-the-box `ModuleNotFoundError` crash:** `eval_utils/discriminative_metric.py:24,29` and `eval_utils/predictive_metric.py:21,28` hardcode `sys.path.append('/sciclone/home/yli102/diffusion_rebuild/improved_diffusion/eval_utils')` before `from metric_utils import ...`. Running `python run.py -d ...` on any machine other than Yang Li's personal cluster crashes immediately at `run.py:14` unless `eval_utils/` is added to `PYTHONPATH` or the import is fixed.
  * **CPU/MPS crash in `VDS_Naive`:** `eval_utils/MMD.py:128` hardcodes `.cuda()` (ignoring `device` defined at `line 3`).
  * **Hardcoded personal output paths & deprecated plotting API:** `eval_utils/visualization.py:58,113,172` hardcode `/sciclone/home/yli102/TS/Figs/...` and `/Users/LiYang/Desktop/pad/...`; `lines 101–102` call `sns.distplot` (removed in `seaborn>=0.14`).
  * **Namespace collision risk:** `PaD-TS.yml:140–141` lists both `torch-summary==1.4.5` and `torchsummary==1.4`; `run.py:189` calls `summary(model)` with no `input_size` argument (valid under `torch-summary`, fails under classic `torchsummary`).
  * **Dead broken branches:** `real_dataloader.py:274,280` and `sine_dataloader.py:209,215` call undefined `geom_noise_mask_single` (only triggered if `period="test"` with `missing_ratio`); `diffmodel_init.py:48` references nonexistent `gd.LossType.MSE_CORR` (absent from `gaussian_diffusion_loss.py:92–94`).

---

### 2.2 Data Loaders, Exact Dataset Shapes, Scaling Scope & Split Topology

| Dataset | Source / Shipped File | Exact Raw Shape & NaNs | Stride-1 Window Count (`L`) | `proportion` & Split Behavior | Scaling Scope & Normalization | Dataset / Loader Anomalies Verified |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **`Sines`** | Procedural (`data_preprocessing/sine_dataloader.py:90–138`, `configs/sine_config.py:45–53`) | `10,000 × 24 × 5` (`num=10000, dim=5, window=24, seed=123`); 0 NaNs | `10,000` (independent seqs) | **100% train** (`period="train"`, no holdout split) | `sin(freq·j + phase)` with `freq, phase ~ U(0, 0.1)` → `(x+1)/2 ∈ [0.5, 1.0]` (`line 126`) → `x*2 - 1 ∈ [0.0, 1.0]` (`line 14, 81`). | For `L=24`, `freq·j + phase ∈ [0, 2.4] ⊂ [0, π]`, so `rawdata ∈ [0.5, 1.0]` and model inputs lie strictly in **`[0.0, 1.0]`** (never negative, confirmed in `Example.ipynb:264–265`). |
| **`Stocks`** | Shipped `dataset/stock_data.csv` (`data_preprocessing/real_dataloader.py:26–189`, `configs/stock_config.py:5–15`) | **`3,685 × 6`** (`Open, High, Low, Close, Adj_Close, Volume`), ascending chronological order (2004→2019); 0 NaNs | `3,662` (`L=24`) | **`proportion = 1.0`** (`stock_config.py:7`): 100% of windows shuffled (`seed=123`, `real_dataloader.py:165–173`) into `train_data`; `test_data` is empty (`0` rows). | `MinMaxScaler().fit(data)` on **all 3,685 rows** (`real_dataloader.py:186–187`) → `[0, 1]` → `x*2 - 1 ∈ [-1, 1]`. | **1) Paper claimed `5` features, code & CSV have `6` (`stock_config.py:14,38`).** **2) `Close == Adj_Close` identically (`max abs diff = 0.0` across all 3,685 rows!)**, creating a degenerate constant `CC ≡ 1.0` pair. |
| **`Energy`** | Shipped `dataset/energy_data.csv` (`real_dataloader.py:26–189`, `configs/energy_config.py:44–53`; long `L` via `run.py:90–93`) | **`19,735 × 28`** (`Appliances, lights, T1..RH_9, T_out..Tdewpoint, rv1, rv2`; date column already removed); 0 NaNs | `19,712` (`L=24`), `19,672` (`L=64`), `19,608` (`L=128`), `19,480` (`L=256`) | **`proportion = 1.0`** (`energy_config.py:46`): 100% shuffled stride-1 windows (`seed=123`) in `train_data`; `test_data` empty. | `MinMaxScaler().fit(data)` on **all 19,735 rows** (`real_dataloader.py:186–187`) → `[-1, 1]`. | **1) `rv1 == rv2` identically across all 19,735 rows**, both i.i.d. `U(0, 50)` noise (lag-1 autocorr `0.0029`, normalized MAE vs. `0.5` = **`0.2512`**), and `predictive_metric.py:106–108` predicts ONLY `dim-1 = rv2`! **2) `9,513 / 19,712` (`48.3%`) of `L=24` windows** (`12.0%` at `L=64`, `3.9%` at `L=128`, `0.9%` at `L=256`) have ≥1 constant channel causing `NaN` in `torch.corrcoef` (`MMD.py:19`), silently replaced by `0.0` (`MMD.py:24`). |
| **`fMRI`** | Shipped `dataset/fMRI/sim{1,2,3,4}.mat` (`real_dataloader.py:228–239`, `configs/fmri_config.py:44–53`) | **`sim4.mat`: `10,000 × 50`** (`Nnodes=50, Nsubjects=50, Ntimepoints=200`); 0 NaNs. (`sim1/2/3.mat` have 5/10/15 nodes, unused.) | `9,977` (`L=24`) | **`proportion = 1.0`** (`fmri_config.py:53`): 100% shuffled stride-1 windows (`seed=123`) in `train_data`. | `MinMaxScaler().fit(data)` on **all 10,000 rows** (`real_dataloader.py:236–237`) → `[-1, 1]`. | **1) Hardcodes `sim4.mat` only (`real_dataloader.py:235`).** **2) Subject-boundary corruption:** concatenating 50 subjects × 200 steps causes **`1,127 / 9,977` (`11.3%`)** stride-1 `L=24` windows to splice across unrelated subjects! |
| **`MuJoCo`** | Live physics sim via `dm_control.suite.load('hopper', 'stand')` (`data_preprocessing/mujoco_dataloader.py:63–94`, `configs/mujoco_config.py:44–52`) | `10,000 × 24 × 14` (`7 qpos + 7 qvel`, `num=10000, dim=14, window=24, seed=123`) | `10,000` (independent trajectories) | **100% train** (`period="train"`, no holdout split) | `MinMaxScaler().fit(data.reshape(-1, 14))` on **all 240,000 steps** (`mujoco_dataloader.py:92–93`) → `[-1, 1]`. | Not shipped as static file; requires `dm-control` + `mujoco` + OpenGL/GLFW to generate. |

* **Split & Scaling Leakage Audit:**
  * Every real dataset config (`energy_config.py:46`, `stock_config.py:7`, `fmri_config.py:53`) sets **`proportion = 1.0`**; all `eval_run.py` evaluators (`lines 31–39, 62–70, 88–96, 115–123, 142–150`) load `./OUTPUT/samples/{name}_norm_truth_{length}_train.npy` (or `sine_ground_truth_{length}_train.npy`, all in `[0, 1]` scale) and score synthetic data directly against the **100% training set**.
  * Even if `proportion < 1.0` were passed, `CustomDataset` fits `MinMaxScaler` on the **entire raw time series BEFORE splitting** (`real_dataloader.py:58, 186–187`) and then **randomly shuffles overlapping stride-1 windows** across train/test (`real_dataloader.py:84–90, 161–177`), leaking 95.8% (`23/24`) overlapping timestamps between adjacent train and test windows!
  * **Seeding audit:** Only dataset generation / window permutation uses a local restored NumPy seed (`seed=123`, `real_dataloader.py:164–176`, `sine_dataloader.py:104–131`, `mujoco_dataloader.py:73–90`). **Zero global seeds** (`torch.manual_seed`, `np.random.seed`, `random.seed`, `tf.random.set_seed`) exist anywhere in `run.py`, `training.py`, `sampling.py`, or `eval_run.py`.

---

### 2.3 Model Architecture, Diffusion Process, Training Loop & Exact Parameter Counts

* **Dual-Channel `PaD_TS` Implementation (`Model.py:8–303`) — Key Forensic Findings vs. Paper:**
  1. **DiT Residual Rule (`Model.py:186–195`, `Decoder.forward`):**
     ```python
     identity = x
     toreturn = torch.zeros_like(x)
     c = self.diffusion_step_emb(t)
     for index in range(len(self.encoder_blocks)):
         x = self.encoder_blocks[index](x, c)
         toreturn += x
         x += identity
         identity = x
     return toreturn
     ```
     Tracing `index = 0, 1, 2` gives: $O^0 = \text{DiT}_0(H, c)$; $O^1 = \text{DiT}_1(O^0 + H, c)$; **$O^2 = \text{DiT}_2(O^1 + O^0 + H, c)$** — a **cumulative residual sum** $H + \sum_{k<i} O^k$, NOT the 2-step Fibonacci recurrence $O^{i-1} + O^{i-2}$ printed (with bug $\mathbf{1}_{i>0}$) in Paper Eq. (15)!
  2. **NO adaLN-Zero Zero-Initialization (`Model.py:86–122`):** Despite Paper Appendix B (p. 12) and `Model.py:88` claiming `adaLN-Zero`, `DiTBlock.__init__` (`lines 107–109`) leaves `adaLN_modulation` with PyTorch's default Kaiming/uniform initialization — zero-init (`nn.init.constant_(..., 0)`) from Peebles & Xie (2023) is **never called anywhere in `Model.py`**!
  3. **Two Separate `TimestepEmbedder` MLPs (`Model.py:184, 283–288`):** `time_blocks` and `feature_blocks` each instantiate their own independent `TimestepEmbedder(hidden_size, frequency_embedding_size=256)` (sinusoidal 256-dim → `Linear(256, H)` → `SiLU` → `Linear(H, H)`), contradicting Figure 2's single shared `Diffusion Step Emb` block.
  4. **Dead Unused Positional Embedding Parameters on Cross-Dim Branch (`Model.py:220–222, 236–239`):** `TimeSeries2EmbLinear.__init__` unconditionally creates `self.pos_emb = LearnablePositionalEncoding(d_model=hidden_size, max_len=sequence_length)` even when `dim2emb="feature"`, while `forward` skips `self.pos_emb` on the feature branch — leaving `L × H` unused `nn.Parameter` weights (`3,072` to `65,536` dead params). Also `LearnablePositionalEncoding` hardcodes **`dropout=0.1`** (`Model.py:63, 83`), undisclosed in the paper.
  5. **Ignored `mlp_ratio` in `Decoder` (`Model.py:283–288`):** `PaD_TS.__init__` passes `mlp_ratio` to `Encoder` (`lines 274, 280`) but forgets to forward `mlp_ratio` to `Decoder` (`lines 283–288`, hardcoding default `4.0`). `LayerNorm` uses `elementwise_affine=False, eps=1e-6` (`lines 94, 98, 131, 135`).
  6. **Final Fusion (`Model.py:303`):** Correctly executes `x_feature.permute(0, 2, 1) + x_time` (confirming the transpose omitted from Paper Eq. 16).
* **Exact Analytical Parameter Counts (`Model.py` with `timm` `Attention(qkv_bias=True)` + `Mlp(mlp_ratio=4.0)`, `n_encoder=1, n_decoder=3, num_heads=4`):**

| Dataset Config (`configs/*.py`) | `(L, F, H)` | Total Params | Active Params | Dead `feature2emb.pos_emb.pe` | Training Steps (`lr_anneal_steps`) | Diffusion Steps (`NFE`) | `mmd_alpha` | Batch Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Sines`** (`sine_config.py`) | `(24, 5, 128)` | `2,289,181` (2.29M) | `2,286,109` | `3,072` | `70,000` | `250` (DDPM) | `0.0005` | `64` |
| **`Stocks`** (`stock_config.py`) | `(24, 6, 128)` | `2,289,438` (2.29M) | `2,286,366` | `3,072` | `70,000` | `250` (DDPM) | `0.0008` | `64` |
| **`Energy` L=24** (`energy_config.py`) | `(24, 28, 256)` | `8,981,044` (8.98M) | `8,974,900` | `6,144` | `100,000` | `500` (DDPM) | `0.0005` | `64` |
| **`Energy` L=64** (`run.py -w 64`) | `(64, 28, 256)` | `9,022,044` (9.02M) | `9,005,660` | `16,384` | `100,000` *(default)* | `500` (DDPM) | `0.0005` | `64` |
| **`Energy` L=128** (`run.py -w 128`) | `(128, 28, 256)` | `9,087,644` (9.09M) | `9,054,876` | `32,768` | `100,000` *(default)* | `500` (DDPM) | `0.0005` | `64` |
| **`Energy` L=256** (`run.py -w 256`) | `(256, 28, 256)` | `9,218,844` (9.22M) | `9,153,308` | `65,536` | `100,000` *(default)* | `500` (DDPM) | `0.0005` | `64` |
| **`fMRI`** (`fmri_config.py`) | `(24, 50, 256)` | `8,992,330` (8.99M) | `8,986,186` | `6,144` | `70,000` | `500` (DDPM) | `0.00002` | `32` |
| **`MuJoCo`** (`mujoco_config.py`) | `(24, 14, 256)` | `8,973,862` (8.97M) | `8,967,718` | `6,144` | `100,000` | `500` (DDPM) | `0.0005` | `64` |

* **Diffusion Loss, SSS, Training Loop & Sampling Forensic Findings:**
  1. **Eq. (8) MMD Sign Bug Confirmed as Paper Typo (`eval_utils/MMD.py:65, 111`):** Both `MMD` (`line 65`) and `BMMD` (`line 111`) correctly compute `torch.mean(XX + YY - 2. * XY)` with the proper **`-2`** cross-term! However, **training `BMMD` uses 7 RBF bandwidths `[0.01, 0.05, 0.1, 0.2, 0.5, 0.7, 1.0]` (`MMD.py:105`)**, whereas **evaluation `MMD` (`BMMD_Naive` / `VDS_Naive`) uses 9 RBF bandwidths `[0.01, 0.05, 0.1, 0.2, 0.5, 0.7, 1.0, 1.5, 2.0]` (`MMD.py:59`)** — neither bandwidth set is disclosed in the paper!
  2. **Algorithm 1 `alpha` Weighting Confirmed Present in Code (`training.py:71–73`):** `mmd_loss = self.alpha * losses["mmd"]; loss += mmd_loss` (confirming Algorithm 1 line 8's omitted $\alpha$ is a paper typo).
  3. **SSS Timestep Support (`resample.py:68–84`):** `Batch_Same_Sampler.sample` draws `t = np.random.choice(len(p), size=1)` over **`[0, T-1]`** (0-indexed, including `t = 0`), resolving the paper's `[1, T-1]` vs. `[0, T-1]` contradiction.
  4. **DataLoader Iterator-Recreation Bug (`training.py:66, 95–101`):** Inside `while self.step < self.lr_anneal_steps:`, `training.py:66` executes `data = next(self.next_batch()).to(self.device)`, creating a **brand-new generator and `DataLoader` iterator on every single gradient step**, taking only batch #0 and discarding the remaining batches! Because `shuffle=True`, this silently converts epoch traversal into **with-replacement random batch draws** (and would freeze on batch 0 forever if `shuffle=False`).
  5. **Undisclosed Linear LR Decay & Dead EMA (`training.py:5, 78, 87–93, 104–120`):** Linearly anneals `lr = self.lr * (1 - step / lr_anneal_steps)` to `0` (`weight_decay=0.0` in all 5 configs); imports `update_ema` (`line 5`) and includes a dead `ema_` save branch (`lines 108–110`) but **never updates or saves EMA weights** (`save_checkpoint(0, self.model)`, `line 120`).
  6. **DDPM Only (No DDIM Used) & Exact NFE (`data_preprocessing/sampling.py:5–22`, `run.py:206–213`, `gaussian_diffusion_loss.py:277–280, 292–293, 385–474`):** Although `gaussian_diffusion_loss.py:475–636` inherits OpenAI's `ddim_sample_loop` and `sampling.py:5` accepts `use_ddim=False`, `run.py:206–213` calls `sampling(...)` with default **`use_ddim=False`**, executing full **DDPM** (`p_sample_loop`) with `ModelVarType.FIXED_LARGE` (`diffmodel_init.py:61`) and per-step **`clip_denoised=True`** (`x.clamp(-1, 1)`, `gaussian_diffusion_loss.py:293`). Exact generation NFE = **`250`** (`Sines`, `Stocks`) and **`500`** (`Energy`, `fMRI`, `MuJoCo`). `sampling.py:13` loops `(sample_n // batch_size) + 1` times (generating up to `batch_size` excess samples, sliced to `ori_data.shape[0]` in `eval_run.py:43,74,100,127,155`).
  7. **Executed `Example.ipynb` Confirmation (`Example.ipynb:212–470`):** Logs a full 70,000-step `Sines` run (`1:16:48` = `77 min`, `15.19 it/s` — matching Table 6's `77min`; sampling `157` batches in `02:48`), producing `DA = 0.0066 ± 0.0040`, `Pred = 0.0930 ± 0.0002`, `VDS = 0.0003`, `FDDS = 0.0003` (matching Table 1 closely).

---

### 2.4 Evaluation Pipeline Forensic Audit (`eval_run.py`, `eval_utils/*`)

1. **VDS & FDDS Are Both 9-Bandwidth RBF MMD (`eval_run.py:113–160`, `eval_utils/MMD.py:10–65, 113–130`) — NOT KL Divergence:**
   * **`FDDS` (`eval_run.py:113–138` → `BMMD_Naive`):** Computes lag-0 Pearson CC matrices per sample via Python loop `torch.corrcoef(data[i].T)` (`MMD.py:18–20`), replaces `NaN`/`Inf` with **`0.0`** (`MMD.py:24`), and averages 9-bandwidth RBF `MMD` (`[0.01, 0.05, 0.1, 0.2, 0.5, 0.7, 1.0, 1.5, 2.0]`, `MMD.py:59–65`) across all $M = \binom{F}{2}$ pairs! Thus **PaD-TS trains on 7-bandwidth RBF MMD of lag-0 CC (`BMMD`) and evaluates FDDS on 9-bandwidth RBF MMD of the identical lag-0 CC (`BMMD_Naive`)**.
   * **`VDS` (`eval_run.py:140–160` → `VDS_Naive`):** For each feature $i \in \{0, \dots, F-1\}$, draws **`10,000` random flattened scalar indices with replacement** via unseeded `np.random.randint(0, N*L, 10000)` (`MMD.py:127`) and computes 9-bandwidth RBF `MMD` on `.cuda()` (`line 128`). Thus **VDS is stochastic across calls** (despite Tables 1, 2, 9 reporting deterministic single numbers with no uncertainty).
   * **Evaluation normalization space (`eval_run.py:42, 73, 99, 126, 154`):** Rescales generated `[-1, 1]` samples via `unnormalize_to_zero_to_one(fake_data)` to **`[0, 1]`** before computing ALL 4 metrics against `[0, 1]` `*_train.npy` — 100% confirming Stage 1's Figure 8 observation.
2. **`±` Error Bars Are 95% Student-$t$ CIs, NOT Standard Deviation (`eval_utils/metric_utils.py:13–18`):**
   * `display_scores(results)` computes `scipy.stats.sem(results) * scipy.stats.t.ppf((1 + 0.95) / 2., 5 - 1)` = **`1.2417 × SD`** (hardcoding `df = 4`, inherited verbatim from Diffusion-TS), directly contradicting Paper Section 5 (p. 7) claiming *"mean and standard deviation"* and explaining why Tables 1–2 show extreme `±` values exceeding the mean!
3. **Post-Hoc TF1 Discriminative & Predictive Evaluators (`eval_utils/discriminative_metric.py`, `eval_utils/predictive_metric.py`, `eval_utils/metric_utils.py`):**
   * **Discriminative (`discriminative_metric.py:54–163`):** 1-layer TF1 `GRUCell(num_units=int(dim/2), activation=tanh)` + linear dense head, Adam default lr, `batch_size=128`, `iterations=2000`, internal random **80/20** `train_test_divide` (`metric_utils.py:21–53`, unseeded), repeated **5** times on the same single synthetic `.npy` (`run.py:223`). Contains TimeGAN's copy-paste typo `extract_time(ori_data)` for `generated_time` (`line 72`).
   * **Predictive (`predictive_metric.py:31–138`):** 1-layer TF1 `GRUCell(num_units=int(dim/2), activation=tanh)` + dense + **`sigmoid`** output (`line 81`), L1 loss (`absolute_difference`), Adam default lr, `batch_size=128`, `iterations=5000`, trained on synthetic data to predict **ONLY the last feature `dim-1`** at `t+1` from features `0..dim-2` at `t` (`lines 106–108`), evaluated on **100% of `ori_data`** (`lines 114–135`), repeated **5** times (`run.py:225`). On `Energy`, `dim-1` is i.i.d. uniform noise `rv2`, fixing all competent models at the `~0.251` Bayes noise floor!
4. **Visualization & Missing Code Audit:**
   * `eval_utils/visualization.py:85–91, 141–147` (`VD_kernel`, `TSN_VD`) compute `np.mean(ori_data[i, :, :], 1)` — averaging across the **$F$ feature dimensions** (yielding length-$L$ vectors, not per-dimension averages across time as Figures 7–8 captions claim!) — and run independent `TSNE(n_components=2, perplexity=40, n_iter=300)` per `(Original, Model)` pair (`lines 42, 156`), confirming Stage 1 Anomaly #15.
   * **Zero code exists in the repo** for TSGBench metrics (Tables 3–5: `MDD, ACD, SD, KD, ED, DTW`), baseline models (`Diffusion-TS`, `TimeGAN`, `TimeVAE`), Figure 1 histogram, Figure 5 $\alpha$-ablation script, or Table 7 channel-ablation flags (`w/o Temporal`, `w/o Dimension`).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2501.00910v1`) | Stage 2 (Verified Repo Reality, `wmd3i/PaD-TS @ 4ec60058`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **1. Data Schema, Splits & Leakage** | Sec. 5: `Stocks` has **5 features**; omits sample sizes $N$, `Sines`/`fMRI`/`Mujoco` feature counts, windowing, and generative splits; App. C Table 8 specifies `-1 to 1` normalization. | `configs/stock_config.py:14,38` & `dataset/stock_data.csv`: **`6` features** (`3,685×6`, with **`Close == Adj_Close` identically**). `energy_data.csv` (`19,735×28`) has **`rv1 == rv2` i.i.d. noise** & **`48.3%`** zero-var `L=24` windows hitting `NaN→0` in `MMD.py:24`. `fMRIDataset` (`real_dataloader.py:235`) hardcodes `sim4.mat` (`10,000×50`), splicing **`11.3%`** windows across 50 subjects. All configs set **`proportion=1.0`** (`energy_config.py:46`, `stock_config.py:7`, `fmri_config.py:53`), fitting `MinMaxScaler` on 100% of raw data (`real_dataloader.py:186–187`) and evaluating directly on `*_train.npy` in `[0, 1]` scale (`eval_run.py:31–42`). `Sines` inputs lie in `[0, 1]`, not `[-1, 1]` (`sine_dataloader.py:126`). | **CRITICAL** — Wrong feature count in paper, 100% train=eval leakage, cross-subject fMRI corruption, duplicate Stocks/Energy columns, and noise-floor Energy Predictive Score. |
| **2. Model Architecture & Parameter Count** | Eq. (15): DiT recurrence uses $O^{i-1} + O^{i-2}$ (with bug $\mathbf{1}_{i>0}$); Eq. (16) omits branch transpose; Fig. 2 shows 1 shared timestep MLP; App. B claims `adaLN-Zero`; dropout & parameter counts omitted. | `Model.py:186–195` (`Decoder.forward`): uses **cumulative residual sum** $H + \sum_{k<i} O^k$ (NOT Eq. 15); `Model.py:107–109`: **NO adaLN-Zero zero-initialization**; `Model.py:184,283–288`: **two separate `TimestepEmbedder`s** & `mlp_ratio` not forwarded to `Decoder`; `Model.py:63,220–239`: hardcoded `dropout=0.1` in `LearnablePositionalEncoding` + dead unused `feature2emb.pos_emb.pe` (`3k–65k` params); `Model.py:303` includes `.permute(0,2,1)`. Exact params: **`2.29M`** (`Sines`/`Stocks`) and **`8.97M–9.22M`** (`Energy`/`fMRI`/`MuJoCo`). | **HIGH** — Re-implementing from paper equations yields a materially different network than `Model.py`. |
| **3. Training Loss, Diffusion & Optimization** | Eq. (8): `+ E[RBF(Q,P)]` (wrong sign/factor), bandwidths $W$ omitted; Alg. 1 omits $\alpha$ & noising, samples $t_1 \in [1, T-1]$, loops $E$ "epochs"; App. C states `AdamW(lr=1e-4)` only; omits steps, LR schedule, seeds, & DDPM/DDIM confirmation. | `eval_utils/MMD.py:65,111`: correctly computes `XX + YY - 2*XY`, using **7 RBF bandwidths** `[0.01..1.0]` in training `BMMD` (`line 105`) vs. **9 bandwidths** `[0.01..2.0]` in evaluation `MMD` (`line 59`). `training.py:71–73` applies `self.alpha * losses["mmd"]`; `resample.py:79` samples `t ∈ [0, T-1]`; `training.py:64–93` trains for `70k` (`Sines`/`Stocks`/`fMRI`) or `100k` (`Energy`/`MuJoCo`) gradient steps with **linear LR decay to 0**, `weight_decay=0.0`, dead EMA, **zero global seeds**, and a **`next(self.next_batch())` DataLoader-recreation bug** (`training.py:66,95–101`). Generation is pure **DDPM** (`use_ddim=False`, `clip_denoised=True`, `NFE = 250 / 500`, `sampling.py:5–22`). | **HIGH** — Paper Eq. (8) & Alg. 1 are mathematically wrong; undisclosed linear LR decay, 7-vs-9 MMD bandwidths, step budgets, and DataLoader-recreation bug govern real behavior. |
| **4. Evaluation Metrics & Uncertainty** | Sec. 3 defines VDS/FDDS with abstract $D$ (*"e.g., KL divergence"*); Sec. 5 claims `±` reports **standard deviation (SD)** over 5 iterations; App. D Figs. 7–8 claim *"average values for each dimension"*. | `eval_run.py:136,159` & `MMD.py:59–65,113–130`: **BOTH VDS and FDDS use 9-bandwidth RBF MMD** (circular with PaD-TS's 7-bandwidth RBF MMD training loss!), and `VDS_Naive` randomly subsamples **10,000 points** unseeded on `.cuda()` (`line 127–128`). `metric_utils.py:13–18` (`display_scores`) prints **95% Student-$t$ CI (`1.2417 × SD`, `df=4`)**, NOT SD! `visualization.py:85,141` averages **across features** (`axis=1`), not per dimension over time. | **CRITICAL** — Metric-loss circularity, stochastic VDS, and mislabeled 95% t-CI (`1.24×` SD) explain multiple Stage 1 table anomalies. |
| **5. Code Completeness & Executability** | Paper p. 1 links `wmd3i/PaD-TS` as official code; Tables 3–5 report TSGBench metrics; Tables 1–6 & 9 compare against 3 baselines; Table 7 & Fig. 5 report ablations. | `eval_utils/{discriminative,predictive}_metric.py:24,21` hardcode **`/sciclone/home/yli102/...`** → immediate `ModuleNotFoundError` at `run.py:14`; `MMD.py:128` crashes non-CUDA; `visualization.py:58,113,172` hardcode personal paths & deprecated `sns.distplot`; **zero** TSGBench code, **zero** baseline scripts, **zero** Fig. 1/Fig. 5/Table 7 channel-ablation scripts; **no `LICENSE` file**; EOL Python 3.8 + TF 2.10 + PyTorch 2.2 lockfile. | **CRITICAL** — Repo fails out-of-the-box without patching imports/TF1/device, and cannot reproduce TSGBench or baseline tables. |
| **6. Published Results Parity (`Example.ipynb`)** | Table 1 `Sines`: DA `0.013±0.004`, Pred `0.093±0.000`, VDS `0.0005`, FDDS `0.0003`; Table 6: `77min`. | `Example.ipynb:212–470` (`sine_config.py`, `70k` steps): `76m48s` (`77 min`), DA `0.0066±0.0040`, Pred `0.0930±0.0002`, VDS `0.0003`, FDDS `0.0003`. | **LOW (Confirmed Runnable on Author's Cluster)** — Core PyTorch PaD-TS training reproduces Sines magnitude & runtime once environment/path bugs are resolved. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Does DISB Need PaD-TS's Exact Split for Head-to-Head Comparison on `P01_uncond_ts_w24`?

* **YES as the legacy literature-matched `P01_uncond_ts_w24` baseline comparison — NO as a standalone leak-free generalization benchmark.**
  * **Why match `P01_uncond_ts_w24` (`proportion=1.0`, stride-1 `L=24` windows on `Sines`, `Stocks`, `Energy`, `fMRI`, `MuJoCo`, plus long-horizon `Energy` `L ∈ {64, 128, 256}`):** All major Category C unconditional time-series generators (`TimeGAN`, `TimeVAE`, `KoVAE`, `Diffusion-TS`, `FlowTS`, `ImagenTime`, `PaD-TS`) share this exact `proportion=1.0` full-series windowing convention inherited from TimeGAN/Diffusion-TS. Matching it inside Paper 4's `P01_uncond_ts_w24` harness enables direct apples-to-apples head-to-head comparison of **DISB (`WindowAxial`)** vs. **PaD-TS** (dual-channel Transformer+DiT with explicit batch MMD CC penalty, 250–500 DDPM NFE) on identical data windows and unified PyTorch metrics.
  * **Why a clean variant (`P01_clean`) is mandatory alongside `P01_uncond_ts_w24`:** Under `proportion=1.0`, evaluating against `*_train.npy` rewards memorization of training windows, conflates in-sample fit with distributional generalization, and inherits severe upstream data defects documented in Stage 2.

### 4.2 Q2: Leakage & Structural Flaws Requiring a Clean Variant (`P01_clean`)

Every real-data experiment in `wmd3i/PaD-TS` exhibits concrete methodological flaws that must be isolated in a companion **`P01_clean`** protocol (while keeping raw `P01_uncond_ts_w24` strictly for legacy literature alignment):

1. **100% Train/Eval Overlap & Pre-Split Scaler Leakage (`configs/*_config.py`, `real_dataloader.py:161–188`):** `proportion=1.0` evaluates `DA`, `Predictive`, `VDS`, and `FDDS` on `*_train.npy`. Even for `proportion < 1.0`, `CustomDataset` fits `MinMaxScaler` globally before splitting and randomly shuffles stride-1 overlapping windows (95.8% timestamp overlap between adjacent train/test windows).
   * *Clean fix (`P01_clean`):* Strict **chronological block split (80% train / 20% holdout)** on continuous series (`Stocks`, `Energy`) with a `W`-step boundary gap and **train-only scaler fitting**; independent **80/20 trajectory split** on `Sines` and `MuJoCo`.
2. **Cross-Subject Window Splicing in `fMRI` (`real_dataloader.py:84–88, 235`):** Stride-1 windowing across concatenated `sim4.mat` (`50 subjects × 200 steps`) corrupts `1,127 / 9,977` (`11.3%`) windows across subject boundaries.
   * *Clean fix (`P01_clean`):* Reshape `sim4.mat` to `(50, 200, 50)`, split **by subject** (`40` train / `10` holdout subjects), fit scalers on train subjects only, and extract strictly within-subject windows (`40 × 177 = 7,080` train, `10 × 177 = 1,770` holdout).
3. **Degenerate Columns & Broken Predictive Target (`dataset/energy_data.csv`, `dataset/stock_data.csv`, `predictive_metric.py:106–108`):**
   * `Energy`: `rv1 == rv2` are identical i.i.d. uniform noise columns, turning `predictive_metric.py` (which forecasts ONLY `dim-1 = rv2`) into a `0.251` pure-noise floor; meanwhile `48.3%` of `L=24` windows hit `NaN → 0.0` in `MMD.py:24` due to constant features (`lights`). *Clean fix:* Evaluate **all-feature** next-step predictive MAE (or non-noise `Appliances` target), add a 26-feature `Energy-clean` check dropping `rv1, rv2`, and mask constant channels explicitly instead of imputing `CC = 0.0`.
   * `Stocks`: `Close == Adj_Close` identically (`max_diff = 0.0`); report both canonical 6-feature `P01` and deduplicated 5-feature `P01_clean`.
4. **Metric–Objective Circularity, Stochastic VDS & Mislabeled 95% t-CI (`MMD.py:59,105,127`, `metric_utils.py:15–16`):**
   * PaD-TS optimizes 7-bandwidth RBF MMD on lag-0 CC and evaluates FDDS with 9-bandwidth RBF MMD on the identical quantity, while `VDS_Naive` uses unseeded 10k subsampling and `display_scores` prints `1.2417 × SD` as "SD".
   * *Clean fix:* Use Paper 4's unified PyTorch evaluator (Context-FID, deterministic full-sample marginal $W_1$/KS + VDS, lag-0 & multi-lag CCF/ACF Frobenius error, spectral distance, PyTorch DA & all-feature Predictive MAE) across **≥3 independent seeded full training+generation runs**, reporting true `mean ± SD`.
5. **PaD-TS Baseline Wrapper Hygiene:** When running `PaD-TS` (`Model.py` + `gaussian_diffusion_loss.py` + `Batch_Same_Sampler`) inside Paper 4's harness: patch out the `/sciclone/home/yli102` import & TF1 dependency from `run.py`, replace `.cuda()` in `MMD.py:128` with `.to(device)`, fix `training.py:66` (`iter(self.next_batch())` instantiated once outside the loop, logging parity vs. original with-replacement behavior), and enforce deterministic global seeding.

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (Head-to-Head vs. PaD-TS on `P01_uncond_ts_w24` & Long-Seq `Energy`)

*(A single unconditional DISB `WindowAxial` training run per dataset compares directly against `PaD-TS`, `Diffusion-TS`, `FlowTS`, `ImagenTime`, `TimeGAN`, and `TimeVAE`/`KoVAE` on identical `P01_uncond_ts_w24` and `P01_clean` splits:)*

| Dataset & Task (`P01` / `P01_clean`) | Window `W` & Active Mask `m` | Static `p` / Dynamic `q` & Design `D` | DISB Continuous Encoder Choice | Blockwise Recoupling Grouping | Conditioning Mode (vs. PaD-TS) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Sines`** (`P01_uncond_ts_w24`: `10,000` train; `P01_clean`: `8k/2k` indep. seqs) | `W = 24`; $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = 5` continuous independent sinusoids; `D` = step index `0..23` | Train-only affine scaling mapping `[0.5, 1.0]` support cleanly to standard continuous latent space (avoids PaD-TS's asymmetric `[0, 1]` half-range utilization inside `[-1, 1]`). | Single joint 5-channel continuous block `{ch_0..ch_4}` (tests that axial attention avoids inducing spurious cross-channel correlation without an explicit MMD regularizer). | **Unconditional** bridge on `D` (exact match to unconditional PaD-TS; no SMC). |
| **`Stocks`** (`P01_uncond_ts_w24`: `3,662` windows; `P01_clean`: 80/20 chrono block, `q=5` dropping `Adj_Close`) | `W = 24`; $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = 6` (`Open, High, Low, Close, Adj_Close, Volume`; `q = 5` in `P01_clean`); `D` = step index `0..23` | Train-only `log1p` + quantile/standard continuous codec on heavy-tailed `Volume` + continuous scaling on OHLC (prevents `MinMaxScaler` compression of early-2004 prices near `0`). | `{Open, High, Low, Close[, Adj_Close]} \| {Volume}` — captures near-collinear OHLC price spread jointly while recoupling price–volume dynamics. | **Unconditional** bridge on `D` (no SMC). |
| **`Energy` Short & Long** (`P01_uncond_ts_w24` + Long-Seq: `19,712 / 19,672 / 19,608 / 19,480` windows; `P01_clean`: 80/20 chrono block, `q=26` dropping `rv1, rv2`) | `W ∈ {24, 64, 128, 256}`; $m \equiv \mathbf{1}^{W}$ | `p = 0`; `q = 28` continuous (`q = 26` in `P01_clean`); `D` = step index `0..W-1` | Train-only quantile/robust continuous codec (handles zero-inflated `lights` & skewed `Appliances` without `NaN` CC artifacts; native multi-horizon scaling across `W=24..256` without PaD-TS's `O(W·H)` dead `pos_emb` overhead). | `{Appliances, lights} \| {indoor temps T1..T9} \| {indoor humidity RH_1..RH_9} \| {outdoor weather T_out, Press, RH_out, Windspeed, Visibility, Tdewpoint} [\| {rv1, rv2}]` — directly couples kitchen (`T1`) & outside (`T_out`) temperatures via axial feature attention & blockwise recoupling without batch MMD. | **Unconditional** bridge on `D` (no SMC). |
| **`fMRI` (`sim4.mat`)** (`P01_uncond_ts_w24`: `9,977` raw windows; `P01_clean`: 40/10 subject split, within-subject windows) | `W = 24`; $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = 50` continuous BOLD ROI signals; `D` = step index `0..23` | Train-only per-ROI z-score / min-max continuous encoder (fit strictly on 40 train subjects in `P01_clean`). | Single 50-ROI continuous block (or train-only correlation-clustered functional sub-networks) capturing full `50×50` functional connectivity (`1,225` pairs) cleanly without PaD-TS's `O(F^2)` per-step MMD bottleneck (`batch_size=32`, `α=2e-5`). | **Unconditional** bridge on `D` (no SMC). |
| **`MuJoCo` (`hopper-stand`)** (`P01_uncond_ts_w24`: `10,000` trajs; `P01_clean`: `8k/2k` indep. trajs) | `W = 24`; $m \equiv \mathbf{1}^{24}$ | `p = 0`; `q = 14` continuous (`7 qpos + 7 qvel`); `D` = step index `0..23` | Train-only continuous standard / min-max codec across kinematic state dimensions. | `{qpos[0:7]} \| {qvel[0:7]}` — physically couples generalized coordinates and velocities via axial feature attention & recoupling. | **Unconditional** bridge on `D` (no SMC). |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Model, Dataset, Task`) | Verdict | Exact `file:line` Evidence & Required Fix / Blocker Summary |
| :--- | :--- | :--- |
| **`PaD-TS`, `Sines` (`L=24`, Table 1: VDS, FDDS, DA, Predictive; Table 6: Training Time)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Complete config (`configs/sine_config.py:5–53`), procedural generator (`data_preprocessing/sine_dataloader.py:90–138`), pure PyTorch+`timm` model (`Model.py:1–303`, `28/28` AST pass), and executed training+eval log in `Example.ipynb:212–470` (`77 min`, `DA 0.0066`, `Pred 0.0930`, `VDS 0.0003`, `FDDS 0.0003`). Cannot be `FULLY_REPRODUCIBLE` out-of-the-box due to: (1) hardcoded `/sciclone/home/yli102/...` `sys.path` crash in `eval_utils/{discriminative,predictive}_metric.py:24,21` triggered at `run.py:14`; (2) EOL Python 3.8 + `tensorflow-gpu==2.10.0` (`tf1`) co-resident with `torch==2.2.2` (`PaD-TS.yml:16,133,139`); (3) `.cuda()` hardcode in `eval_utils/MMD.py:128`; (4) zero training/sampling/evaluator seeds; (5) absent `LICENSE` file. All trivial to wrap cleanly in Paper 4's PyTorch harness. |
| **`PaD-TS`, `Stocks` (`L=24`, Table 1 & Table 6)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Shipped `dataset/stock_data.csv` (`3,685×6`, 0 NaNs) and complete `configs/stock_config.py:5–54` (`dim=6`, `70k` steps, `T=250`, `H=128`, `α=0.0008`, `proportion=1.0`, `seed=123`). Same trivial import/TF1/`.cuda()`/seeding/no-`LICENSE` fixes as `Sines` (noting paper misprinted `5` features vs. `6` in code and `Close == Adj_Close`). |
| **`PaD-TS`, `Energy` (`L=24`, Table 1 & Table 6)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Shipped `dataset/energy_data.csv` (`19,735×28`, 0 NaNs) and complete `configs/energy_config.py:5–53` (`dim=28`, `100k` steps, `T=500`, `H=256`, `α=0.0005`, `proportion=1.0`, `seed=123`). Same trivial import/TF1/`.cuda()`/seeding/no-`LICENSE` fixes (noting `48.3%` zero-var windows hit `NaN→0` in `MMD.py:24` and `rv1==rv2` noise floor on `predictive_metric.py:106–108`). |
| **`PaD-TS`, `Energy` Long-Sequence (`L ∈ {64, 128, 256}`, Table 2)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Directly runnable via `python run.py -d energy -w {64,128,256}` (`run.py:32–37,90–96`) using shipped `dataset/energy_data.csv` and `configs/energy_config.py` (`100k` steps default, optional `-s` override). Same trivial import/TF1/`.cuda()`/seeding/no-`LICENSE` fixes; paper omitted long-seq step budget confirmation (and prose has the `6.1x` FDDS arithmetic mismatch vs. Table 2's `7.24x` mean ratio / `5.91x` ratio of means). |
| **`PaD-TS`, `fMRI` (`L=24`, Appendix E Table 9)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Shipped `dataset/fMRI/sim4.mat` (`10,000×50`, hardcoded at `real_dataloader.py:235`) and complete `configs/fmri_config.py:5–53` (`dim=50`, `batch_size=32`, `70k` steps, `T=500`, `H=256`, `α=0.00002`, `proportion=1.0`, `seed=123`). Same trivial import/TF1/`.cuda()`/seeding/no-`LICENSE` fixes (noting `11.3%` subject-boundary window corruption in `real_dataloader.py:84–88,235`). |
| **`PaD-TS`, `MuJoCo` (`L=24`, Appendix E Table 9)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Complete `configs/mujoco_config.py:5–52` (`num=10000`, `dim=14`, `100k` steps, `T=500`, `H=256`, `α=0.0005`, `seed=123`) and physics generator `data_preprocessing/mujoco_dataloader.py:63–94` (`dm_control.suite.load('hopper', 'stand')`). Higher setup friction than the 4 static/procedural datasets because no `.npy` is shipped (requires `dm-control==1.0.12`, `mujoco==2.3.4`, and OpenGL/GLFW per `PaD-TS.yml:38,50,79,113`), plus the same import/TF1/`.cuda()`/seeding/no-`LICENSE` fixes. |
| **`PaD-TS`, Component & $\alpha$ Ablations (Table 7, Fig. 5) & Qualitative Plots (Figs. 1, 3, 4, 7, 8)** | **`ALMOST_SURELY_REPRODUCIBLE`** | `w/o PAT` (`loss="MSE"`), `w/o SSS` (`schedule_sampler="uniform"`), and $\alpha$ sweeps (`mmd_alpha`) are directly toggleable in `configs/*_config.py` + `run.py:168–171`, while `w/o Temporal` / `w/o Dimension` require trivial 2-line edits in `Model.py:293–303`. `eval_utils/visualization.py` provides t-SNE/KDE functions (`TSN_CC`, `VD_kernel`, `TSN_VD`) after fixing hardcoded `/sciclone/home/yli102/...` & `/Users/LiYang/Desktop/pad/...` paths (`lines 58,113,172`) and deprecated `sns.distplot` (`lines 101–102`); scripts for Fig. 1 histogram and Fig. 5 line chart are absent. |
| **TSGBench Comparisons (Tables 3–5: `MDD, ACD, SD, KD, ED, DTW`) & Multi-Baseline Tables (`Diffusion-TS`, `TimeGAN`, `TimeVAE` in Tables 1–6, 9)** | **`BLACK_BOX_AVOID`** *(from `wmd3i/PaD-TS` alone)* | **Zero** TSGBench metric implementations and **zero** baseline model code, configs, or evaluation scripts (`Diffusion-TS`, `TimeGAN`, `TimeVAE`) exist anywhere in `wmd3i/PaD-TS` (`4ec60058`). Never copy published baseline or TSGBench rows from Paper #21; evaluate all Cat-C baselines and unified metrics cleanly from audited upstream repos on Paper 4's `P01_uncond_ts_w24` and `P01_clean` harness. |
