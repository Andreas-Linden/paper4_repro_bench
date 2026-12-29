# Paper #6 Audit: TabDiT (`06_tabdit`)

> **Epistemic Status:** Stage 1 (Paper-Only Extraction) completed strictly from local arXiv files (`arxiv_meta.xml`, `2504.07566v2.pdf`, `tex_src/iclr2025_conference.tex`, `tex_src/iclr2025_conference.bib`, `tex_src/math_commands.tex`, and all figure assets in `tex_src/figures/`). No GitHub repositories, external web pages, or code files were accessed during Stage 1.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance (Paper-Claimed)

- **Paper ID:** `06_tabdit`
- **Title:** *Diffusion Transformers for Tabular Data Time Series Generation*
- **Authors:** Fabrizio Garuti$^{1,2,\dag}$, Enver Sangineto$^{2,*}$, Simone Luetto$^3$, Lorenzo Forni$^1$, Rita Cucchiara$^2$
  - $^1$ Prometeia Associazione, Bologna, Italy (`fabrizio.garuti@prometeia.com`)
  - $^2$ University of Modena and Reggio Emilia, Italy (`enver.sangineto@unimore.it`)
  - $^3$ Prometeia SpA, Bologna, Italy
- **Venue & Year:** Published as a conference paper at **ICLR 2025** (main conference, verified via `\iclrfinalcopy` header in `2504.07566v2.pdf` and `arxiv_meta.xml` comment: *"Accepted at ICLR 2025. 26 pages, 19 figures, 13 tables"*).
- **Exact arXiv Provenance:** `arXiv:2504.07566v2` (`cs.LG`, secondary `cs.AI`; v1 published `2025-04-10T08:56:09Z`, v2 updated `2025-04-18T12:55:39Z`).
- **BibTeX File:** [citation.bib](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/citation.bib) (key: `garuti2025tabdit`).
- **Funding / Acknowledgments:** Partially supported by EU Horizon project ELIAS (No. 101120237); thanks Data Science team of Prometeia S.p.A.
- **Paper-Claimed Code URL:**
  - Appendix C, footnote 1 (p. 15, `iclr2025_conference.tex` L1085): `https://github.com/fabriziogaruti/TabDiT`
  - **Exact wording caveat:** The footnote specifically states *"The evaluation protocol code is available at: https://github.com/fabriziogaruti/TabDiT"* (does not explicitly state whether full model training/sampling code is included — to be verified in Stage 2).
- **Paper-Claimed Public Dataset URLs (Appendix E, footnotes 3–8, p. 18):**
  - *Age2*, *Age1*, *Leaving* (Fursov et al., KDD 2021): `https://github.com/fursovia/adversarial_sber`
  - *PKDD'99 Financial* (Berka, 1999): `https://sorry.vse.cz/~berka/challenge/pkdd1999/berka.htm`
  - *Rossmann* (Kaggle / Solatorio & Dupriez, 2023): `https://www.kaggle.com/competitions/rossmann-store-sales/data`
  - *Airbnb* (Kaggle / Solatorio & Dupriez, 2023): `https://www.kaggle.com/competitions/airbnb-recruiting-new-user-bookings/data`
  - *Large Scale Bank Data*: Private dataset provided by an international bank (*"For both privacy and commercial reasons, this dataset cannot be released"*, Appendix D.2, footnote 2, p. 17).

---

### 1.2 Model & Paradigm Summary

- **Paradigm:** Two-stage **Latent Diffusion Model (LDM)** with a **non-holistic row-level Transformer VAE** (Stage 1) and a **1D Diffusion Transformer (DiT)** denoising network operating on sequences of per-row latent vectors (Stage 2). Supports both **unconditional** and **parent-conditioned** generation.
- **Transported Object:**
  - **Time-series TabDiT:** A fixed-capacity padded sequence of row-level continuous latent vectors $\mathbf{s}_0 = [\mathbf{z}_1, \dots, \mathbf{z}_\tau, \mathbf{z}_{\tau+1}, \dots, \mathbf{z}_{\tau_{\max}}] \in \mathbb{R}^{\tau_{\max} \times d}$ where each $\mathbf{z}_t = \mathcal{E}_\phi(\mathbf{r}_t) \in \mathbb{R}^d$ ($d = 792$) independently encodes a single tabular row $\mathbf{r}_t$ (or a special padding row $\mathbf{p}$ for $t > \tau$). Unlike standard LDMs (Stable Diffusion, DiT, TabSyn), the VAE does **not** holistically compress the entire sequence; temporal dependencies are learned exclusively by the DiT denoiser $\mathcal{F}_\theta$.
  - **Single-Row Parent Generator (`SR-TabDiT`, Appendix B):** To replicate REaLTabFormer's `child` and `merged` tasks (which require synthetic parent rows $\mathbf{u} \in P$), a separate VAE $(\mathcal{E}_{\phi_P}^P, \mathcal{D}_{\varphi_P}^P)$ and separate DiT $\mathcal{F}_{\theta_P}^P$ (same architecture/layer counts) are trained on $P$, where the transported sequence is $\mathbf{s}_0 = [\mathbf{y}_1, \dots, \mathbf{y}_h]$ — the $h$ field-level embeddings of a single parent row $\mathbf{u} = [w_1, \dots, w_h]$.
- **Mixed-Type & Heterogeneous Field Representation (Section 4.1 & Appendix A):**
  - **Categorical attributes** $a_j$: per-attribute vocabulary $V_j$ + attribute-specific embedding lookup table.
  - **Numerical attributes** $a_j$: **variable-range decimal representation** converting $v_j$ into a fixed-length sequence of $n+1$ discrete tokens:
    $$Q = [O, D_m, D_{m-1}, \dots, D_{m-n+1}]$$
    where $O \in \{\text{'0'}, \dots, \text{'9'}\}$ is the **magnitude order prefix** representing the largest base-10 exponent $m$ ($v_j = \sum_{k=0}^m b_k 10^k$, assuming $v_j < 10^{10}$), and $D_m, \dots, D_{m-n+1}$ are the $n$ most significant decimal digits.
    - **$n = 4$ globally** across all attributes and datasets, chosen from *Age2* by computing the mean ($\mu_S = 2.26$) and SD ($\sigma_S = 0.47$) of significant-digit lengths (after stripping trailing zeros) and taking the first integer $> \mu_S + 2\sigma_S = 3.20$.
    - If $m < n$, $Q$ is right-padded with `'0'` tokens; during decoding, once $O \to m$ is predicted first, the trailing $n - m - 1$ padding tokens are **ignored**, shrinking the active joint distribution to $\min(n+1, m+2)$ tokens.
    - If $m \ge n$, digits beyond the $n$ most significant are truncated (lossy for $\ge 5$ significant digits, e.g., `35967 -> 35960`, visibly confirmed in Figure 12 where all 5-digit `balance` values end in `0.0`).
    - Negative values prepend a sign token $S \in \{\text{'-'}, \text{'+'}\}$. Rational numbers keep the same $Q$ without a decimal-point token (e.g., $3.5 \to [\text{'0'}, \text{'3'}, \text{'5'}, \text{'0'}, \text{'0'}]$). *(Note: values $0 < v_j < 1$ and $v_j = 0$ are not formally covered by $m \in \{0,\dots,9\}$ in Eq. 4, though both `0.0` and `0.35` appear in Figs. 14–19.)*
  - **Row token length:** $\nu = k_{\text{cat}} + k_{\text{num}} \cdot (n + 1)$ tokens embedded via attribute-specific lookup tables.
- **VAE Architecture & Objective (Section 4.1, Appendix D.3, Table 11):**
  - **Encoder $\mathcal{E}_\phi$:** Two-tower multi-head self-attention Transformer (following TabSyn, upgraded from single-head to 8-head attention): separate Mean Encoder ($\boldsymbol{\mu}$) and Log-Variance Encoder ($\log \boldsymbol{\sigma}$), 3 layers, 8 heads, hidden size `72`, latent space size $d = 792$ *(see Anomaly #6 regarding $\nu$-to-792 mapping)*.
  - **Decoder $\mathcal{D}_\varphi$:** **Autoregressive (AR) Transformer decoder** (3 layers, 8 heads, hidden size `72`), starting from `[Start]`. Each block alternates causal multi-head self-attention over previously decoded tokens with multi-head cross-attention to the latent representation $\mathbf{z}$. Attribute-specific linear + `softmax` heads predict posteriors over $V_j$ (or digit/order vocabularies). Inference uses **deterministic `argmax`** decoding; each predicted token is re-encoded and fed back autoregressively.
  - **VAE Training:** Trained on individual rows $R = \{\mathbf{r}_1, \dots, \mathbf{r}_M\}$ treated as i.i.d. (with probability $0.05$ sampling the padding row $\mathbf{p}$ and $0.95$ sampling a real row). Loss is a convex combination of reconstruction loss (token cross-entropy, implied by softmax heads; formula not explicitly written) and $\beta$-weighted KL divergence using TabSyn's adaptive $\beta$ schedule: $\beta_{\max} = 5$, $\beta_{\min} = 0.05$, decay factor $\lambda = 0.7$, `patience = 5`. Optimizer: `AdamW`, `lr = 5e-5`, `dropout = 0.1`, `batch_size = 1,024`.
- **DiT Backbone & Training Objective (Section 3, Section 4, Table 12):**
  - Adapted from **DiT-B** (Peebles & Xie, 2023): `depth = 12`, `num_heads = 12`, `hidden_size (d) = 792`, 1D `frequency-based` positional encoding along the temporal sequence axis. Optimizer: `AdamW`, `lr = 1e-4`, `dropout = 0.1`, `batch_size = 128`.
  - **Objective:** Standard DDPM simplified noise-prediction loss ($L^{\text{Simple}}$):
    $$L(\boldsymbol{\theta})^{\text{Simple}} = \mathbb{E}_{\mathbf{s}_0 \sim q(\mathbf{s}_0),\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),\, t \sim \mathbb{U}(\{1, \dots, T\})} \left[ \|\boldsymbol{\epsilon}_t - \epsilon_{\boldsymbol{\theta}}(\mathbf{s}_t, t)\|_2^2 \right]$$
    with $\mathbf{s}_t = \sqrt{\bar{\alpha}_t}\mathbf{s}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}_t$. Unlike original DiT/IDDPM, TabDiT **does not predict noise variance** $\sigma_{\boldsymbol{\theta}}$ (Section 3, p. 4). Noise schedule shape (linear vs. cosine) and reverse sampler details (DDPM vs. DDIM) are not explicitly specified in the paper.
- **Conditioning Mechanism (Section 4, Appendix D.3):**
  - Parent table row $\mathbf{u} = [w_1, \dots, w_h] \in P$ is encoded by a dedicated encoder $\mathcal{C}_\psi$ (same architecture and field-value representation as $\mathcal{E}_\phi$, disjoint from the VAE, trained jointly with $\mathcal{F}_\theta$).
  - Condition vector $\mathbf{c} = \mathcal{C}_\psi(\mathbf{u})$ is summed with the timestep $t$ MLP embedding and passed through an MLP regressing **adaLN-Zero** parameters $(\boldsymbol{\alpha}, \boldsymbol{\beta}, \boldsymbol{\gamma})$ for every DiT block.
  - **Classifier-Free Guidance (CFG):**
    $$\hat{\mathcal{F}}_\theta(\mathbf{s}_t, t, \mathbf{u}) = \mathcal{F}_\theta(\mathbf{s}_t, t, \emptyset) + s \cdot \left(\mathcal{F}_\theta(\mathbf{s}_t, t, \mathbf{u}) - \mathcal{F}_\theta(\mathbf{s}_t, t, \emptyset)\right)$$
    with condition drop probability $p_d = 0.005$ during training and guidance scale $s = 4$ at inference (selected via PKDD'99 grid search in Table 8 and reused across all datasets).
- **Length / Variable-Length Contract (Section 4.2):**
  - Fixed maximum sequence length $\tau_{\max}$ per dataset (`50` for *Age2*, *Age1*, *Leaving*, *PKDD'99 Financial*, *Airbnb*; `61` for *Rossmann*; `100` for *Large Scale Bank Data*).
  - Adds an `[EoS]` token to **every** attribute vocabulary (including digit vocabularies) and defines a special padding row $\mathbf{p} = [\texttt{[EoS]}, \dots, \texttt{[EoS]}]$.
  - Shorter sequences ($\tau_i < \tau_{\max}$) are right-padded with $\tau_{\max} - \tau_i$ copies of $\mathbf{p}$. Unlike FiT (which masks padding in attention and excludes it from loss), TabDiT **explicitly includes the latent encodings of $\mathbf{p}$ in the DiT diffusion loss**.
  - At inference, $\tau_{\max}$ Gaussian noise vectors are denoised to $\mathbf{z}'_1, \dots, \mathbf{z}'_{\tau_{\max}}$ and decoded row-by-row via $\mathcal{D}_\varphi$; decoding halts at the **first row containing at least one `[EoS]` token**.
  - **Extrapolation contract:** **None** — generated length is hard-capped at $\tau_{\max}$; no length extrapolation beyond $\tau_{\max}$ is supported or evaluated.
- **Parameter Count & NFE (Tables 11–13):**
  - **Parameters:** VAE = **2M**; DiT denoising network = **140M** (total **~142M** for unconditional / `child gt-cond`; **~284M** combined when adding `SR-TabDiT` for `child` and `merged` tasks, as Appendix B states SR-TabDiT shares identical layer/parameter counts).
  - **NFE:** $T = \mathbf{200}$ diffusion steps across all datasets and tasks (**200 NFE** unconditional; **400 denoising evaluations** per sample with CFG $s=4$, plus autoregressive VAE token decoding per generated row).
  - **Reported Training Compute (4× NVIDIA RTX A6000 48 GB, Table 13):** 1–3 h (VAE) + 3–5 h (DiT) on public datasets; 8 h (VAE) + 26 h (DiT) on *Large Scale Bank Data*.
- **Authors' Custom `AR Baseline` (Section 5.2, Appendix B, Fig. 19):**
  - Built by adapting the hierarchical discriminative Transformer of TabBERT / UniTTab (filename `leaving_unittab.PNG`): causal attention in the Sequence Transformer, one tower of TabDiT's VAE encoder as the Field Transformer, TabDiT's AR VAE decoder as output head, and TabDiT's variable-range decimal representation, trained end-to-end via next-token prediction without variational training. For conditional `child`/`merged`, $\mathbf{u}$ is prepended on the left to generate $[\mathbf{u}, \mathbf{x}]$ from `[SoS]`.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (13 / 13 Extracted & Verified Against `iclr2025_conference.tex`)

All 13 compiled tables in `2504.07566v2.pdf` have been extracted verbatim into valid RFC-4180 CSVs in `tables_paper/` and programmatically verified (552/552 numeric tokens, 12/12 `*` provenance markers, and 15/15 `-` missing markers match `iclr2025_conference.tex` identically):

| Table | PDF Page | Section | CSV File | Contents Summary |
| :---: | :---: | :--- | :--- | :--- |
| **Table 1** | 9 | Sec. 5.2 | [table_1.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_1.csv) | *Age2* unconditional ablation (8 variants, single-run `MLD-TS ↓`: TabDiT **50.8** vs. AR Baseline 68.3, Fixed digit 64.0, Parallel VAE 62.2, W/o length pred 61.0, Linear transf 83.7, Quantize 83.8, No cross-att 51.2) |
| **Table 2** | 10 | Sec. 5.3 | [table_2.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_2.csv) | Unconditional generation on *Rossmann*, *Airbnb*, *PKDD'99 Financial* (`MLD-TS ↓`, `LD-SR ↑`; 3 runs mean ± SD; AR Baseline vs. TabDiT) |
| **Table 3** | 10 | Sec. 5.3 | [table_3.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_3.csv) | Unconditional generation on *Age2*, *Age1*, *Leaving* (`MLD-TS ↓`, `LD-SR ↑`; 3 runs mean ± SD; AR Baseline vs. TabDiT) |
| **Table 4** | 10 | Sec. 5.3 | [table_4.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_4.csv) | Conditional generation (`child gt-cond`, `child`, `merged`) on *Rossmann*, *Airbnb*, *Age2*, *PKDD'99 Financial* (`MLD-TS ↓`, `LD-SR ↑`; SDV, REaLTabFormer, AR Baseline, TabDiT; 3 runs; `*` copied from Solatorio & Dupriez 2023) |
| **Table 5** | 15 | App. B | [table_5.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_5.csv) | Parent-table single-row generation (`LD-SR ↑`) on *Rossmann*, *Airbnb*, *Age2*, *PKDD'99 Financial* (SDV, REaLTabFormer, AR Baseline, SR-TabDiT; 3 runs; `*` from Solatorio & Dupriez 2023) |
| **Table 6** | 17 | App. D.1 | [table_6.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_6.csv) | Conditional generation downstream utility (`MLE-TS ↑`) on *Rossmann*, *Airbnb*, *Age2*, *PKDD'99 Financial* (`Original`, SDV, REaLTabFormer, AR Baseline, TabDiT; `child gt-cond` & `child`; 3 runs) |
| **Table 7** | 18 | App. D.2 | [table_7.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_7.csv) | *Large Scale Bank Data* (`child gt-cond`; `MLD-TS ↓`, `LD-SR ↑`, `MLE-TS ↑`; `Original`, AR Baseline, TabDiT; single-run point values, no SD) |
| **Table 8** | 18 | App. D.3 | [table_8.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_8.csv) | *PKDD'99 Financial* CFG hyperparameter grid ($p_d \in \{0.001, 0.005, 0.010, 0.100\} \times s \in \{1..5\}$; `MLD-TS ↓`; 3 runs; best `59.50 ± 10.53` at $p_d=0.005, s=4$) |
| **Table 9** | 19 | App. E | [table_9.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_9.csv) | Dataset statistics across all 7 datasets (total rows, total TS, train/test splits, $\tau_{\max}$, TS & parent field breakdowns) |
| **Table 10** | 20 | App. F | [table_10.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_10.csv) | Dataset-specific training epochs and iterations for TabDiT VAE, TabDiT DiT, SR-TabDiT VAE, and SR-TabDiT DiT |
| **Table 11** | 20 | App. F | [table_11.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_11.csv) | Dataset-independent VAE hyperparameters (16 entries; preserves verbatim row-11 typo `VAE Encoder hidden size` for decoder hidden size) |
| **Table 12** | 21 | App. F | [table_12.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_12.csv) | Dataset-independent DiT denoising network hyperparameters (12 entries) |
| **Table 13** | 21 | App. G | [table_13.csv](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/tables_paper/table_13.csv) | Dataset-specific total training time in hours (VAE and Denoising network) |

> **Note on Commented-Out LaTeX Tables (NOT in Compiled PDF):** `iclr2025_conference.tex` retains four commented-out (`%`) tables reporting single-row $\alpha$-precision and $\beta$-recall: `tab.alpha-beta-Cond` (L1238–1314), `tab.alpha-Uncond-1` (L1320–1352), `tab.alpha-Uncond-2` (L1355–1387), and an extended `tab.large-scale-exp` (L1416–1443). These are **excluded** from the compiled PDF and from `tables_paper/table_1..13.csv` because Appendix C (p. 15) explicitly decided against reporting $\alpha$-precision / $\beta$-recall.

#### Compiled Figures (19 / 19 + 2 Unreferenced v1 TeX Assets)
- Full per-figure inventory, axes, plot-read values, text/caption claims, and visual anomalies are documented in [figures_paper.md](file:///Users/alfa/.gemini/antigravity/scratch/paper4_repro_bench/papers/06_tabdit/figures_paper.md):
  - **Figure 1** (`Architettura_tabdit_v6.pdf`): Architecture schematic.
  - **Figure 2** (`ablation_beta_steps_v2.pdf`): *Age2* joint ablation of diffusion steps $T$ vs. $\beta_{\max}$.
  - **Figures 3–6** (`dist_numerical_*.pdf`): *Airbnb* `secs_elapsed` log-scale distribution comparison across `Quantize`, `Linear transf`, `Fixed digit seq`, and `variable-range`.
  - **Figures 7–10** (`dist_length_*.pdf`): *Airbnb* marginal length distributions and `child gt-cond` signed length error histograms (`W/o length pred` vs. TabDiT; plus 2 unreferenced v1 files `dist_length_diff_baseline.pdf` and `dist_length_diff_our.pdf`).
  - **Figures 11–19** (`samples/*.png`, `*.PNG`): Qualitative 10-row samples for *PKDD'99 Financial* (Figs. 11–13), ***Rossmann* mislabeled as *Airbnb*** (Figs. 14–16), and *Leaving* (Figs. 17–19).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### A. Datasets & Filtering (Table 9, Appendix D.2, Appendix E)

| Dataset | Public / Private | Total Rows | Total Entities (TS) | Train / Test Entities | Avg Rows / Entity | $\tau_{\max}$ | TS Fields (Num / Cat / Date) | Parent Fields (Num / Cat / Date) | Claimed Filtering / Selection |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: | :---: | :---: | :--- |
| **Age2** | Public (`adversarial_sber`) | 3,652,757 | 43,289 | 38,961 / 4,328 (90/10) | 84.4 | 50 | 3 (1 / 1 / 1) | 4 (2 / 2 / 0) | "Entire dataset, without any data filtering" |
| **Age1** | Public (`adversarial_sber`) | 44,117,905 | 50,000 | 45,000 / 5,000 (90/10) | 882.4 | 50 | 3 (1 / 2 / 0) | 0 (no parent) | "Entire dataset, without any data filtering" |
| **Leaving** | Public (`adversarial_sber`) | 490,513 | 5,000 | 4,000 / 1,000 (80/20) | 98.1 | 50 | 6 (1 / 4 / 1) | 0 (no parent) | "Entire dataset, without any data filtering" |
| **PKDD'99 Financial** | Public (Berka) | 1,056,320 | 4,500 | 3,600 / 900 (80/20) | 234.7 | 50 | 6 (2 / 3 / 1) | 5 (0 / 4 / 1) | Full TS; parent restricted to 5 fields: `district_id`, `frequency`, `city`, `region`, account creation date |
| **Rossmann** | Public (Kaggle / RTF) | 68,015 | 1,115 | 892 / 223 (80/20) | 61.0 | 61 | 8 (2 / 5 / 1) | 9 (1 / 8 / 0) | Per REaLTabFormer: "from years 2015–2016 onwards, spanning 2 months of sales data per store" ($68{,}015 / 1{,}115 = 61.0$ exact days = June–July 2015) |
| **Airbnb** | Public (Kaggle / RTF) | 192,596 | 10,000 | 8,000 / 2,000 (80/20) | 19.3 | 50 | 5 (1 / 4 / 0) | 16 (2 / 11 / 3) | Per REaLTabFormer: random sample of 10,000 users restricted to users with $\le 50$ sessions |
| **Large Scale Bank Data** | Private (intl. bank) | 96,040,010 | 110,000 | 100,000 / 10,000 (90.9/9.1) | 873.1 | 100 | 9 (1 / 7 / 1) | 8 (0 / 8 / 0) | Randomly sampled 100K train accounts (~87.3M rows) + 10K disjoint eval accounts; no filtering; $\tau_{\max}=100$ (~1 month) |

#### B. Preprocessing, Scaling, Missingness & Post-Processing (Paper Claims vs. Visual Evidence vs. Gaps)
- **Numerical scaling:** **None.** TabDiT does not apply `MinMax`, `Standard`, quantile, or log scaling; all numerical values are tokenized directly via the variable-range decimal representation $Q$ ($n=4$ digits + magnitude prefix $O$, plus sign token $S$ if negatives exist).
- **Date/time handling (NOT described in prose; inferred from Figures 11–19):** Dates/timestamps are decomposed into discrete integer/categorical sub-columns before encoding:
  - *PKDD'99 Financial*: `year, month, day` (parent) and `Year, Month, Day` (child, 2-digit year).
  - *Rossmann* (Figs. 14–16, mislabeled `airbnb_*.png`): `Date_month, Date_day` (2-column split, no year; **reverse chronological order** `7/31` down to `7/22`).
  - *Leaving* (Figs. 17–19): 6-column split `year, month, day, hour, minute, second`.
- **Missing values & rare-category grouping:** **Not specified in paper text.** Figures 11–13 show explicit `None` and empty/blank categorical entries preserved in `operation` and `k_symbol` on *PKDD'99 Financial*.
- **Truncation / sub-windowing for sequences longer than $\tau_{\max}$:** **Not specified in paper text.** Despite average entity lengths of `84.4` (*Age2*), `882.4` (*Age1*), `98.1` (*Leaving*), `234.7` (*PKDD'99*), and `873.1` (*Large Scale Bank Data*) exceeding $\tau_{\max} \in \{50, 100\}$, the paper never explains whether long series are head-truncated, tail-truncated, or randomly sub-windowed during training and evaluation. *(Table 10 DiT iterations per epoch equal `ceil(train_entities / 128)` exactly across all 6 public datasets, proving 1 sequence per training entity per epoch rather than pre-chunking all windows.)*
- **Post-processing / clamping:** Deterministic `argmax` token decoding in $\mathcal{D}_\varphi$; right-padded digits beyond $m+1$ ignored when $m < n$; sequence decoding terminated at the first row containing any `[EoS]` token. No domain clamping (e.g., non-negativity, accounting balance conservation, or calendar date validity enforcement) is described.

#### C. Split Topology & Authors' Exact Motivation
- **Split Topology Classification:** **`ENTITY_HOLDOUT`** across all 7 datasets (disjoint entities — stores, users, or bank clients — between generator training and evaluation).
  - Exact entity splits: *Rossmann* `892 / 223` (80/20), *Airbnb* `8,000 / 2,000` (80/20), *PKDD'99 Financial* `3,600 / 900` (80/20), *Leaving* `4,000 / 1,000` (80/20), *Age2* `38,961 / 4,328` (90/10), *Age1* `45,000 / 5,000` (90/10), *Large Scale Bank Data* `100,000 / 10,000` (90.9/9.1).
  - **Three-way partition for post-hoc evaluation (Section 5.3 & Appendix C):** Real entities are partitioned into three disjoint sets: (1) generator training data, (2) real half of discriminator training data (paired 50/50 with synthetic data), and (3) real half of discriminator testing data (paired 50/50 with separate synthetic data). All main experiments (Tables 2–6, 8) repeat this 3-way split **3 times** with different random entity splits to report `mean ± SD`. *(The exact sub-split ratio dividing `Testing samples` into discriminator-train vs. discriminator-test is NOT specified in the paper.)*
- **Authors' Exact Motivation for This Split:**
  1. **Direct comparability with REaLTabFormer** (Sec. 5.3 p. 9; App. E p. 18): *"Following the protocol adopted in (Solatorio & Dupriez, 2023), all the experiments of this section have been repeated three times with different random splits of the samples between the generator training data, the discriminators' training data and the testing data"* and *"In Rossmann and Airbnb, we use the same training and testing splits created in (Solatorio & Dupriez, 2023)."*
  2. **Preventing entity memorization & discriminator leakage** (App. C p. 15): *"Real training and testing data do not include data used to train the generator."* Disjoint entities prevent a generator from fooling `MLD-TS` or `LD-SR` by memorizing training entities, and enable evaluating conditional generalization on unseen parent rows $\mathbf{u} \in P_{\text{test}}$ (`child gt-cond`, Sec. 5.3 p. 9).
  3. **Simulating privacy-preserving ML data replacement** (Sec. 1 p. 1; App. C p. 16; App. D.1 p. 17): Testing whether synthetic entities generated from a private training cohort can replace real data for training downstream classifiers (`MLE-TS`) evaluated on unseen real entities.

#### D. Evaluation Protocol & Tasks (Section 5.1, Section 5.3, Appendix B, Appendix C, Appendix D.1)
- **Evaluated Generation Tasks:**
  1. `Unconditional` (Tables 1–3): Sample sequences $\hat{\mathbf{x}}$ from scratch without parent conditioning (all 6 public datasets).
  2. `child gt-cond` (Tables 4, 6, 7, 8): Condition generator on **ground-truth test parent rows** $\mathbf{u} \in P_{\text{test}}$; evaluate generated child sequences $\hat{\mathbf{x}}$ alone (not feasible for SDV per Sec. 5.3).
  3. `child` (Tables 4, 6): Generate synthetic parent rows $\hat{\mathbf{u}}$ (via `SR-TabDiT`, REaLTabFormer parent model, SDV, or AR Baseline left-concatenation), condition child generator on $\hat{\mathbf{u}}$, and evaluate generated child sequences $\hat{\mathbf{x}}$ alone.
  4. `merged` (Table 4): Evaluate joint distribution of $(\hat{\mathbf{u}}, \hat{\mathbf{x}})$ by concatenating $\hat{\mathbf{u}}$ with every row $\mathbf{r}$ of $\hat{\mathbf{x}}$ (for `LD-SR`) or with the `tsfresh` feature vector of $\hat{\mathbf{x}}$ (for `MLD-TS`).
  5. `parent` (Table 5): Evaluate single-row generated parent tables $\hat{\mathbf{u}}$ alone using `LD-SR`.
- **Metric 1 — `MLD-TS ↓` (Machine Learning Detection on Time Series, lower is better, ideal = 50%):**
  - Extracts a fixed-size feature vector from each full time series using **`tsfresh`** (Christ et al., 2018; exact feature set — `Minimal` vs. `Efficient` vs. `Comprehensive` — and categorical encoding inside `tsfresh` are **not specified** in the paper).
  - Trains a **CatBoost** binary classifier (default/unspecified hyperparameters) on a balanced 50% real / 50% synthetic training set (using held-out real entities not seen by the generator) and evaluates raw classification **accuracy** (%) on a disjoint 50/50 real/synthetic test set.
  - For `merged`, concatenates parent row $\mathbf{u}$ to the `tsfresh` feature vector before feeding CatBoost.
- **Metric 2 — `LD-SR ↑` (Logistic Detection on Single Rows, higher is better, ideal = 100%):**
  - Defined in Appendix C Eq. (10) (p. 16) following REaLTabFormer:
    $$\text{LD-SR} = 100 \times (1 - \mu_{RA}), \qquad \mu_{RA} = \frac{1}{F}\sum_{i=1}^F \max(0.5, \text{ROC-AUC}_i) \times 2 - 1$$
    with **$F = 3$** cross-validation folds keeping generator weights fixed.
  - **Classifier claim:** Both Section 5.1 (p. 8) and Appendix C (p. 16) explicitly state the discriminator is a **Random Forest** trained on individual tabular rows, while simultaneously saying *"We use this metric with its corresponding publicly available code (Solatorio & Dupriez, 2023)"* and copying `*` values directly from REaLTabFormer (which uses SDMetrics `LogisticDetection` — see Anomaly #3 below).
- **Metric 3 — `MLE-TS ↑` (Machine Learning Efficiency on Time Series, higher is better, chance = 50%, upper-bounded by `Original`):**
  - Extracts `tsfresh` feature vectors from synthetic child sequences and trains a **CatBoost** binary classifier (tested on real held-out sequences) to predict a binarized parent-table attribute:
    - *Rossmann*: `Promo2` (binary).
    - *Airbnb*: `n_sessions >= 20` (binarized count of sessions — **length-trivial**, see Anomaly #2).
    - *Age2*: `age > 30`.
    - *PKDD'99 Financial*: `region` (Moravia vs. Bohemia including Prague).
    - *Large Scale Bank Data*: **unspecified in paper** (see Anomaly #9).
  - Labeling rule: `child gt-cond` labels synthetic series with real parent attribute values; `child` labels synthetic series with the corresponding synthetic parent attribute values; real test series always use real parent labels.
- **Metrics Explicitly Excluded by Authors:** Dynamic/temporal distance metrics (`F/T/A/1-D1`, daily $W_1$, Sunday persistence) are not part of TabDiT's evaluation. Single-row low-order statistics (marginals, pairwise correlations) and high-order statistics ($\alpha$-precision, $\beta$-recall) are explicitly rejected in Appendix C (though $\alpha$-precision/$\beta$-recall tables remain commented out in `.tex`).
- **Seeds / Synthetic Draws:** 3 random entity splits per main experiment (Tables 2–6, 8); 1 run for Table 1 ablation, Figure 2, and apparently Table 7 (no SDs). Exact random seeds and whether synthetic sample count equals real test count or real train count for `MLE-TS` are not specified.

---

### 1.5 Paper-Internal Anomalies & Stage 2 Forensic Checklist

1. **[CRITICAL — Figure/Dataset Mislabeling] Figures 14, 15, and 16 are captioned and named as *Airbnb* (`airbnb_real.png`, `airbnb_tabdit.png`, `airbnb_rtf.png`) and described in Section H.3 as *Airbnb*, but visually display *Rossmann*!** All three images show Rossmann's 9 parent columns (`CompetitionDistance`, `StoreType`, `Promo2`, etc.) and 8 child fields (`Open`, `Promo`, `Customers`, `Sales`, `Date_month`, `Date_day`) in **reverse chronological order** (`July 31` down to `July 22`).
2. **[CRITICAL — Label/Conditioning Triviality on *Airbnb*] Parent table contains `n_sessions` (exact child sequence length):**
   - Causes `MLE-TS` on *Airbnb* (predicting `n_sessions >= 20` from `tsfresh` sequence features) to be trivially `100.00 ± 0.00` for `Original`, `AR Baseline (child gt-cond)`, and `TabDiT (child gt-cond)` (Table 6).
   - Explains why Figure 10 (`child gt-cond` length error $\tau_{\hat{\mathbf{x}}} - \tau_{\mathbf{x}}$) collapses to a ~94% spike at zero: the ground-truth length was handed to TabDiT inside $\mathbf{u}$!
3. **[CRITICAL — `LD-SR` Classifier Contradiction & Mixed-Protocol Table 4/5]:**
   - Text (Sec. 5.1 & App. C) calls `LD-SR` *"Logistic Detection"* yet explicitly claims the classifier is a **Random Forest**, while claiming to run REaLTabFormer's public code (which historically uses SDMetrics `LogisticDetection` = Logistic Regression) AND pasting `*` numbers from Solatorio & Dupriez (2023) directly into the same columns as TabDiT's own runs.
   - Look at the massive discontinuity in Table 4 for REaLTabFormer on *Airbnb*: reproduced `child gt-cond` LD-SR = **`86.17 ± 1.29`**, whereas paper-copied `child` LD-SR = **`30.48* ± 0.79`** (56-point drop!). Must inspect the exact classifier and `LD-SR` implementation in Stage 2.
4. **[CRITICAL — Systematic `child` < `child gt-cond` Inversion in Table 4 `MLD-TS`]:**
   - Across **all 4 datasets**, both **TabDiT** and **REaLTabFormer** obtain *better* (lower) `MLD-TS` when conditioned on **synthetic parents** (`child`) than when conditioned on **ground-truth test parents** (`child gt-cond`)! For REaLTabFormer the gap is enormous: *Rossmann* `98.90 -> 64.83`, *PKDD'99* `97.87 -> 59.33`, *Age2* `66.77 -> 52.97`, *Airbnb* `63.63 -> 57.77`. For TabDiT: *Rossmann* `72.20 -> 64.03`, *Airbnb* `51.10 -> 49.33`, *Age2* `51.40 -> 50.47`, *PKDD'99* `59.50 -> 51.80`. Meanwhile `LD-SR` moves in the opposite direction (`child gt-cond` > `child`). Why does synthetic parent conditioning make sequences dramatically *harder* for CatBoost+`tsfresh` to distinguish from real test sequences? (Possible split/sample-size/length or `tsfresh` artifact — high-priority Stage 2 check!)
5. **[HIGH — Possible VAE Full-Dataset Leakage Implied by Table 10 Iterations]:**
   - While TabDiT DiT iterations/epoch match `ceil(train_entities / 128)` *exactly* across all 6 public datasets (`Age2`: 305, `Age1`: 352, `Leaving`: 32, `PKDD'99`: 29, `Rossmann`: 7, `Airbnb`: 63), **TabDiT VAE** iterations/epoch $\times 1{,}024$ imply:
     - *Age1*: `43,020 × 1,024 = 44,052,480` rows/epoch vs. `44,117,905` **total** rows (**99.85%** of all rows, vs. 90% train split = 39.7M!).
     - *Age2*: `3,519 × 1,024 = 3,603,456` vs. `3,652,757` total (**98.6%** vs. 90% train).
     - *PKDD'99*: `983 × 1,024 = 1,006,592` vs. `1,056,320` total (**95.3%** vs. 80% train).
     - *Leaving*: `432 × 1,024 = 442,368` vs. `490,513` total (**90.2%** vs. 80% train).
     - *Rossmann*: `60 × 1,024 = 61,440` vs. `68,015` total (**90.3%** vs. 80% train = 54,412 rows).
     - *Airbnb*: `136 × 1,024 = 139,264` vs. `192,596` total (**72.3%**).
   - Even adding 5% `[EoS]` padding rows (`÷ 0.95`) does not explain *Age1* (99.85%), *PKDD'99* (95.3%), or *Rossmann* (90.3% vs. `54,412/0.95 = 57,276`). Stage 2 must check whether the VAE was trained on the entire dataset (leaking test entities) or whether batch size / sampling differed!
6. **[HIGH — Architectural Ambiguity: VAE `hidden_size = 72` & $\nu$ Tokens vs. Dataset-Independent `d = 792`]:**
   - Section 4.1 (p. 6) says the decoder cross-attends to *"the $\nu$ embedding vectors of $\mathbf{z}$"*, where $\nu = k_{\text{cat}} + k_{\text{num}}(n+1)$ varies by dataset, yet Table 11 lists a dataset-independent `VAE latent space size (d) = 792` ($= 11 \times 72$) and `VAE Encoder hidden size = 72`. How variable-$\nu$ token outputs map into fixed $d = 792$ is undocumented.
7. **[HIGH — Figure 7 Contradicts Text Description of `W/o length pred`]:**
   - Text (Sec. 5.2 & App. H.2) claims `W/o length pred` samples lengths from a **"mono-modal Gaussian distribution"**, yet Figure 7 (`dist_length_baseline.pdf`) clearly displays a heavily **right-skewed** decaying distribution peaking at ~7.8% around length 2–3 (not a Gaussian bell curve).
8. **[MEDIUM — SR-TabDiT Batch Size Contradicts Appendix F Claim]:**
   - Appendix F (p. 20) claims *"both TabDiT and SR-TabDiT share the same hyperparameter values"* (Table 12: `Batch size = 128`), yet Table 10 `SR-TabDiT Denoising network` iterations/epoch equal `18` for *PKDD'99* (`3,600 / 200`), `40` for *Airbnb* (`8,000 / 200`), `9` for *Rossmann* (`ceil(892 / 100)`), and `170` for *Age2* — not `batch_size = 128`. Also *Large Scale Bank Data* DiT iterations/epoch = `118,400 / 180 = 657.8` vs. `ceil(100,000 / 128) = 782`.
9. **[MEDIUM — Underspecified Preprocessing, Truncation, `tsfresh`, Noise Schedule, and Bank Target]:**
   - No description of how series with $> \tau_{\max}$ rows are truncated/windowed (crucial for *Age1* avg 882 rows vs. $\tau_{\max}=50$ and *PKDD'99* avg 235 rows vs. $\tau_{\max}=50$).
   - No specification of `m` for values $0 \le v_j < 1$ (despite `0.0` in Rossmann and `0.35` in Fig. 19).
   - No specification of `tsfresh` feature preset, CatBoost hyperparameters, discriminator train/test split ratio, diffusion $\beta_t$ noise schedule / reverse sampler, or the *Large Scale Bank Data* `MLE-TS` binary classification target.
10. **[MEDIUM — Test-Set Hyperparameter Tuning on *PKDD'99* & Sub-50% `MLD-TS`]:**
    - CFG hyperparameters ($p_d=0.005, s=4$) were selected via Table 8 grid search directly on *PKDD'99* `child gt-cond` (noisy cell: `59.50 ± 10.53`, adjacent `s=3`: `72.47 ± 14.95`, `s=5`: `75.00 ± 12.30`) and reused directly as the Table 4 result.
    - Raw accuracy `MLD-TS` can dip below 50% (*Airbnb* TabDiT `child` = `49.33 ± 1.18`, Fig. 2 `β_max=5, T=200` $\approx 49.7\%$).
11. **[LOW — Minor Typos / Notation Glitches in Paper Text & Tables]:**
    - **Table 11 row 11:** Prints `VAE Encoder hidden size | 72` twice instead of `VAE Decoder hidden size | 72`.
    - **Appendix F text (pp. 20–21):** Refers to denoising network as $\mathcal{F}_\phi$ instead of $\mathcal{F}_\theta$.
    - **Appendix H.1 (p. 21):** Calls 360-second quantization bins *"360 seconds (1 hour)"* (360 s = 6 minutes).
    - **Section 5.1 (p. 8):** Imprecisely describes `LD-SR` as *"the ROC-AUC scores of the discriminator (the higher the better $\uparrow$)"* (higher raw ROC-AUC is worse; Appendix C Eq. 10 clarifies it is $100 \times (1 - \mu_{RA})$, where `ROC - AUC` is typeset with a minus sign).
    - **Appendix E (p. 18):** Copies REaLTabFormer's phrasing *"from the years 2015–2016 onwards, spanning 2 months"* for Rossmann (dataset actually ends July 31, 2015; 2 months = June–July 2015 = 61 days).
    - **`iclr2025_conference.bib` L70:** Bibkey `tashiro2021csdi` actually cites Zheng & Charoenphakdee (2022, TabCSDI) instead of Tashiro et al. (2021).

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance & Complete File Inventory

- **Repository URL:** `https://github.com/fabriziogaruti/TabDiT`
- **Branch:** `main` (`origin/main`)
- **Exact Commit SHA:** `cbb2b9a4866b0071ed9150a552704db188c33d4b` (`Update README.md`)
- **License:** **Apache License 2.0** (`LICENSE`, 201 lines, standard template with unfilled `[yyyy] [name of copyright owner]` footer at `LICENSE:189`).
- **Complete Repository Contents (16 non-`.git` files; 9 Python files totaling 1,604 LOC):**

| File Path | Lines | Role & Key Findings |
| :--- | :---: | :--- |
| `README.md` | 11 | Claims *"Official PyTorch implementaton of paper Diffusion Transformers for Tabular Data Time Series Generation"* (`README.md:2`), but only directs users to `run_experiments.sh` (`README.md:11`). |
| `CODE_README.md` | 16 | Confirms repo scope is evaluation-only (`run_experiments.sh`, `config_general.py`, `discriminator_MLD_TS.py`, `args.py`, `testing/test_utils.py`, `dataset/discriminator.py`). |
| `LICENSE` | 201 | Apache License 2.0. |
| `env.yml` | 400 | Full Linux conda export (`prefix: /home/andrej/miniconda3/envs/tabdit`, `env.yml:400`) with CUDA 11.7 Linux pins (`env.yml:26–32, 76, 163–164`) and conflicting pip `torch==1.13.1` (`env.yml:378`) vs. conda `pytorch=2.0.1` (`env.yml:163`). |
| `args.py` | 93 | CLI argument parser (`define_ablation_parser`, `change_ablation_config`) for discriminator scripts. |
| `configs/config_general.py` | 31 | Default `CONFIG_DICT`: `dataset_name_to_use='age1'`, `seed=9`, `discriminator_model='catboost'`, `categorical_data_usage='ordinal'`, `use_minimal_feature=True`, `use_parent_table=False`, `test_split_percentage=0.20`, `seq_len_max=-1`, `use_generated_data_efficacy=True`, plus `regression_fields` for the 6 public datasets (`configs/config_general.py:2–29`). |
| `run_experiments.sh` | 427 | Launches `discriminator_MLD_TS.py`, `discriminator_LD_SR.py`, and `discriminator_MLE_TS.py` across 6 public datasets (unconditional) and 4 conditional datasets (`child_gt_s0`, `merged_s0`) — **single seed `s0` only**. |
| `generated_data/README.md` | 4 | Points to Prometeia corporate SharePoint folder for pre-generated data (`generated_data/README.md:2`). No `.parquet` or raw data files are committed in git. |
| `dataset/discriminator.py` | 107 | `DiscriminatorDataset` loading `true_trans.parquet`, `generated_trans.parquet`, and optionally `true_parent.parquet` / `generated_parent.parquet`. |
| `dataset/efficacy.py` | 132 | `EfficacyDataset` loading real or generated `.parquet` tables and computing binary `MLE-TS` targets for `age2`, `pkdd99`, `rossmann`, `airbnb`, and private `bbpm_categorizzato` (`dataset/efficacy.py:70–86`). |
| `discriminator_MLD_TS.py` | 216 | `MLD-TS` evaluator: `LabelEncoder` + `tsfresh` + CatBoost/XGBoost 6-config grid search + binary metrics. |
| `discriminator_LD_SR.py` | 118 | `LD-SR` wrapper loading `.parquet` files and calling `print_statistics_ld(..., nr_seed_train_ld=1, nr_seed_split_dataset=1)` (`discriminator_LD_SR.py:88–92`). |
| `discriminator_MLE_TS.py` | 149 | `MLE-TS` evaluator: extracts `tsfresh` features separately on real and generated `EfficacyDataset`, trains CatBoost on 80% of generated (or real) held-out data, evaluates on 20% of real held-out data. |
| `testing/test_utils.py` | 123 | `binary_results_from_predictions` & `print_statistics_binary` (computes AUC, PR-AUC, accuracy at `thr=0.5`, plus test-set-tuned optimal F1 and G-mean thresholds; saves `main_statistics.json` and ROC/PR PNGs). |
| `testing/test_utils_logistic_detection.py` | 635 | Patched copy of SDMetrics `HyperTransformer` (`OneHotEncoder(handle_unknown="ignore")`), `DetectionMetric` (`StratifiedKFold(n_splits=2)`!), `LogisticDetection`, `RandomForestDetection`, and `print_statistics_ld`. |
| `.vscode/launch.json` | 40 | Developer VS Code debug config referencing non-existent `discriminator_RF_seq.py` and typo path `./generated_data/czecpkdd99h/merged_s0` (`.vscode/launch.json:22, 27`). |

### 2.2 Model Training, Sampling & Pre-Generated Data Verification

- **CRITICAL FINDING — ZERO Model Training or Sampling Code:** Despite `README.md:2` claiming *"Official PyTorch implementaton"*, there is **no VAE, no variable-range decimal encoder/decoder, no DiT denoiser, no `SR-TabDiT`, no `AR Baseline` (UniTTab), no training script, and no sampling script** anywhere in `cbb2b9a4`. `torch` is imported solely to subclass `torch.utils.data.dataset.Dataset` (without even implementing `__getitem__`, `dataset/discriminator.py:6–9`, `dataset/efficacy.py:6–9`) and to call `torch.manual_seed(seed)`.
- **Pre-Generated Synthetic Data Link Check (`generated_data/README.md:2`):**
  - URL: `https://prometeiaspa-my.sharepoint.com/:f:/g/personal/fabrizio_garuti_prometeia_com/En99gQg2A9dFqStQBGR3sHEBieoxEs4H22UsdF3oQS5pXw`
  - Lightweight `curl -I` check (2026-12-28): Returned `HTTP/2 200` (`sharepointerror: 0`, `content-type: text/html; charset=utf-8`, `content-length: 145711`, `x-databoundary: EU`, `x-ms-invokeapp: 1; RequireReadOnly`).
  - Interpretation: The corporate SharePoint shared folder link is live/unexpired, **not** a direct scripted tarball/parquet download URL (serves the SharePoint web UI requiring interactive/browser download or SharePoint API traversal), and `run_experiments.sh` expects pre-extracted folders under `./generated_data/<dataset>/{uncond_s0,child_gt_s0,merged_s0}/` containing `true_trans.parquet`, `generated_trans.parquet`, `true_parent.parquet`, and `generated_parent.parquet`.
- **Internal Private-Dataset Leak (`bbpm_categorizzato`):**
  - `dataset/efficacy.py:78–83` reveals the internal name of the paper's private *Large Scale Bank Data*: **`bbpm_categorizzato`** (with binary `MLE-TS` target `float(eta_range) > 40`, mapping `'None'` to `True`!).
  - `testing/test_utils_logistic_detection.py:605` leaks an internal checkpoint path: `/home/andrej/checkpoints/bbpm_categorizzato_18/decode_DIT_v13/big3_dit_digit_decoder_beta5_tabsyn_var1_1M_50_pad_s50_cp/M1` (confirming internal training lived outside this repo under `/home/andrej/`).

### 2.3 Data Acquisition, Preprocessing & `ENTITY_HOLDOUT` Split Construction Code

- **Data Acquisition & Split Construction Scripts:** **ABSENT.** Zero scripts exist to download raw data, filter *Rossmann* (June–July 2015, 61 days) or *Airbnb* ($\le 50$ sessions, 10k users), decompose date columns, truncate sequences $> \tau_{\max}$, or construct the `ENTITY_HOLDOUT` splits (`892/223`, `8k/2k`, `3.6k/900`, `38,961/4,328`, `45k/5k`, `4k/1k`). All entity splits, filtering, date ordering (e.g., *Rossmann* reverse chronological order observed in Stage 1 Figs. 14–16), and $\tau_{\max}$ truncation were performed upstream before exporting `true_trans.parquet` and `generated_trans.parquet`.
- **Evaluator-Side Loading & Truncation (`dataset/discriminator.py:49–50, 65–107`; `dataset/efficacy.py:60–61, 91–132`):**
  - Missing values (`NaN`/`None`) in both child and parent `.parquet` tables are replaced with the literal string `'None'` (`nanNone` + `fillna("None")`, `dataset/discriminator.py:39–40, 79–81, 103–106`; `dataset/efficacy.py:41–42, 105–107, 128–131`).
  - `seq_len_max` supports head truncation (`user_data.head(self.seq_len_max)`), but `run_experiments.sh` passes `--seq_len_max=-1` (`float('inf')`) in **every single command**, disabling evaluator-side truncation.
  - All parent columns are cast to `str` (`dataset/discriminator.py:105`; `dataset/efficacy.py:130`). If `generated_parent.parquet` is absent (as in `child_gt_s0`), both dataset loaders duplicate `true_parent.parquet` as the generated parent (`dataset/discriminator.py:90–95`; `dataset/efficacy.py:115–120`).
  - `configs/config_general.py:21–28` defines exact continuous `regression_fields` per dataset: `age1: ['amount_rur']`, `age2: ['transaction_amt']`, `airbnb: ['secs_elapsed']`, `pkdd99: ['amount_trans', 'balance']`, `leaving: ['amount']`, `rossmann: ['Customers', 'Sales']`. Every other child column (including decomposed date columns) is treated as categorical (`discriminator_MLD_TS.py:36–37`).

### 2.4 Forensic Line-by-Line Audit of Evaluation Scripts

#### A. `MLD-TS` (`discriminator_MLD_TS.py` + `dataset/discriminator.py` + `testing/test_utils.py`)
- **`tsfresh` Feature Set (`configs/config_general.py:12`; `discriminator_MLD_TS.py:63–68`):**
  - `run_experiments.sh` never overrides `--use_minimal_feature`, so every experiment uses `use_minimal_feature = True` → **`tsfresh.feature_extraction.MinimalFCParameters()`**.
  - `MinimalFCParameters()` computes ONLY 10 order-invariant univariate summaries per column (`sum_values`, `median`, `mean`, `length`, `standard_deviation`, `variance`, `root_mean_square`, `maximum`, `absolute_maximum`, `minimum`). **It contains ZERO temporal-order, lag, autocorrelation, trend, or sequential features — it is 100% invariant to random row shuffling!**
  - *(Note: Even under the unused `use_minimal_feature=False` branch with `EfficientFCParameters()`, `discriminator_MLD_TS.py:72` runs `calculate_relevance_table` using all labels **before** `train_test_split` [feature-selection leakage!], and line 77 sorts fallback `p_value` with `ascending=False` [selecting the 100 **least** relevant features!].)*
- **Categorical Encoding & Fit Scope (`discriminator_MLD_TS.py:36–37, 53–59`):**
  - `run_experiments.sh` passes `--categorical_data_usage="ordinal"` everywhere.
  - All non-regression columns are cast to `str` and passed through `sklearn.preprocessing.LabelEncoder()` fit on the **entire concatenated real + generated DataFrame before `train_test_split`** (`discriminator_MLD_TS.py:54–59`), then converted to `float` so `tsfresh` computes `mean/std/min/max/sum` over arbitrary alphabetical integer codes.
- **CRITICAL BUG — Unaligned `user_id` Label & Parent Scrambling (`dataset/discriminator.py:44–47`; `discriminator_MLD_TS.py:61, 68, 87, 136`):**
  - `dataset/discriminator.py:44–47` builds `self.labels` and `self.dataset_dataframe` in `groupby(by=['user', 'type_trans_discriminator'])` order (which sorts **numerically** on `user` when `user` is integer) and forms string IDs `user_id = f'{user_code[0]}-{user_code[1]}'`.
  - `discriminator_MLD_TS.py:68` calls `extract_features(df_transformed, column_id="user_id", ...)`, which returns rows sorted **lexicographically by string `user_id`** (`'10-generated'` before `'2-real'`).
  - `discriminator_MLD_TS.py:61, 87` creates `y = pd.Series(dataset.labels).astype(int)` **without reindexing to `extracted_features.index`**. Verified locally on 4 dummy entities (`[1, 2, 10, 100]`): `groupby(['user','type'])` gives `[1, 0, 1, 0]` while `tsfresh` string-index order has true labels `[1, 1, 0, 0]` (50% label corruption!).
  - Furthermore, for `merged` (`use_parent_table=True`), `discriminator_MLD_TS.py:136` executes `df_dataset['user_id'] = dataset.dataset_dataframe['user_id'].unique()` — stamping numeric-order `user_id` strings onto lexicographic-order `tsfresh` rows before merging `dataset_parent_data`!
  - **Conditional trigger:** When real and generated share identical `user` IDs (as in `child gt-cond`), every `u` has both `'{u}-generated'` and `'{u}-real'` adjacent (`'generated' < 'real'`), so `[1, 0, 1, 0, ...]` accidentally stays aligned. Whenever real and generated have **disjoint numeric `user` IDs** (e.g., synthetic users `0..N-1` vs. original held-out store/account IDs in `child`/`merged`/`uncond`), labels and parent rows silently scramble, driving CatBoost accuracy toward 50%!
- **CRITICAL CRASH BUG — `merged` Parent Integer Cast (`dataset/discriminator.py:105` vs. `discriminator_MLD_TS.py:131`):**
  - `dataset/discriminator.py:105` casts all parent columns to `str`; then `discriminator_MLD_TS.py:131` forces `dataset_parent_data[col] = dataset_parent_data[col].astype(np.int64)`. This crashes with `ValueError` on any string parent value (e.g., `'south Moravia'`, `'a'`, `'Jan,Apr,Jul,Oct'`) or float string (e.g., `'1420.0'`) — yet `dataset/efficacy.py:73` expects string `'Moravia'` inside the exact same `./generated_data/pkdd99/merged_s0/true_parent.parquet` directory (`run_experiments.sh:373, 402`), making `discriminator_MLD_TS.py` (`merged`) and `discriminator_MLE_TS.py` mutually incompatible on `pkdd99/merged_s0`!
- **Split, CatBoost Grid & Reporting (`discriminator_MLD_TS.py:148–192`; `testing/test_utils.py:46–121`):**
  - Outer split: `train_test_split(df_dataset, y, test_size=0.20, random_state=9)` (80% disc-train / 20% disc-test of the held-out real + synthetic entities; on *Rossmann* 223+223=446 entities → only **90 test entities**!).
  - Inner validation split: 20% of `X_train` (`random_state=9`) to grid-search `n_estimators ∈ [10, 15, 20] × max_depth ∈ [10, 15]` (6 configs) by `accuracy_score`, then refit on `X_train`. **`CatBoostClassifier` is instantiated without `random_seed`** (`discriminator_MLD_TS.py:162, 182`).
  - `print_statistics_binary` (`testing/test_utils.py:64–82, 105–121`) logs accuracy at `thr=0.5` (`probs > 0.5`), plus test-set-tuned optimal F1 and G-mean threshold metrics (potential threshold-overfitting trap if misread).

#### B. `LD-SR` (`discriminator_LD_SR.py` + `testing/test_utils_logistic_detection.py`)
- **Classifier(s) (`testing/test_utils_logistic_detection.py:441–485, 558`):**
  - `print_statistics_ld` loops over **BOTH** `["logistic", "randomforest"]` (`line 558`) and writes both into `ld_statistics.json`:
    - `LogisticDetection`: `Pipeline([('imputer', SimpleImputer()), ('scalar', RobustScaler()), ('classifier', LogisticRegression(solver='lbfgs', max_iter=5000))])` (`lines 444–448, 468`).
    - `RandomForestDetection`: Same `SimpleImputer + RobustScaler` pipeline with `RandomForestClassifier(n_estimators=100, max_depth=5, n_jobs=25, oob_score=False)` (`line 484`), set as default in `report_logistic(..., classifier="randomforest")` (`line 493`).
- **CV Folds, Seeds & Score Scale (`testing/test_utils_logistic_detection.py:399–407`; `discriminator_LD_SR.py:88–92`):**
  - **`StratifiedKFold(n_splits=2, shuffle=True)`** (`line 399`) — **2 folds**, NOT 3 folds ($F=3$) as claimed in Appendix C! And `StratifiedKFold` has **no `random_state`**, relying only on global `np.random.seed(ld_seed)` (`line 497`), while `discriminator_LD_SR.py:91–92` hardcodes `nr_seed_train_ld=1, nr_seed_split_dataset=1` (single run with seed `0`).
  - **Row-level entity leakage:** `join_on` (`'user'`) is dropped (`lines 513–516`) before row-level `StratifiedKFold`, so rows from the same entity appear in both train and test folds.
  - **Preprocessing fit scope & mutable class-attribute bug:** `HyperTransformer` (`lines 150–252`) fits mean imputation and `OneHotEncoder(handle_unknown="ignore")` on **all real rows before CV splitting** (`lines 381–383`), and stores `column_transforms = {}` and `column_kind = {}` as **mutable class attributes** (`lines 157–158`) shared across instances.
  - **Scale:** Returns `1 - np.mean(scores) ∈ [0, 1]` (`line 407`), whereas paper tables multiply by 100 (`[0, 100]`).
  - **`merged` join:** `real_child.merge(real_parent, on='user')` and `syn_child.merge(syn_parent, on='user')` (`lines 509–510`).

#### C. `MLE-TS` (`discriminator_MLE_TS.py` + `dataset/efficacy.py`)
- **Exact Binary Targets (`dataset/efficacy.py:70–86`):**
  - `age2`: `float(age) > 30` (`line 71`)
  - `pkdd99`: `'Moravia' in region` (`line 73`)
  - `rossmann`: `Promo2` (`line 75`, stored as string `'0'`/`'1'` after `astype(str)` at `line 130`, then cast via `labels.astype(int)` at `discriminator_MLD_TS.py:87`)
  - `airbnb`: `int(n_sessions) >= 20` (`line 77` — **confirms length-trivial target**, since `n_sessions` is the exact child sequence length and `MinimalFCParameters` includes `length`!)
  - `bbpm_categorizzato` (private *Large Scale Bank Data*): `float(eta_range) > 40` if `!= 'None'` else `True` (`lines 78–83`)
- **CRITICAL BUG — Separate `LabelEncoder` Fit on Real vs. Generated (`discriminator_MLE_TS.py:52, 70`):**
  - `extract_ts_features` is called **independently** on `dataset` (real, `line 52`) and `dataset_generated` (synthetic, `line 70`). Under `--categorical_data_usage="ordinal"`, each call fits a brand-new `LabelEncoder()` (`discriminator_MLD_TS.py:55–57`) on its own vocabulary! Any missing or extra category in the generated bank silently shifts all subsequent integer codes between `X_train` (generated) and `X_test` (real), corrupting all `tsfresh` categorical aggregates (`mean`, `sum`, `std`, `min`, `max`).
- **Discarded 20% of Synthetic Training Bank & Tiny Test Size (`discriminator_MLE_TS.py:60, 79`):**
  - `X_train, X_test, y_train, y_test = train_test_split(df_dataset, y, test_size=0.20, random_state=9)` splits the **held-out test parquet** 80/20 (only 20% of held-out real entities are evaluated: e.g., **45 stores on *Rossmann***, **180 accounts on *PKDD'99*** — explaining the ±8–10% SDs in Table 6!).
  - When `use_generated_data_efficacy=True`, `line 79` also splits `df_dataset_gen` 80/20 and **discards 20% of generated sequences** (`X_train, _, y_train, _ = train_test_split(...)`), then splits `X_train` 80/20 again (`line 87`) for CatBoost 6-config grid search (`n_estimators ∈ [10,15,20]`, `max_depth ∈ [10,15]`, no `random_seed`).

### 2.5 Dependencies & Build Risk

- **AST Syntax Check:** All 9 `.py` files pass `ast.parse` cleanly with zero syntax errors.
- **Custom C++/CUDA Extensions:** **None.** The 9 evaluator files use only standard pure-Python / wheel packages (`pandas`, `numpy`, `pyarrow`, `scikit-learn`, `catboost`, `xgboost`, `tsfresh`, `sdmetrics`, `joblib`, `loguru`, `tqdm`, `matplotlib`, `seaborn`, and `torch` solely for `Dataset` & `manual_seed`).
- **`env.yml` Build Risk:** **HIGH if used verbatim** — `env.yml` exports Linux-specific conda binaries (`ld_impl_linux-64`, `cuda-runtime=11.7.1`) AND contains an internal conflict between conda `pytorch=2.0.1` (`env.yml:163`) and pip `torch==1.13.1` (`env.yml:378`). It will fail on macOS or modern CUDA 12+ Linux, **but a clean minimal `venv` installs the evaluator dependencies cleanly without errors**.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim) | Stage 2 (Official Repo Reality, `cbb2b9a4`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **Model Training & Sampling Code** | Paper App. C fn. 1 says *"evaluation protocol code"*; repo `README.md:2` claims *"Official PyTorch implementaton of paper..."*. | **ZERO** model code: no VAE, variable-range decimal codec, DiT, `SR-TabDiT`, `AR Baseline`, training loop, or sampling script anywhere in the 16-file repo. Only 9 evaluator `.py` scripts + SharePoint link (`generated_data/README.md:2`). | **BLOCKER** — TabDiT cannot be trained or sampled from scratch from the official repo. |
| **Data Download, Preprocessing & `ENTITY_HOLDOUT` Split Code** | Claims exact splits (`892/223`, `8k/2k`, `3.6k/900`, `38,961/4,328`, `45k/5k`, `4k/1k`) repeated over **3 random splits** (Sec. 5.3, App. E). | **ABSENT.** Zero raw data loaders, filtering, date splitting, $\tau_{\max}$ truncation, or split scripts. `run_experiments.sh` only references single-seed pre-exported `*_s0` `.parquet` folders. | **BLOCKER** — Cannot verify raw row counts, Rossmann ordering, $\tau_{\max}$ truncation, or Stage 1 VAE leakage hypothesis directly in code. |
| **`LD-SR` CV Folds** | App. C (p. 16, Eq. 10): **$F = 3$** cross-validation folds. | `testing/test_utils_logistic_detection.py:399`: `StratifiedKFold(n_splits=2, shuffle=True)` — **2 folds**, no `random_state`, row-level split (same entity spans train/test). | **HIGH** — Direct quantitative mismatch with paper Eq. (10) & REaLTabFormer's 3-fold SDMetrics. |
| **`LD-SR` Classifier (RF vs. LR) & Mixed `*` Tables** | Sec. 5.1 & App. C call it *"Logistic Detection (a Random Forest)"*, yet copy `*` numbers from REaLTabFormer (SDMetrics `LogisticDetection` = Logistic Regression, 3-fold) into Tables 4 & 5. | `testing/test_utils_logistic_detection.py:454–485, 558` computes **BOTH** `LogisticRegression(max_iter=5000)` and `RandomForestClassifier(n_estimators=100, max_depth=5)` (default `classifier="randomforest"` at `line 493`) under 2-fold CV, with `HyperTransformer` fit on all real rows before CV (`lines 381–383`) and mutable class dicts (`lines 157–158`). | **CRITICAL** — Confirms Tables 4–5 mix incompatible classifiers/fold counts across `*` copied baselines vs. TabDiT runs (explaining REaLTabFormer Airbnb `86.17` vs. `30.48*`). |
| **`MLD-TS` Temporal Coherence vs. `tsfresh` Preset** | Sec. 5.1 motivates `MLD-TS` specifically to catch temporal incoherence such as out-of-order dates (e.g., REaLTabFormer Fig. 13). | `configs/config_general.py:12` + `run_experiments.sh` + `discriminator_MLD_TS.py:63–68` use **`MinimalFCParameters()`** (10 order-invariant summaries: `sum/mean/median/std/var/rms/min/max/abs_max/length`). **100% blind to row ordering!** | **CRITICAL** — `MLD-TS` as coded cannot detect date scrambling at all; only measures per-entity bag-of-rows marginals + length. |
| **`MLD-TS` Label & Parent Alignment Bug (`child` < `child gt-cond` Inversion)** | Table 4 paradoxically shows `child` beating `child gt-cond` across all 4 datasets for both TabDiT and REaLTabFormer (up to 38.5 points!). | `dataset/discriminator.py:44–47` builds `labels` in numeric `(user, type)` order, whereas `discriminator_MLD_TS.py:68` (`tsfresh`) returns features sorted lexicographically by string `user_id` (`'{user}-{type}'`) without reindexing `y` (`lines 61, 87`) or parent merge (`line 136`). | **CRITICAL BUG** — Proven label/parent scrambling whenever real & synthetic have disjoint numeric `user` IDs (plausible root cause of Table 4 `child` < `child gt-cond` inversion). |
| **`MLD-TS` `merged` Parent Integer Cast Crash** | Table 4 reports `merged` `MLD-TS` on *Rossmann*, *Airbnb*, *Age2*, *PKDD'99*. | `dataset/discriminator.py:105` casts parents to `str`, then `discriminator_MLD_TS.py:131` casts to `np.int64` — crashing on string/float parent values, contradicting `dataset/efficacy.py:73` (`'Moravia' in region`) on the same `pkdd99/merged_s0` directory (`run_experiments.sh:373, 402`). | **HIGH BUG** — `merged` `MLD-TS` and `MLE-TS` cannot run cleanly on the same `pkdd99/merged_s0` parquet schema without a fix. |
| **`MLD-TS` & `MLE-TS` Categorical Encoding & Leakage** | Paper omits categorical encoding, CatBoost hyperparameters, and disc train/test split ratio. | `discriminator_MLD_TS.py:55–59` fits `LabelEncoder` on combined real+gen (`MLD-TS`, leak before split) and **two separate `LabelEncoder`s** on real vs. generated in `MLE-TS` (`discriminator_MLE_TS.py:52, 70`, silent category-code drift!); outer 80/20 split (`seed=9`), inner 80/20 grid over `n_estimators ∈ [10,15,20] × max_depth ∈ [10,15]` without `CatBoostClassifier(random_seed=...)`; `MLE-TS` discards 20% of generated data (`line 79`) and evaluates on 20% of test split (45 stores on *Rossmann*). | **HIGH** — Unspecified shallow-tree/deep-depth grid (`10–20` trees, depth `10–15`), non-deterministic CatBoost, and broken `MLE-TS` ordinal encoding. |
| ***Airbnb* `n_sessions` Trivial `MLE-TS` Target** | App. D.1 states target is `n_sessions >= 20`; Table 6 gets `100.00 ± 0.00`. | Confirmed verbatim at `dataset/efficacy.py:77` (`int(user_parent_data['n_sessions'].iloc[0]) >= 20`), paired with `MinimalFCParameters()` which includes exact sequence `length`. | **HIGH (Methodological Flaw)** — `Airbnb` `MLE-TS` tests a tautological length threshold rather than content utility. |
| ***Large Scale Bank Data* (`bbpm_categorizzato`)** | Private bank dataset; `MLE-TS` target omitted from paper text. | Confirmed private (not in repo, missing from `configs/config_general.py:21–28`); code leaks internal name `bbpm_categorizzato` and `MLE-TS` target `float(eta_range) > 40` (with `'None' -> True`, `dataset/efficacy.py:78–83`) and checkpoint path (`testing/test_utils_logistic_detection.py:605`). | **BLOCKER (Data)** — Proprietary dataset; permanently non-reproducible. |
| **External Pre-Generated Data (`generated_data/`)** | Not mentioned in paper (only GitHub URL in App. C fn. 1). | `generated_data/README.md:2` points to Prometeia corporate SharePoint (`HTTP/2 200` web UI, EU tenant); `run_experiments.sh` only configures 1 seed (`s0`), not 3 splits. | **HIGH (Provenance)** — Opaque external artifacts; not script-downloadable or 3-seed complete. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision (`P02` Core)

### 4.1 Does DISB Need TabDiT's Exact `ENTITY_HOLDOUT` Split & Evaluation Protocol?

- **YES for `ENTITY_HOLDOUT` (`892/223` *Rossmann*, `8,000/2,000` *Airbnb*, `3,600/900` *Berka / PKDD'99 Financial*) on Shared Pipeline `P02`:**
  - Holding out disjoint entities is scientifically well-motivated (prevents entity memorization and evaluates unseen-parent conditional generalization) and anchors **`P02`**, where a **single DISB training run** per dataset yields matched head-to-head comparisons against every trainable open-source relational/sequential generator (`TabularARGN`, `REaLTabFormer`, `ClavaDDPM`, `RDBDiff`, `RelDiff`, `SDV-PAR`).
  - Because TabDiT's official repo omits all split-construction and model-training code, `paper4_repro_bench/pipelines/P02_*/prepare_data.py` must define deterministic, SHA-256-hashed `ENTITY_HOLDOUT` splits matching the exact entity counts (`892/223`, `8k/2k`, `3.6k/900`). TabDiT's published Table 2/4/6 numbers serve as **literature reference points only** (never mixed directly into unified re-run tables unless TabDiT's SharePoint `s0` `.parquet` files are manually retrieved and scored strictly against their own bundled `true_trans.parquet` holdout).
- **YES (Repaired) for TabDiT's Metric Suite (`MLD-TS`, `LD-SR`, `MLE-TS`) as Part of `P02` Canonical `evaluate.py`:**
  - Including repaired `MLD-TS` (CatBoost + `tsfresh`), `LD-SR` (both LR and RF), and `MLE-TS` alongside dynamic temporal metrics lets `P02` speak both TabDiT/REaLTabFormer's language and modern temporal-fidelity benchmarks without running separate pipelines.

### 4.2 Methodological Flaws Requiring a Clean, Leak-Free Companion Protocol on `P02`

Because Stage 2 exposed severe implementation and protocol defects in TabDiT's released scripts, DISB and all `P02` baselines **MUST** be evaluated under a **repaired, leak-free canonical `P02` evaluator** (while optionally logging raw TabDiT-script compatibility metrics only after fixing fatal bugs):

1. **Fix `MLD-TS` Index/Label/Parent Scrambling (`discriminator_MLD_TS.py:61, 68, 136`) & Parent `int64` Crash (`line 131`):** Always align `y` and parent merges via `extracted_features.index` (`reindex`), never positional arrays; pass string parent categoricals natively to CatBoost `cat_features` and numerics as `float64`.
2. **Eliminate `MLD-TS` Temporal-Order Blindness (`MinimalFCParameters`):** Alongside TabDiT-compatible `MinimalFCParameters`, `P02` canonical `evaluate.py` MUST evaluate **order-sensitive temporal metrics** that cannot be fooled by row permutation:
   - Dynamic temporal metrics (`F/T/A/1-D1`, lag autocorrelations, monotonic date-order violation rate),
   - Domain-specific dynamics: **daily $W_1$** and **Sunday closure persistence** (`Open=0 ⇒ Customers=0, Sales=0`) on *Rossmann*; **running-balance accounting error** and transaction inter-arrival distribution on *Berka / PKDD'99*; **tail-sensitive log-$W_1$** on *Airbnb* `secs_elapsed`.
3. **Fix `MLE-TS` Dual-`LabelEncoder` Corruption, 20% Discard & *Airbnb* `n_sessions` Tautology:**
   - Fit feature encoders strictly on real training data (or use CatBoost native categoricals / shared vocabulary) so train/test category codes never drift; train on 100% of synthetic training entities (matching `Original` training size) and evaluate on 100% of held-out real test entities (`223` *Rossmann*, `2,000` *Airbnb*, `900` *Berka*) with fixed `CatBoostClassifier(random_seed=...)`.
   - On *Airbnb*, retain `n_sessions >= 20` **only as a TabDiT reference diagnostic** and add a **clean non-trivial `MLE-TS` target** (predicting a parent attribute independent of length, e.g., `country_destination` / booking indicator, AND a leak-free conditional variant dropping `n_sessions` from the conditioning vector $\mathbf{u}$).
4. **Fix `LD-SR` Classifier/Fold/Leakage Confounds:** Report **`LD-SR (LR, 3-fold, entity-grouped)`** and **`LD-SR (RF depth=5, 3-fold, entity-grouped)`** as two explicitly separated columns (never conflating RF and LR as in TabDiT Tables 4–5), using `StratifiedGroupKFold(n_splits=3)` grouped by `user` with `HyperTransformer` fit **strictly inside each CV fold** (and no mutable class dicts).
5. **Fix *Rossmann* Reverse Chronological Ordering:** Canonical `P02` preprocessing sorts *Rossmann* **chronologically ascending** (`2015-06-01` → `2015-07-31`, $W=61$) rather than raw Kaggle descending order (`7/31` → `7/22`, Figs. 14–16), restoring physical forward causality for temporal dynamics while remaining strictly equivalent under order-invariant metrics.
6. **Specify Deterministic Windowing for *Berka / PKDD'99* ($\tau_{\max}=50$ vs. avg 234.7 rows):** Canonical `P02` preprocessing must enforce one explicit, hashed chronological truncation/windowing rule (e.g., chronologically sorted first-50 or last-50 transactions per account, shared identically by DISB and all `P02` baselines).

### 4.3 Exact DISB Packing Contract for `P02` (*Rossmann*, *Airbnb*, *Berka / PKDD'99 Financial*)

| Contract Field | *Rossmann* (`P02a`, `892 / 223`) | *Airbnb* (`P02b`, `8,000 / 2,000`) | *Berka / PKDD'99 Financial* (`P02c`, `3,600 / 900`) |
| :--- | :--- | :--- | :--- |
| **Window Length `W`** | `W = 61` (fixed 61 days, June 1 – July 31, 2015, sorted ascending) | `W = 50` (variable length $\tau \in [1, 50]$, right-padded to `50`) | `W = 50` (variable length $\tau \in [1, 50]$, chronologically ascending, fixed window rule) |
| **Active Mask `m`** | All-ones $m_t \equiv 1$ ($t = 1..61$) | Binary prefix-monotone active mask $m_t \in \{0,1\}$ ($\tau = \sum_t m_t$); cleanly models variable length without injecting `[EoS]` into every feature vocab | Binary prefix-monotone active mask $m_t \in \{0,1\}$ for accounts with $< 50$ transactions |
| **Child Channels (`p` cont / `q` cat)** | `p = 2` (`Customers`, `Sales`; non-negative, zero-inflated on closures) + `q = 5` (`Open`, `Promo`, `StateHoliday`, `SchoolHoliday`, `DayOfWeek`) | `p = 1` (`secs_elapsed`; heavy-tailed $0..1.8\times 10^6$) + `q = 4` (`action`, `action_type`, `action_detail`, `device_type` + explicit `<MISSING>`) | `p = 3` (`amount_trans`, `balance`, non-negative inter-arrival $\Delta t \ge 0$ in days) + `q = 3` (`type_trans`, `operation`, `k_symbol` + explicit `None`) |
| **Supplied Design `D`** | Calendar grid (`Date_month`, `Date_day`, `DayOfWeek`) + for `child gt-cond`: 9 static parent store attributes (`CompetitionDistance`, `StoreType`, `Assortment`, `Promo2`, etc.) | For `child gt-cond`: 16 static parent user attributes (2 num, 11 cat, 3 dates); **clean variant omits `n_sessions`** from `D` so DISB genuinely predicts $\tau$ via `m` | For `child gt-cond`: 5 static parent account attributes (`district_id`, `frequency`, `city`, `region`, account opening date) |
| **Encoder Choice** | WindowAxial mixed-type codec: `log1p` + RankGauss/quantile for `Customers`, `Sales` (with exact zero-closure handling, no $n=4$ truncation); simplex/embedding for categoricals | WindowAxial mixed-type codec: `log1p` + quantile encoder for `secs_elapsed` (captures 6 orders of magnitude without tail collapse); masked categoricals (`m_t = 0` zeroed) | WindowAxial mixed-type codec: signed-`asinh`/quantile for `amount_trans`, `balance` (avoids TabDiT's 4-digit rounding of 5-digit balances to multiples of 10) + `log1p` for $\Delta t \ge 0$ (structurally guarantees chronological monotonicity via cumsum from opening date!) |
| **Blockwise Recoupling Grouping** | Group 1 (Store response): `{Open, Customers, Sales, Promo, StateHoliday, SchoolHoliday}` tightly coupled with Group 2 (Static store design `D`) to preserve Sunday zero-sales & promo lift | Group 1 (Length/activity): `{m_t}` coupled with Group 2 (Action hierarchy `{action, action_type, action_detail}`) and Group 3 (`{device_type, secs_elapsed}`) + static user `D` | Group 1 (Ledger): `{type_trans, operation, k_symbol, amount_trans, balance}` coupled with Group 2 (Temporal arrivals `{Δt}` / calendar month-end) + Group 3 (Static account `D`: `frequency`, opening date, `region`) |
| **Conditional Mode** | **Direct paired conditional training** on $(\mathbf{u}, \mathbf{x})$ for `child gt-cond`; joint `(parent, child)` or two-stage static+temporal DISB for `child`/`merged`. Reserve **frozen-network SMC (Algorithm 11)** only for post-hoc partial-trajectory forecasting/imputation queries. | **Direct paired conditional training** on $(\mathbf{u}, \mathbf{x})$ (both TabDiT-matched with `n_sessions` and clean without `n_sessions`); joint `(parent, child)` for `child`/`merged`; **Algorithm 11 SMC** for post-hoc partial-session completion. | **Direct paired conditional training** on $(\mathbf{u}, \mathbf{x})$ for `child gt-cond`; joint `(parent, child)` for `child`/`merged`; **Algorithm 11 SMC** for post-hoc transaction continuation/imputation. |

---

## Stage 5: Reproducibility Verdict (Per Experiment & Component)

| Component / Experiment | Dataset(s) | Task(s) | Verdict | Strict Evidence & Justification |
| :--- | :--- | :--- | :--- | :--- |
| **TabDiT Model Training & Sampling (from scratch)** | *Rossmann*, *Airbnb*, *PKDD'99 Financial*, *Age2*, *Age1*, *Leaving* | `unconditional`, `child gt-cond`, `child`, `merged`, `parent` (`SR-TabDiT`), `AR Baseline` | **`BLACK_BOX_AVOID`** | Official repo (`fabriziogaruti/TabDiT@cbb2b9a4`) is **evaluation-only** — contains **zero** VAE, variable-range decimal codec, DiT denoiser, `SR-TabDiT`, `AR Baseline`, training, sampling, preprocessing, or split-generation code. Cannot be trained or sampled from scratch on any split or seed. |
| **TabDiT Large-Scale Bank Experiment** | *Large Scale Bank Data* (`bbpm_categorizzato`) | `child gt-cond` (`MLD-TS`, `LD-SR`, `MLE-TS`) | **`BLACK_BOX_AVOID`** | Proprietary dataset from an international bank (explicitly non-releasable, App. D.2 fn. 2), absent from `configs/config_general.py`, plus zero model training/sampling code. |
| **TabDiT Pre-Generated Synthetic Outputs (`generated_data/*_s0`)** | *Rossmann*, *Airbnb*, *PKDD'99*, *Age2*, *Age1*, *Leaving* | Scoring-only against bundled `true_trans.parquet` | **`BLACK_BOX_AVOID`** *(optional secondary artifact only)* | Hosted behind an interactive corporate SharePoint web link (`generated_data/README.md:2`, `HTTP/2 200` HTML UI, no automated CLI archive), provides only 1 seed (`s0` in `run_experiments.sh`) instead of the paper's 3 random splits, and has opaque/unverifiable training & split provenance. Exclude from primary reproducible baselines; if manually downloaded later, score strictly as an unverified external artifact. |
| **TabDiT Evaluation Suite (`discriminator_{MLD_TS,LD_SR,MLE_TS}.py`)** *(reused as `P02` evaluator component)* | `P02` (*Rossmann*, *Airbnb*, *PKDD'99*) & *Age2*/*Age1*/*Leaving* | Canonical evaluator for DISB & open-source trainable baselines | **`ALMOST_SURELY_REPRODUCIBLE`** | All 9 `.py` files (Apache-2.0) pass `ast.parse` cleanly with zero custom C++/CUDA extensions, **but require 5 small, fully documented fixes** before use in `paper4_repro_bench/pipelines/P02_*/evaluate.py`: (1) clean minimal `venv` replacing broken Linux/conflicting `env.yml`; (2) align `y` & parent merge to `extracted_features.index` in `discriminator_MLD_TS.py:61, 68, 136`; (3) remove crashing `.astype(np.int64)` on string/float parents (`discriminator_MLD_TS.py:131`); (4) share single encoder in `discriminator_MLE_TS.py:52, 70` without discarding 20% synthetic data; (5) separate 3-fold entity-grouped `LD-SR (LR)` vs. `LD-SR (RF)` and pair `MinimalFCParameters` with order-sensitive temporal/dynamic `P02` metrics. |

