# Paper Audit: Irregular ImagenTime / Completion-Masking Diffusion (`23_irregular_imagentime`)

* **Paper ID:** `23_irregular_imagentime` (Category C, Roster #23)
* **Title:** *A Diffusion Model for Regular Time Series Generation from Irregular Data with Completion and Masking*
* **arXiv Version Audited:** `arXiv:2510.06699v1` (`cs.LG`, published `2025-10-08`)
* **Audit Status:** **COMPLETE (Stages 1–5)** | Stage 1 sealed before GitHub inspection; Stages 2–5 verified against official repository `https://github.com/azencot-group/ImagenI2R` (`main`, commit `10eb8db6356c7824d50238e44e14d1d92a5105e2`).
* **Epistemic Boundary:** Stage 1 was extracted exclusively from local arXiv files (`arxiv_meta.xml`, `2510.06699v1.pdf`, `tex_src/main.tex`, `tex_src/main.bbl`, `tex_src/00README.json`, and `tex_src/figs/*`). No GitHub repositories or external web resources were accessed.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

* **BibTeX Entry:** Saved verbatim in [`citation.bib`](citation.bib) (key: `fadlon2025irregular`).
* **Authors:** Gal Fadlon*, Idan Arbiv*, Nimrod Berman, Omri Azencot (`*` denotes equal contribution; `arxiv_meta.xml` notes *"The first two authors contributed equally and are co-leading authors"*).
* **Author Emails:** `{galfad, arbivid, bermann}@post.bgu.ac.il`, `azencot@bgu.ac.il` (commented out in `main.tex` L49: `azencot@cs.bgu.ac.il`).
* **Affiliation:** Department of Computer Science, Ben-Gurion University of The Negev, Israel.
* **Funding / Acknowledgments (`main.tex` L660–661):** Partially supported by the Lynn and William Frankel Center of the Computer Science Department (BGU), ISF grant 668/21, an ISF equipment grant, and the Israeli Council for Higher Education (CHE) via the Data Science Research Center (BGU).
* **Venue & Formatting Provenance:** Compiled PDF (`2510.06699v1.pdf`, 28 pages) uses `\usepackage[final]{neurips_2025}` (`neurips_2025.sty`), carries the page-1 conference footer **`39th Conference on Neural Information Processing Systems (NeurIPS 2025).`**, and bears the arXiv margin stamp `arXiv:2510.06699v1 [cs.LG] 8 Oct 2025`. `arxiv_meta.xml` confirms `Accepted to NeurIPS 2025`.
* **Abstract Provenance Check (`arxiv_meta.xml` vs. `2510.06699v1.pdf`):** Identical word-for-word, including the GitHub repository URL.
* **Paper-Claimed Code & Dataset URLs (Paper Claims Only — Unverified in Stage 1):**
  * **Primary Model Code (Abstract p. 1, `main.tex` L61, and `arxiv_meta.xml`):** `https://github.com/azencot-group/ImagenI2R` (no license stated in paper; repository name implies *ImagenTime Irregular-to-Regular*, though the paper itself never coins an acronym in prose and refers to the method only as `Ours`).
  * **Weather Dataset URL (Appendix D.2 p. 18 fn. 2, `main.tex` L839):** `https://knb.ecoinformatics.org/view/doi%3A10.3334%2FCDIAC%2FCLI.NDP019` (United States Historical Climatology Network — USHCN).
  * **Traffic Dataset DOI (`main.bbl` L117, Reference `[23]`):** `https://doi.org/10.24432/C5X60B` (UCI Metro Interstate Traffic Volume, Hogue 2019).
  * **Baseline & Evaluator Repositories:** **NONE cited anywhere in the paper** (no URLs for ImagenTime, KoVAE, GT-GAN, TimeGAN-$\Delta t$, TimeAutoDiff, TransFusion, TST, CSDI, NCDE, or TS2Vec).

---

### 1.2 Model & Paradigm Summary

* **Core Paradigm & Transported Object:**
  * **Task:** Unconditional generation of **regularly sampled** multivariate time series $x_{1:T} \in \mathbb{R}^{d \times T}$ after training exclusively on **irregularly sampled** time series $\{x_{t_1:t_n}^j\}_{j=1}^N$ with missing entries (Sec. 3, p. 3).
  * **Core Mechanism (Completion + Masked Vision Diffusion):** Extends **ImagenTime** (Naiman et al., NeurIPS 2024) by combining:
    1. A **Time Series Transformer (TST) autoencoder** (`TST encoder` + `GRU decoder`, Fig. 2) that imputes missing time steps to build *"natural neighborhoods"* rather than zero-filled artifacts; and
    2. A **vision-based EDM score/denoising diffusion model** (Karras et al., 2022) trained on delay-embedded 2D images with a **binary observation mask $m$** applied strictly in the denoising loss so gradients penalize errors only on genuinely observed pixels, avoiding over-reliance on imputed values.
  * **Transported object:** Multi-channel 2D delay-embedded image tensors $x_{\text{img}} \in \mathbb{R}^{K \times n \times n}$ (where $K = d$ features are mapped to image channels and temporal indices are arranged across the $n \times n$ spatial grid with right-side zero padding; App. A, p. 15).
* **Two-Step vs. Integrated Joint Architecture (Sec. 4.2, Fig. 2, App. B, App. E.4):**
  * **Component 1 — Completion Autoencoder (`TST-Based AE`):**
    * *Encoder:* TST self-attention stack (Zerveas et al., 2021) with input projection, positional encoding, and Transformer encoder blocks. Fixed across all datasets & lengths in Tables 10–12: `hidden_dim = 40`, `n_heads = 5`, `num_layers = 6`.
    * *Decoder:* **GRU decoder** (visible **only** in Fig. 2 top row; never described in Sections 3–4 text). Tables 10–12 list `teacher forcing rate = 0` for all datasets except `Stock` (`0.2`), implying autoregressive decoding in the GRU decoder. Hidden size and layer count of the GRU decoder are **not reported**.
    * *Masked Reconstruction Pre-Training Objective (App. B.1, Eq. 1):*
      $$\mathcal{L}_{e}^{t=0} = \frac{1}{|\mathcal{O}|} \sum_{i \in \mathcal{O}} (\tilde{x}_i - x_i)^2,$$
      where $\mathcal{O}$ is the set of observed (non-missing) entries.
  * **Component 2 — Delay Embedding $\mathcal{T}$ & Enhanced Averaging Inverse $\mathcal{T}^{-1}$ (Sec. 4.2, App. A):**
    * For each feature channel $x_{1:L} \in \mathbb{R}^L$, forward delay embedding $\mathcal{T}$ builds a matrix $X \in \mathbb{R}^{n \times q}$ with skip/delay $m$ and column height $n$ (text writes $q = \lceil(L-n)/m\rceil$; see Formula Anomaly #10), zero-padded horizontally to square $n \times n$ (except Table 10 prints `16 × 8` for `ETTm2`), stacked across $K$ channels into $\mathbb{R}^{K \times n \times n}$.
    * **Key modification over ImagenTime:** Because overlapping columns repeat the same time index $x_i$ at multiple image pixels, ImagenTime's original inverse selected only the *first* pixel for $x_i$. This paper replaces $\mathcal{T}^{-1}$ with the **mean over all image pixel locations corresponding to $x_i$**, preserving exact invertibility $f^{-1}(f(x)) = x$ on clean inputs while reducing reconstruction variance on denoised images (ablated in Table 8a and Table 9).
    * Alternatives ablated (Table 8a, App. A): Vanilla Folding (row-wise reshape + zero pad), Gramian Angular Field (GAF), Basic DE (original ImagenTime inverse).
  * **Component 3 — Masked EDM Diffusion Backbone (App. B.2 & App. D.4):**
    * Follows **EDM** (Karras et al., 2022) with a convolutional **U-Net** (`U-net channels = 128` for all datasets except `64` on `MuJoCo`; channel multiplier lists labeled `in channels` in Tables 10–12: `[1, 2, 2, 2]` on ETTh1/2, ETTm1/2, Sine, Stock, MuJoCo and `[1, 2, 2, 4]` on Weather, Electricity, Energy; attention resolutions `[8, 4, 2]` for len 24, `[16, 8, 4, 2]` or `[32, 16, 8, 4, 2]` for len 96, `[32, 16, 8, 4, 2]` for len 768).
    * *Masked Diffusion Objective (App. B.2, Eq. 2):*
      $$\mathcal{L}_{\text{diff}} = \mathbb{E}_{x, \sigma} \left[ \| (D_\theta(x + \sigma n, \sigma) - x) \cdot m \|^2 \right], \qquad n \sim \mathcal{N}(0, I),$$
      where $m$ masks out missing/completed (and presumably padded) pixels so the denoising MSE is computed exclusively on observed entries while the U-Net processes the full AE-completed image. *(Note: EDM noise weighting $\lambda(\sigma)$ and sigma distribution $P_{\text{mean}}, P_{\text{std}}$ are omitted from Eq. 2 and Tables 10–12.)*
  * **Training Schedule Tension (Two-Step vs. Pre-Train + Joint):**
    * Abstract, Sec. 1, and Sec. 4.2 describe a *"two-step framework"*. However, Figure 2's middle (`Train`) row places a **fire (trainable) icon on the autoencoder** alongside the U-Net, and **Appendix E.4 (p. 22, Table 15)** explicitly clarifies that the proposed method uses **brief TST-AE pre-training followed by joint training of both the AE and the diffusion U-Net** (showing strict independent two-stage training degrades Energy length-768 Disc. from `0.222` to `0.404`). The pre-training epoch count, joint loss weighting between $\mathcal{L}_e^{t=0}$ and $\mathcal{L}_{\text{diff}}$, optimizer, LR schedule, weight decay, and EMA settings are **all omitted from the paper**.
  * **Mixed-Type (Categorical + Numerical) Extension (App. E.2, p. 21–22):**
    * Evaluated only on `Traffic` (Table 13). Categorical variables are mapped to learnable continuous embedding vectors jointly optimized with the generative model; during generation, embeddings are mapped back to discrete categories via *"a simple postprocessing step"* (exact embedding dim, codebook/nearest-neighbor or argmax decoding rule, and masking behavior on categorical embeddings are **not specified**).
* **Parameter Count:** **Not reported anywhere in the paper** (for either the TST-GRU autoencoder or the EDM U-Net).
* **NFE & Inference Contract (Sec. 3, Fig. 2, App. B.2, App. C, Tables 10–12):**
  * **Autoencoder excluded at inference:** Sampling starts from pure Gaussian noise $x_{\text{img}}(T) \sim \mathcal{N}(0, I)$ in image space, denoises using the frozen U-Net, and applies $\mathcal{T}^{-1}$ to obtain a complete regular sequence (Fig. 2 bottom row).
  * **Sampler & Steps:** Uses the **default EDM second-order ODE sampler** (Karras et al., 2022) with **`18` sampling steps** across all datasets and sequence lengths (Tables 10–12, App. C.2 p. 17). Note: the paper quotes *"18 sampling steps"* and never explicitly states NFE; under standard EDM 2nd-order Heun sampling with $N = 18$ steps, one sample requires $2N - 1 = 35$ U-Net evaluations (to be verified in Stage 2).
  * **Single-sample latency (Fig. 5, App. C):** `1.100 s` at $L=24$, `1.164 s` at $L=96$, `1.183 s` at $L=768$, rising mildly to `1.420 s` at $L=19,968$ (slower than KoVAE for $L \lesssim 4,660$, faster beyond $L \approx 4,660$).
* **Sequence Length & Extrapolation Contract:**
  * Fixed sequence length $L$ per trained model (`24`, `96`, `768`, `10,920`) determined by image resolution and DE parameters $(n, m)$. No variable-length generation, conditional forecasting, or arbitrary-timestamp continuous-time extrapolation is claimed or evaluated.

---

### 1.3 Complete Inventory of Tables & Figures

#### Compiled Tables (20 Numbered Tables → 21 RFC-4180 CSV Files; 255 Data Rows Total)

All 20 numbered tables (8 in main text, 12 in appendices; Table 8 split into subtables `8a` and `8b`) have been extracted verbatim into RFC-4180 CSVs under `tables_paper/` and validated with `python3 -B` + `csv.reader`:

| Table # | CSV File | PDF Location | LaTeX Label | Rows | Contents & Key Audit Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Table 1** | [`tables_paper/table_1.csv`](tables_paper/table_1.csv) | Sec. 5.1, p. 6 | `tab:mean_time` | 7 | Mean net train time (hours) across 30%/50%/70% drop for lengths `24, 96, 768` × 10 datasets (`-` for Electricity/Mujoco at 96 & 768). Disagrees with Table 17 on Energy/Electricity L=24, ETTm2 L=96, and all L=768. |
| **Table 2** | [`tables_paper/table_2.csv`](tables_paper/table_2.csv) | Sec. 5.2, p. 7 | `tab:results_short` | 16 | Length `24` averaged over 30%/50%/70%: 4 metrics (`Disc., Pred., FID, Corr.`) × 4 models × **9 datasets (omits MuJoCo!)**. 18 cells mismatch `mean(Table 18)`. |
| **Table 3** | [`tables_paper/table_3.csv`](tables_paper/table_3.csv) | Sec. 5.2, p. 7 | `tab:results_long` | 16 | Lengths `96` & `768` averaged over 30%/50%/70%: 4 metrics × 2 models (`KoVAE, Ours`) × 8 datasets. `L=96 Pred. KoVAE Energy` (`0.080`) mismatches `mean(Table 19)` (`0.068`). |
| **Table 4** | [`tables_paper/table_4.csv`](tables_paper/table_4.csv) | Sec. 5.2, p. 6 | `tab:results_ulong` | 2 | Ultra-long (`10,920`) Discriminative score on `KDD-Cup` at 30%/50%/70% (`KoVAE` vs `Ours`). |
| **Table 5** | [`tables_paper/table_5.csv`](tables_paper/table_5.csv) | Sec. 5.4, p. 7 | `tab:gaussian_noise` | 6 | Noisy irregular (`50%` drop, len `24`, $\sigma \in \{0.1, 0.15, 0.2\}$): Disc. & Pred. on Weather, ETTh1, Stock, Energy (`KoVAE` vs `Ours`). `KoVAE` beats `Ours` on ETTh1 Disc. at $\sigma=0.15, 0.2$. |
| **Table 6** | [`tables_paper/table_6.csv`](tables_paper/table_6.csv) | Sec. 5.5, p. 8 | `tab:continuous_vs_random` | 4 | `40%` Random vs. `40%` Continuous block missingness (`Ours` only) on Weather & Energy, lengths `24` & `96` (Disc., Pred.). |
| **Table 7** | [`tables_paper/table_7.csv`](tables_paper/table_7.csv) | Sec. 5.6, p. 9 | `tab:ablation` | 18 | Component ablation (6 models) on Energy & Stock at 30%/50%/70% drop, lengths `24, 96, 768` (Disc.). 3 `Ours` cells disagree with Tables 18 & 20. |
| **Table 8a** | [`tables_paper/table_8a.csv`](tables_paper/table_8a.csv) | Sec. 5.6, p. 10 | `tab:image_transformations` | 8 | Image transform ablation (4 transforms) on Energy & Stock, len `24`, 30%/50%/70% (Disc., Pred.). Omits bolding on 3 `Vanilla Folding` ties (`0.047`); 2 `Ours DE` cells disagree with Table 18. |
| **Table 8b** | [`tables_paper/table_8b.csv`](tables_paper/table_8b.csv) | Sec. 5.6, p. 10 | `tab:ablation_50_combined` | 8 | Imputation strategy ablation (8 methods) on Energy & Stock, len `24`, `50%` drop (Disc., Pred.). Omits bolding on `SI` tie (`0.047`); `0 -> NaN` Stock Disc. (`0.158`) disagrees with Table 7 (`0.168`). |
| **Table 9** | [`tables_paper/table_9.csv`](tables_paper/table_9.csv) | App. A, p. 16 | `tab:ablation_de` | 2 | Old vs. New inverse DE on `ETTh1` & `ETTh2`, len `24`, 30%/50%/70% (Disc.). **Column header typo:** prints `ETTh2` instead of `ETTh1` in 50% & 70% blocks. |
| **Table 10** | [`tables_paper/table_10.csv`](tables_paper/table_10.csv) | App. D.4, p. 20 | `tab:hp_seq_24` | 13 | Hyperparameters for len `24` × 10 datasets. Typos: `attention revolution`; `16×16` / `16×8` image size despite `DE n=8, m=3`. |
| **Table 11** | [`tables_paper/table_11.csv`](tables_paper/table_11.csv) | App. D.4, p. 20 | `tab:hp_seq_96` | 13 | Hyperparameters for len `96` × 8 datasets. `Weather`/`Energy` list `DE delay(m)=24` for `L=96` (probable copy-paste from Table 12). |
| **Table 12** | [`tables_paper/table_12.csv`](tables_paper/table_12.csv) | App. D.4, p. 20 | `tab:hp_seq_768` | 13 | Hyperparameters for len `768` × 8 datasets. |
| **Table 13** | [`tables_paper/table_13.csv`](tables_paper/table_13.csv) | App. E.2, p. 22 | `tab:ablation_stock_only` | 6 | Mixed-type `Traffic` Disc. scores (`GT-GAN, KoVAE, Ours`) at 30%/50%/70% drop, lengths `24` & `96`. Leftover LaTeX label `tab:ablation_stock_only`. |
| **Table 14** | [`tables_paper/table_14.csv`](tables_paper/table_14.csv) | App. E.3, p. 22 | `tab:training_imputation_times` | 6 | Completion efficiency on RTX 3090 (200 epochs train, 1024 samples impute): `TST (Ours)`, `NCDE` (`--` on Energy 768 OOM), `CSDI` (note impute unit is **`min`** for CSDI vs **`s`** for TST/NCDE). |
| **Table 15** | [`tables_paper/table_15.csv`](tables_paper/table_15.csv) | App. E.4, p. 23 | `tab:ablation_avg_768` | 3 | Integrated training scheme ablation (len `768`, avg 30%/50%/70% Disc.) on Energy & Stock. Matches Table 7 means (`0.222 / 0.024`), contradicting Table 3 & Table 20 (`0.213 / 0.022`). |
| **Table 16** | [`tables_paper/table_16.csv`](tables_paper/table_16.csv) | App. E.6, p. 24 | `tab:wass_dist` | 2 | 2D t-SNE cluster Wasserstein distances (`KoVAE` vs `Ours`) across 30%/50%/70% drop. **Dataset-to-drop-rate swap** vs. Figures 4 & 9! |
| **Table 17** | [`tables_paper/table_17.csv`](tables_paper/table_17.csv) | App. E.7, p. 25 | `tab:combined_time_stacked` | 16 | Full net training time (hours) across lengths `24, 96, 768` × 8 datasets. **Omits entire 70% drop block for length 768**; length-24 `Energy` column actually holds Table 1's `Electricity` times! |
| **Table 18** | [`tables_paper/table_18.csv`](tables_paper/table_18.csv) | App. E.5, p. 26 | `tab:irregular_24` | 48 | Full len `24` results (30%/50%/70% × 4 metrics × 4 models × 10 datasets incl. MuJoCo). **Zero SDs** despite App. E.5 prose promising SDs. |
| **Table 19** | [`tables_paper/table_19.csv`](tables_paper/table_19.csv) | App. E.5, p. 27 | `tab:irregular_96` | 24 | Full len `96` results (30%/50%/70% × 4 metrics × 2 models × 8 datasets). **Zero SDs**. |
| **Table 20** | [`tables_paper/table_20.csv`](tables_paper/table_20.csv) | App. E.5, p. 28 | `tab:irregular_768` | 24 | Full len `768` results (30%/50%/70% × 4 metrics × 2 models × 8 datasets). **Zero SDs**; `KoVAE` beats `Ours` on 70% Stock Corr. (`0.013` vs `0.034`). |

#### Compiled Figures (9 Numbered Figures + 1 Unnumbered Inline Graphic = 10 Image Files; 0 Unused Assets)

Full inspection, caption-vs-plot separation, and exact vector-extracted coordinates are documented in [`figures_paper.md`](figures_paper.md):
* **Figure 1** (`unnatural_neigh_opt.pdf`, p. 3): Synthetic 4-Gaussian $3\times 4$ unnatural vs. natural neighborhoods & conv-kernel $L_1$ maps (`0.71 / 0.67 / 0.32`).
* **Figure 2** (`arch_opt.pdf`, p. 4): Full pipeline schematic (`AE train`: TST encoder + GRU decoder; `Train`: trainable AE + $\mathcal{T}$ + masked U-Net; `Inference`: frozen U-Net + $\mathcal{T}^{-1}$).
* **Figure 3** (`disc_time_graph.pdf`, p. 5): Discriminative score vs. training time (hours) scatter for Ours vs. KoVAE (lengths 24, 96, 768).
* **Figure 4** (`70_tsne_density.pdf`, p. 8): 70% missing rate t-SNE & KDE PDFs (Energy 24, Weather 96, Stocks 768).
* **Unnumbered inline graphic in Table 9** (`delay_embedding.pdf`, p. 16): Cropped $16\times 16$ Delay Embedding heatmap (embeds hidden off-canvas panels in PDF stream).
* **Figure 5** (`inference_time_vs_length.pdf`, p. 17): Single-sample inference time (sec) vs. sequence length (`24` to `19,968`).
* **Figure 6** (`disc_time_graph_inference.pdf`, p. 17): Discriminative score vs. single-sample inference time (lengths 24, 96, 768).
* **Figure 7** (`stocks_kernel_exp.png`, p. 21): Real-world Stocks $6\times 6$ unnatural vs. natural neighborhoods & conv-kernel $L_1$ maps (`0.81 / 0.79 / 0.29`).
* **Figure 8** (`50_tsne_density.pdf`, p. 24): 50% missing rate t-SNE & KDE PDFs (ETTh1 24, ETTm2 96, Sine 768).
* **Figure 9** (`30_tsne_density.pdf`, p. 24): 30% missing rate t-SNE & KDE PDFs (ETTh1 24, ETTm2 96, Sine 768).

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### Datasets (12 Datasets Claimed & Evaluated)

| Dataset | Domain & Paper Citation / Claimed Source (App. D.2) | Paper-Stated Features $d$ | Sample Count / Raw Length | Evaluated Lengths | Notes & Omissions |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Sine** (`Sines`) | Synthetic: $x_i(t)=\sin(2\pi f_i t + \theta_i)$, $f_i\sim U[0,1]$, $\theta_i\sim U[-\pi,\pi]$ | `5` | Not stated | `24, 96, 768` | Total sequences $N$ not stated. |
| **Stock** (`Stocks`) | Daily Google stock (2004–2019): high, low, open, close, adj. close, volume | `6` | Not stated | `24, 96, 768` | Only dataset with `teacher forcing rate = 0.2`. |
| **MuJoCo** | Physics simulation trajectories (Todorov et al., 2012) | `14` | Not stated | `24` only | Present in Tables 1, 10, 18; **silently omitted from Table 2**; `U-net channels = 64`. |
| **Energy** | UCI Appliance Energy Prediction (Candanedo et al., 2017) | `28` | Not stated | `24, 96, 768` | Used in all ablations (Tables 5–8, 14–15). |
| **ETTh1, ETTh2** | Electricity Transformer Temp. — Hourly (Zhou et al., 2021) | Not stated | Not stated | `24, 96, 768` | No feature count given in App. D.2. |
| **ETTm1, ETTm2** | Electricity Transformer Temp. — Minute (Zhou et al., 2021) | Not stated | Not stated | `24, 96, 768` | No feature count given in App. D.2. |
| **Weather** | **Claimed USHCN** daily data across `1,218` stations (App. D.2 fn. 2 URL) | Not stated | Not stated | `24, 96, 768` | **Audit watch:** USHCN description differs from standard MPI-BGC 21-col Weather CSV commonly paired with ETT; verify in Stage 2! |
| **Electricity** | Multi-client electricity consumption (no citation or URL) | Not stated | Not stated | `24` only | Excluded from lengths 96 & 768; feature count omitted. |
| **KDD-Cup** | **COMPLETELY OMITTED from App. D.2 & Tables 10–12** | Not stated | Not stated | `10,920` only | Evaluated only in Table 4 (Disc. score). No source, feature count, or hyperparameters reported. |
| **Traffic** | UCI Metro Interstate Traffic Volume (2012–2018, Hogue 2019, DOI) | `8` (mixed num+cat) | Not stated | `24, 96` | Evaluated only in Table 13; omitted from hyperparameter Tables 10–12. |

#### Data Preprocessing, Normalization & Irregular Masking Protocols
* **Normalization / Scaling & Windowing:** **COMPLETELY UNSPECIFIED.** Zero mentions of min-max scaling, z-score standardization, sliding-window extraction, stride, padding, or post-generation inverse scaling anywhere in `main.tex`. *(Visual inspection of KDE PDFs in Figures 4, 8, and 9 shows feature/average densities supported inside `[0, 1]`, suggesting `[0, 1]` min-max normalization was likely used in code, but this is undocumented in the paper.)*
* **Irregular Sampling / Missingness Protocols:**
  1. **Standard Random Missingness (Secs. 5.1–5.3, 5.6, App. E):** Missing rates of **`30%`, `50%`, and `70%`** — *"For example, in the 30% missing rate case, we randomly omit 30% of the data in each training sample"* (Sec. 5.2, p. 5). The paper does **not** specify whether drops are **element-wise** (independent per feature $d$ and step $t$) or **row/timestep-wise** (dropping all $d$ features at a time step simultaneously, matching the problem statement's non-uniform timestamps $t_1, \dots, t_n$ in Sec. 3!).
  2. **Random vs. Continuous Block Missingness (Sec. 5.5, Table 6):** Compares **`40%` random** drop vs. **`40%` continuous missing blocks** on `Weather` and `Energy` at lengths `24` and `96` (`Ours` only). Number of blocks, block-length distribution, and whether blocks are synchronized across channels are **not specified**.
  3. **Noisy Irregular Setup (Sec. 5.4, Table 5):** Combines **`50%` missing rate** with additive Gaussian noise $\mathcal{N}(0, \sigma)$ for $\sigma \in \{0.1, 0.15, 0.2\}$ on length `24` (`Weather, ETTh1, Stock, Energy`), added *"independently of the original data distribution or scale"* (ambiguous whether $\sigma$ is SD or variance, and whether added pre- or post-normalization).
* **Baseline Adaptations (App. D.1 & Sec. 5.6):**
  * `TimeGAN-Δt`: GRU layers converted to `GRU-Δt` following GT-GAN (Jeon et al., 2022).
  * `GT-GAN` & `KoVAE`: Native NCDE-based irregular generators; `KoVAE + TST`, `TimeAutoDiff + TST`, `TransFusion + TST` replace/add TST imputation in Table 7. No baseline hyperparameters or code commits are reported.

#### Split Topology & Authors' Exact Motivation
* **Split Topology in Paper Text:** **`UNDOCUMENTED / UNSPECIFIED`.** The words `split`, `train set`, `test set`, `validation`, and `holdout` appear **0 times** across the entire 28-page manuscript (`main.tex`).
  * Specifically, the paper does **not** disclose:
    1. Whether generative models are trained on 100% of windowed sequences or on a train subset (e.g., 80/20 random vs. chronological temporal split);
    2. Whether sliding windows of length $L \in \{24, 96, 768, 10920\}$ are extracted with stride 1 before or after any split (critical leakage risk on continuous series like ETT/Weather/Stock/Energy!);
    3. Which real split is used to train/evaluate the post-hoc Discriminative classifier, Predictive (TSTR) regressor, Context-FID TS2Vec embedder, Correlational Score, and t-SNE/Wasserstein clusters.
* **Authors' Motivation & Implicit Protocol Evidence:**
  * Section 3 (p. 3) frames the problem distributionally over a single observed irregular dataset $\{x_{t_1:t_n}^j\}_{j=1}^N$ aiming to learn $p_\theta(x_{1:T}) \approx p_{\text{data}}(x_{1:T})$.
  * Section 5.2 (p. 6) states evaluation follows TimeGAN (Yoon et al., 2019), GT-GAN (Jeon et al., 2022), and KoVAE (Naiman et al., 2024) — where irregular benchmarks typically apply missingness masks to the training sequences and evaluate generated regular sequences against the underlying complete real sequences.
  * **CRITICAL CHECKPOINT-SELECTION DISCLOSURE (Appendix E.7, p. 25):** *"Convergence was defined by the best discriminative score achieved during training; specifically, we sampled the generated data every 10 training epochs and computed the discriminative score against the real data."* Because no separate validation split is ever mentioned, this raises a major **evaluation-metric checkpoint selection / overfitting flag** that must be forensically inspected in Stage 2!

#### Evaluation Protocol (Sec. 5.2, App. D.3, App. E)
* **Quantitative Metrics (All Lower-is-Better $\downarrow$ in Tables, despite App. D.3 typo):**
  1. **Discriminative Score ($\downarrow$):** Post-hoc binary classifier trained to distinguish real vs. synthetic sequences; reports $|0.5 - \text{acc}|$ (Yoon et al., 2019). Classifier architecture, train/test ratio, epochs, and repeats are **not specified**.
  2. **Predictive Score ($\downarrow$):** TSTR (Train on Synthetic, Test on Real) next-step predictor evaluated via **MAE** (Sec. 5.2, p. 6; contradicted by App. D.3 p. 19 claiming *"higher predictive score indicates better alignment"* and *"or vice versa"*). Predictor architecture and target setup are **not specified**.
  3. **Context-FID Score ($\downarrow$):** Fréchet Inception Distance computed on representations from a pre-trained **TS2Vec** encoder (Jeha et al., 2022 — mis-cited in App. D.3 as *"Paul et al. (2022)"*; Yue et al., 2022). Whether TS2Vec is trained on the full real dataset or a train split is **not specified**.
  4. **Correlational Score ($\downarrow$):** Defined in App. D.3 (p. 19) following Liao et al. (2020) as:
     $$\frac{1}{10} \sum_{i,j} \left| \frac{\text{cov}_r^{i,j}}{\sqrt{\text{cov}_r^{i,i}\text{cov}_r^{j,j}}} - \frac{\text{cov}_f^{i,j}}{\sqrt{\text{cov}_f^{i,i}\text{cov}_f^{j,j}}} \right|,$$
     using a hardcoded divisor of **`10`** regardless of feature dimension $d$.
  5. **Relative Improvement Formula (Sec. 5.2, p. 6):** $e_{\text{rel}} = (e_2 - e_1) / e_2$, where $e_2$ is the second-best error and $e_1$ is `Ours`.
* **Qualitative Metrics (Sec. 5.3 & App. E.6):** 2D t-SNE projections, 1D KDE PDFs (feature-aggregation method unspecified), and 2D cluster Wasserstein distances (Table 16; exact optimal-transport solver/p-norm unspecified).
* **Hardware, Runtime & Reproducibility Metadata:**
  * **GPU:** `NVIDIA RTX 3090` (stated in Table 14 caption p. 22 and App. E.7 p. 25).
  * **Training Time Protocol (App. E.7):** Pure net training hours until best discriminative score (evaluated every 10 epochs; excludes sampling & evaluation overhead), using *"identical hardware (RTX3090) and batch size settings"* across models (note batch sizes vary from 16 to 128 across datasets/lengths in Tables 10–12).
  * **Completion Timing Protocol (Table 14, App. E.3):** 200 training epochs and 1,024-sample imputation time on RTX 3090.
  * **Replicates, Standard Deviations & Random Seeds:** **ZERO random seeds, ZERO replicate/run counts, and ZERO standard deviations** are reported anywhere in the paper (directly contradicting Appendix E.5 p. 23, which claims Tables 18–20 include standard deviations!).

---

#### Paper-Internal Anomalies & Methodological Flags (Catalogued Strictly from Local Paper Files)

1. **Complete Absence of Split Specification, Normalization, Seeds, and Run Counts — Plus Eval-Metric Checkpoint Selection:**
   * Zero occurrences of `split`, `train set`, `test set`, `validation`, `holdout`, `seed`, `normalize`, `scaling`, `min-max`, or `z-score` in `main.tex`.
   * Appendix E.7 (p. 25) explicitly reveals checkpoint selection chooses the epoch with the best **Discriminative Score** computed *"against the real data"* every 10 epochs — directly optimizing/early-stopping on the primary evaluation metric without disclosing a held-out validation split.
2. **Promised Standard Deviations Completely Absent (Appendix E.5, p. 23):**
   * Appendix E.5 states: *"We present the complete results, **including standard deviations**, for the experiment conducted in the main text in Sec. 5.2. In Tab. 18, Tab. 19, and Tab. 20..."*
   * Zero standard deviations (`±`), min/max ranges, or run counts appear in Tables 18, 19, 20, or anywhere else in the 28-page PDF.
3. **Contradictory Metric Direction for Predictive Score (Appendix D.3, p. 19):**
   * Section 5.2 (p. 6) defines Predictive Score as TSTR MAE with *"lower scores are better"* ($\downarrow$ in all tables), whereas Appendix D.3 (p. 19) writes *"trained on generated data and tested on real data, **or vice versa**. A **higher** predictive score indicates better alignment between real and generated distributions."*
4. **Table 1 vs. Table 17 Training-Time Contradictions (`Energy`/`Electricity` Swap + Missing 70% Block at Length 768 + `ETTm2` Error):**
   * **Length 24 `Energy`/`Electricity` swap in Table 17:** Table 17's length-24 `Energy` column lists KoVAE `[12.20, 28.59, 8.91]` (mean **`16.57`**) and Ours `[2.80, 2.51, 2.02]` (mean **`2.44`**) — matching Table 1's **`Electricity`** column (`16.57` / `2.44`) to 2 decimals, NOT Table 1's `Energy` column (`9.31` / `1.00`)!
   * **Missing 70% block in Table 17 (Length 768):** Despite caption & prose claiming all three missing rates (`30%, 50%, 70%`), Table 17 prints **only 30% and 50%** for `Seq. Len. = 768`. Yet every length-768 entry in Table 1 differs from the 2-rate mean of Table 17 (e.g., KoVAE `ETTm2`: Table 1 = `72.58` vs Table 17 2-rate mean `57.57`, implying an omitted 70% run of `102.60 h`; Ours `Sine`: `8.24` vs `2.91`, implying `18.90 h`).
   * **Length-96 `ETTm2` & `ETTm1` mismatches:** Table 1 lists KoVAE `ETTm2 = 26.51 h` vs Table 17 `mean(25.92, 11.90, 15.77) = 17.86 h` (`+8.65 h` error!), and `ETTm1 = 14.61 h` vs Table 17 `14.91 h`.
   * **Appendix E.7 claimed speedups vs Table 17:** Prose claims `~80%` (L24), `~87%` (L96), `~85%` (L768), whereas Table 17 yields `79.22%` (L24), **`89.59%`** (L96), and `85.47%` (L768 over only 2 drop rates).
   * **Figure 3 (`disc_time_graph.pdf`) X-coordinate drift:** Vector-extracted Figure 3 times disagree with Table 1 averages on 4 of 6 points (`Ours (96) = 1.98 h` vs Table 1 `1.54 h`; `Ours (768) = 5.98 h` vs `6.64 h`; `KoVAE (24) = 7.25 h` vs `7.45 h`; `KoVAE (96) = 14.53 h` matches Table 17 `14.53 h` instead of Table 1 `15.57 h`).
5. **Table 2 vs. Table 18 & Table 3 vs. Table 19 Arithmetic Discrepancies (and Missing MuJoCo in Table 2):**
   * **MuJoCo silently omitted from Table 2:** Included in Table 1, Table 10, and Table 18 (10 datasets), yet dropped without note from main-text Table 2 (9 datasets).
   * **18 cells in Table 2** disagree with `mean(30%, 50%, 70%)` from Table 18 by `>0.0015`, notably `TimeGAN Corr.` (`Etth1: 3.743` vs `5.144`; `Stock: 1.399` vs `1.883`; `Weather: 1.200` vs `0.769`; `Ettm2: 0.579` vs `0.365`), `Ours Corr.` (`Energy: 0.922` vs `1.006`; `Etth2: 0.054` vs `0.066`), `KoVAE Electricity FID` (`6.163` vs `6.396`), and `Ours Sine Disc.` (`0.010` vs `0.0117`).
   * **1 cell in Table 3** disagrees with Table 19: `Length = 96, Pred., KoVAE, Energy` is `0.080` in Table 3 vs `mean(0.077, 0.063, 0.064) = 0.068` in Table 19 (`+0.012`).
6. **Cross-Table Value Contradictions Across Ablation Tables (Tables 7, 8a, 8b, 15 vs. Tables 3, 18, 20):**
   * `Len 24, 70% Drop, Stock, Ours`: Disc. = `0.007` (Tables 7 & 8a) vs **`0.010`** (Table 18); Pred. = `0.011` (Table 8a) vs **`0.012`** (Table 18).
   * `Len 24, 50% Drop, Stock, Zero-fill + Mask`: `0.168` (`Ours (Mask Only)` in Table 7) vs **`0.158`** (`0 -> NaN` in Table 8b).
   * `Len 768, 30% Drop, Energy, Ours`: Disc. = `0.170` (Table 7) vs **`0.145`** (Table 20).
   * `Len 768, 50% Drop, Stock, Ours`: Disc. = `0.033` (Table 7) vs **`0.029`** (Table 20).
   * **Table 15 vs. Table 3 conflict:** Table 15 (`Joint training with pre-training (Ours)`, avg 30%/50%/70% at len 768) reports `Energy = 0.222, Stock = 0.024` (matching Table 7's means `0.2217 / 0.0237`), contradicting Table 3 (`Energy = 0.213, Stock = 0.022`, matching Table 20's means `0.2133 / 0.0223`).
7. **Table 9 (`tab:ablation_de`, p. 16) Column Header Typo:**
   * Prints `30%: ETTh1, ETTh2 | 50%: ETTh2, ETTh2 | 70%: ETTh2, ETTh2` — the 3rd and 5th data columns are misprinted as `ETTh2` instead of `ETTh1` (confirmed by App. A prose p. 15 and Table 18).
8. **Table 16 (`tab:wass_dist`, p. 24) Dataset-to-Drop-Rate Swap vs. Figures 4, 8, 9 & Missing Regular Plots:**
   * Figure 4 (70% drop) plots `Energy / Weather / Stocks`, while Figures 8 (50%) and 9 (30%) plot `ETTh1 / ETTm2 / Sine`. Yet Table 16 assigns `Energy / Weather / Stocks` to **`30% Drop`** and `ETTh1 / ETTm2 / Sine` to **`50% Drop` and `70% Drop`** — swapping the 30% and 70% triplets!
   * Section 5.3 (p. 6) refers readers to App. E.6 for *"regular and irregular 30% and 50% settings"*, but **no regular (0% missing) visualization exists** in App. E.6.
9. **Main-Text vs. Appendix Method Discrepancy (GRU Decoder & Joint Training Omitted from Secs. 3–4 & App. B):**
   * Main text calls the method a *"two-step framework"* without mentioning the **GRU decoder** (seen only in Fig. 2) or **joint end-to-end training** of AE + U-Net after brief pre-training (revealed only via Fig. 2's fire icon and App. E.4).
   * Appendix B Eq. (2) omits the EDM weighting $\lambda(\sigma)$, omits any joint loss combining $\mathcal{L}_e^{t=0}$ and $\mathcal{L}_{\text{diff}}$, and defines $x$ as *"the input time series with missing values"* instead of the AE-completed delay-embedded image.
10. **Delay Embedding Formula & Hyperparameter Table Anomalies (App. A & Tables 10–12):**
    * Appendix A p. 15 says $n$ *"determines the number of columns"* while writing $X \in \mathbb{R}^{n \times q}$ ($n$ rows, $q$ columns); the matrix shows top-right entry $x_{L-n}$ (off by 1 from $x_{L-n+1}$) and second-column bottom entry $x_{n+m+1}$ (off by 1 from $x_{n+m}$).
    * Table 10 (len 24) lists `image size = 16 × 16` (`ETTh1/ETTh2/ETTm1`) and non-square `16 × 8` (`ETTm2`) despite `DE embedding(n) = 8, delay(m) = 3` and `attention revolution [sic] = [8, 4, 2]`.
    * Table 11 (len 96) lists `DE delay(m) = 24` for `Weather` and `Energy` (probable copy-paste from Table 12 len 768, since $q = \lceil(96-32)/24\rceil = 3$ leaves almost the entire $32\times 32$ image zero-padded).
    * All 3 hyperparameter tables print `attention revolution` (typo for `attention resolution`), mislabel EDM `channel_mult` tuples as `in channels`, and omit `KDD-Cup` and `Traffic` completely (as well as optimizer, LR schedule, epochs, GRU dims, and EDM noise schedule).
11. **Table 5 Relative Improvement Calculation Mismatch (Sec. 5.4, p. 8):**
    * Sec. 5.4 claims `26.8%` (Disc.) and `50.3%` (Pred.) average relative improvement on Table 5. Using the paper's Sec. 5.2 formula `mean((e2-e1)/e2)` over the 12 cells yields **`32.94%`** (Disc.) and **`45.53%`** (Pred.); using relative improvement of overall means yields **`27.74%`** (Disc.) and **`50.51%`** (Pred.). (In contrast, Tables 2, 3, and 4 relative improvement numbers reproduce cleanly within `≤ 0.1%` against the true second-best baseline!)
12. **Selective Boldface Omissions on Ties (Tables 8a & 8b):**
    * Table 8a (`Pred.`, Energy): `Vanilla Folding` ties `Ours DE` at `0.047` across 30%, 50%, and 70% drop, yet only `Ours DE` is bolded/shaded.
    * Table 8b (`Pred.`, Energy): `SI` ties `Ours (TST)` at `0.047`, yet only `Ours (TST)` is bolded/shaded.
13. **Figure 5 vs. Figure 6 Inference-Time Mismatch & Appendix C.1 vs. C.3 Contradiction:**
    * Vector-extracted `Ours (24)` single-sample inference time is **`1.100 s`** in Figure 5 vs **`1.002 s`** in Figure 6 (all other 5 points match to `0.001 s`).
    * Appendix C.1 calls `Ours` inference time *"nearly constant"* across lengths (with crossover at `~4,500`; exact vector crossover `~4,660`), whereas Appendix C.3 calls it *"linear"*.
14. **Minor Formatting, Citation & Metric-Scaling Artifacts:**
    * **Unnumbered cropped PDF graphic (`delay_embedding.pdf`, p. 16):** Placed inside Table 9 without a `\caption`; hides 3 cropped-out panels (`Time Series`, `Gramian Angular Field`, `STFT (real)`) outside its PDF MediaBox.
    * **Hardcoded `1/10` factor in Correlational Score (App. D.3, p. 19):** Does not normalize by $d^2$, making high-dimensional datasets (`Electricity`, `Energy`, `Weather`) mechanically produce much larger correlation scores than low-dimensional ones (`Sine`, `Stock`).
    * **Citations & Labels:** App. D.3 cites Jeha et al. (2022) as *"Paul et al. (2022)"*; KDD-Cup is absent from App. D.2; Table 13 uses leftover label `\label{tab:ablation_stock_only}`; Table 7 uses `\multirow{5}` for 6-row blocks; Sec. 1 cites *"540% worse"* without specifying source datasets/table; inconsistent decimal places (`5.840` in Table 1, `20.184` in Table 18, `5.49` in Table 20).

---

## Stage 2: Official Repository Forensic Audit

### 2.1 Repository Provenance, Licensing, File Tree, Dependencies & AST Verification

* **Official Repository Inspected (Read-Only Local Clone):**
  * **GitHub URL:** `https://github.com/azencot-group/ImagenI2R`
  * **Branch:** `main`
  * **Verified Commit SHA (`HEAD`):** `10eb8db6356c7824d50238e44e14d1d92a5105e2` (`2026-02-18`, commit message: `"Fix propagate_values bug"`).
  * **License & Legal Conflict:** **No `LICENSE` file exists** in the repository root. `README.md:5` displays an `MIT` badge, directly conflicting with the NVIDIA EDM source files (`models/networks.py:1–6`, `utils/persistence.py:1–6`, `utils/dnnlib/utils.py:1–6`), which carry the **non-commercial Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (`CC-BY-NC-SA 4.0`)** license header. *(Note: `README.md:12` also links the wrong arXiv paper — `https://arxiv.org/abs/2410.19538` = ImagenTime NeurIPS 2024 instead of `2510.06699` = ImagenI2R NeurIPS 2025 — and `README.md:195–202` has double-brace BibTeX syntax errors and `TODO` volume/pages.)*
* **Complete File Tree (58 files total: 27 `.py`, 27 `.yaml`, `README.md`, `requirements.txt`, `visuals/model_architecture.png`, `utils/loggers/neptune/project.txt` [0 bytes]):**
  * Root: `README.md`, `requirements.txt`, `run_irregular.py`
  * `configs/`: `seq_len_24/` (10 YAMLs: `electricity`, `energy`, `etth1`, `etth2`, `ettm1`, `ettm2`, `mujoco`, `sine`, `stock`, `weather`), `seq_len_96/` (9 YAMLs: same minus `mujoco`), `seq_len_768/` (8 YAMLs: same minus `mujoco`, `electricity`)
  * `models/`: `TST.py`, `decoder.py`, `ema.py`, `img_transformations.py`, `networks.py`, `our.py`, `sampler.py`
  * `metrics/`: `__init__.py`, `context_fid.py`, `correlation_score.py`, `discriminative_torch.py`, `predictive_metrics.py`
  * `utils/`: `__init__.py`, `persistence.py`, `utils.py`, `utils_args.py`, `utils_data.py`, `dnnlib/{__init__.py,utils.py}`, `loggers/{__init__.py,base_logger.py,composite_logger.py,mlflow_logger.py,neptune_logger.py,print_logger.py,tensorboard_logger.py,neptune/project.txt}`
  * `visuals/`: `.gitkeep`, `model_architecture.png`
* **Static AST Verification (`python3 -B` + `ast.parse`, Python 3.9.6):** **`27 / 27` `.py` files pass `ast.parse` with `0` syntax errors.**
* **Dependencies, Portability & Build Risk (`requirements.txt:1–9`):**
  * Pinned lower bounds: `numpy>=1.24.3`, `requests>=2.31.0`, `Pillow>=10.0.0`, `omegaconf>=2.3.0`, `torch>=2.7.1`, `scipy>=1.11.2`, `scikit-learn>=1.3.0`, `tqdm>=4.66.1`, `matplotlib>=3.10.6`.
  * **Zero custom C++/CUDA extensions:** Pure PyTorch (`Conv2d`, `GroupNorm`, `einsum`, and `torch._softmax_backward_data` inside `AttentionOp.backward` at `models/networks.py:123`). Optional `neptune` and `tensorboard` imports occur lazily inside `__init__` (`utils/loggers/neptune_logger.py:32`, `tensorboard_logger.py:8`), so default `PrintLogger` runs without them.
  * **Hardcoded CUDA crashes & runtime traps:**
    1. `models/img_transformations.py:170`: **`return reconstructed_ts.cuda()`** — unconditionally crashes on CPU/macOS MPS despite `run_irregular.py:110` setting `args.device = "cuda" if torch.cuda.is_available() else "cpu"`.
    2. `metrics/context_fid.py:656, 123`: Hardcodes **`device=0`** in `TS2Vec(..., device=0)` (crashes on non-CUDA systems).
    3. `metrics/context_fid.py:70`: `dtype=np.bool` (removed in NumPy `>=1.24`, directly contradicting `requirements.txt:1`'s `numpy>=1.24.3`; dead code in default path because `data_dropout` is uncalled).
    4. `utils/utils_data.py:6`: Unused internal import `from numpy.f2py.auxfuncs import throw_error` (fragile across NumPy 2.x).
    5. `utils/utils.py:26–30`: `restore_state()` calls undefined `restore_checkpoint(...)` (`NameError` whenever `--resume True` is passed).
    6. `run_irregular.py:291–292`: Calls `torch.random.manual_seed(args.seed)` followed by **`np.random.default_rng(args.seed)`** (discarding the returned `Generator`!), leaving global legacy `np.random.*` completely **unseeded** across sine generation, window shuffling, Gaussian noise injection, and every evaluator!

---

### 2.2 Data Loaders, Scaling Scope, Irregular Masking & YAML Config Audit

* **External Data Acquisition (`README.md:38–56`, `utils/utils_data.py:48–76, 141–169`):**
  * **Zero datasets are committed in git.** `README.md:40` instructs users to manually download all data from an unversioned Google Drive folder (`https://drive.google.com/drive/folders/1fGGs6E5zlHxHiqqpGuQSESyEOt5GZpwg?usp=sharing`) into `data/`: 8 CSVs (`electricity.csv`, `energy.csv`, `ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv`, `stock.csv`, `weather.csv`, loaded via `np.loadtxt(..., delimiter=",", skiprows=1)` at `utils_data.py:154–168`) plus 3 pre-serialized PyTorch tensors (`mujoco_irregular.pt`, `mujoco_regular.pt`, unused `mujoco.pt` loaded via `torch.load` at `utils_data.py:39, 55–57`). Because `data/` is absent from the repo, exact CSV row counts cannot be audited from git alone (only `sine` hardcodes `args.dataset_size = 10000` at `utils_data.py:217`).
* **Dataset Coverage & Confirmed Feature Dimensions (`utils_args.py:40–41`, `utils_data.py:151, 216–242`, `configs/**/*.yaml`):**
  * Only **10 of 12** paper datasets exist in the repo: `sine` ($d=5$), `stock` ($d=6$), `ETTh1/ETTh2/ETTm1/ETTm2` ($d=7$), `mujoco` ($d=14$), **`weather` ($d=21$)**, `energy` ($d=28$), and **`electricity` ($d=321$**, also confirmed by `metrics/correlation_score.py:42` docstring `when n == 321`).
  * **USHCN Citation Refuted:** Every `weather.yaml` config (`configs/seq_len_{24,96,768}/weather.yaml`) sets **`input_channels: 21`** (`input_size: 21`), confirming the dataset is the standard **21-feature Autoformer / MPI-BGC Weather CSV**, **NOT** the 1,218-station daily USHCN dataset cited in Paper Appendix D.2 (p. 18 fn. 2)!
  * **Completely Missing Paper Experiments (0 Code, 0 Configs):** **`KDD-Cup`** (Table 4, $L=10{,}920$), **`Traffic`** mixed-type categorical embeddings & postprocessing (Table 13, App. E.2), **40% continuous block missingness** (Table 6), **Vanilla Folding / GAF / old-inverse DE** (Tables 8a & 9), **LI / PI / SI / NCDE / CSDI** imputers (Tables 8b & 14), **Mask Only / Without Mask / Independent two-stage** toggles (Tables 7 & 15), **natural-vs-unnatural kernel studies** (Figs. 1 & 7), **all baselines** (`TimeGAN-Δt`, `GT-GAN`, `KoVAE`, `TimeAutoDiff`, `TransFusion`), and **all qualitative/timing scripts** (Figs. 3–9, Table 16).
* **Split Topology, Chronological Reversal, Global Scaling & Masking (`utils/utils_data.py:48–249`):**
  1. **`NO_HOLDOUT_POPULATION` (100% Train = Test Windows, `utils_data.py:243–249`):** Line 248 literally comments `# For the time series benchmark, the entire dataset for both training and testing`. `train_loader` wraps `irregular_train_set` and `test_loader` wraps `ori_train_set` — **100% of the exact same stride-1 overlapping windows** (`for i in range(0, len(ori_data) - seq_len)`, `lines 189–191, 203–205`), shuffled identically by unseeded `np.random.permutation` (`lines 194, 210`).
  2. **Blind Chronological Reversal on All 8 Real CSVs (`utils_data.py:171`):** `ori_data = ori_data[::-1]` reverses every CSV! Inherited from TimeGAN's reverse-chronological `stock_data.csv`, this flips chronological series (`ETTh1/2`, `ETTm1/2`, `weather`, `energy`, `electricity`) **backwards in time** unless the external Drive CSVs were pre-reversed.
  3. **Full-Series Global `[0, 1]` MinMax Scaling (`utils_data.py:10–26, 173`):** `MinMaxScaler(ori_data)` computes global columnwise `min`/`max` over the entire raw series prior to windowing, masking, or noise injection.
  4. **Gaussian Noise Injection (`utils_data.py:125–138, 176–177`):** `np.random.normal(0, noise_level, data.shape)` (unseeded!) adds noise with **standard deviation** `gaussian_noise_level` **after** `[0, 1]` scaling (`line 173` → `line 177`). Yet `TST_Decoder` ends with `F.sigmoid` (`models/decoder.py:23`), strictly clamping AE reconstructions back to `(0, 1)`!
  5. **Global Pre-Window Timestep-Wise Missingness (`utils_data.py:61–65, 93, 116–117, 178–182`):** Uses a fixed `torch.Generator().manual_seed(56789)` to drop **entire multivariate timesteps** (all $d$ channels set to `NaN` together, keeping an appended integer index column `0..T-1` at `lines 119, 200`). For all 8 real CSVs (`lines 180–182`), masking runs **once on the raw unwindowed series BEFORE stride-1 slicing**, so adjacent overlapping windows share identical missing dates (allowing individual windows to have higher/lower missing fractions or even be all-NaN, patched by `propagate_values` copying an adjacent batch element `tensor[b] = tensor[b+1]` at `run_irregular.py:25–39`!). On `sine` and `mujoco`, timestep drops are drawn per sequence.
  6. **`sine` Formula Contradicts Paper Appendix D.2 (`utils_data.py:101–111`):** Generates `freq ~ U(0, 0.1)`, `phase ~ U(0, 0.1)`, `sin(freq * j + phase)` (no $2\pi$ factor!), rescaled `(temp + 1) * 0.5` — matching TimeGAN, NOT Paper App. D.2's $\sin(2\pi f_i t + \theta_i)$ with $f_i \sim U[0, 1], \theta_i \sim U[-\pi, \pi]$.
* **Config File Bugs & Silent CLI Override Trap (`utils/utils_args.py:68, 84, 97–99`, `configs/`):**
  * **Silent `first_epoch` override (`utils_args.py:68, 97–99`):** `parse_args_irregular()` only copies YAML fields when `v is None`. Because `--first_epoch` has `default=2` (`line 68`), **`first_epoch: 30` in 26 of 27 YAMLs is silently ignored at runtime** unless explicitly passed on the CLI! (Same trap affects `--logging_iter` default `10` and `--ts_rate` default `0`.)
  * **Dead `--ts_rate` argument (`utils_args.py:84`):** Never referenced anywhere in the codebase (`grep` confirms `utils_args.py:84` is its sole occurrence), contradicting Paper Tables 10–12's claim of `teacher forcing rate = 0.2` on `Stock`. (Likewise `--x_hidden`, `--last_activation_r`, `--new_metrics`, `--percent`, `--save_model` are dead CLI flags.)
  * **Broken & mismatched YAMLs:**
    * `configs/seq_len_768/weather.yaml`: sets **`dataset: energy`** alongside `input_channels: 21` — crashes with a `28 != 21` channel mismatch!
    * `configs/seq_len_96/electricity.yaml`: exists in repo (unused in paper) with **`img_resolution: 8`** despite `delay: 6, embedding: 16` (`16×16` DE output) and `attn_resolution: [16, 8, 4, 2]` — crashes/truncates on sampling!
    * `configs/seq_len_96/energy.yaml` (`batch_size: 16`) and `configs/seq_len_96/stock.yaml` (`batch_size: 128`) are **swapped** relative to Paper Table 11 (`128` vs `16`).
    * `configs/seq_len_768/energy.yaml` uses **`ch_mult: [1, 2, 4, 8]`** vs. Paper Table 12's `[1, 2, 2, 4]`.
    * `configs/seq_len_24/{etth1,etth2,ettm1,ettm2}.yaml` all use **`img_resolution: 8`**, proving Paper Table 10's `16×16` / `16×8` entries were LaTeX typos.
    * `configs/seq_len_96/{energy,weather}.yaml` genuinely set `delay: 24, embedding: 32, img_resolution: 32`, confirming Paper Table 11's wasteful layout where `ts_to_img` fills only `4` of `32` columns (`87.5%` zero-padding!).

---

### 2.3 Model Architecture, Training Dynamics, Masked Noise & Parameter Counts

* **Completion Autoencoder (`models/TST.py`, `models/decoder.py`, `run_irregular.py:129–165`):**
  * **`TSTransformerEncoder` (`models/TST.py:153–206`):** `Linear(d, 40)` scaled by $\sqrt{40}$ → `FixedPositionalEncoding(max_len=seq_len, dropout=0.1)` → `6` layers of `TransformerBatchNormEncoderLayer` (`d_model=40, n_heads=5, dim_feedforward=2048, gelu, dropout=0.1, BatchNorm1d`) → `gelu` → `Dropout(0.1)` → `Linear(40, 40)`. Missing `NaN`s are zeroed (`TST.py:192`) and masked via `src_key_padding_mask = ~padding_masks` (`TST.py:199`, where `padding_masks = ~torch.isnan(x).any(dim=-1)` at `run_irregular.py:177, 214`). The appended timestamp column is **stripped and never used** (`x[:, :, :-1]` at `run_irregular.py:175, 211`).
  * **`TST_Decoder` (`models/decoder.py:4–24`, `run_irregular.py:157–162`):** **3-layer bidirectional GRU** (`bidirectional=True, num_layers=3`) with `hidden_dim = int(40 + (d - 40) / 2)` (`run_irregular.py:159`) → `Linear(2 * hidden_dim, d)` → **`F.sigmoid`** (`decoder.py:23`, non-autoregressive parallel decoding; zero teacher forcing).
  * **Optimizer & Loss (`run_irregular.py:89–94, 163, 185–189`):** `optim.Adam` with default **`lr = 1e-3`** (NOT `1e-4`), minimizing **`_loss_e_0 = torch.sqrt(F.mse_loss(x_tilde[~nan], x[~nan])) * 10`** = **$10 \times \text{RMSE}$** (NOT plain MSE as in Paper App. B.1 Eq. 1!).
* **CRITICAL MECHANISTIC FINDING — Zero Diffusion-to-AE Gradients & Reconstructed Observed Pixels (`run_irregular.py:209–244`):**
  1. **Observed values are NOT restored before diffusion (`run_irregular.py:217–220`):** `x_recon = decoder(embedder(x_ts, padding_masks))` is transformed directly via `x_tilde_img = model.ts_to_img(x_recon)` and passed into `model.loss_fn_irregular(x_tilde_img, mask)`. Even at observed positions (`mask == 1`), the diffusion loss denoises **AE reconstructions `x_recon`**, NOT the true ground-truth observations `x_ts`!
  2. **Zero diffusion gradient reaches the AE (`run_irregular.py:227–243`):** Although `loss.backward()` at `line 227` backpropagates through `x_recon -> decoder -> embedder` (wasting full backprop compute), `optimizer.step()` (`line 229`) updates **only** `model.parameters()` (the U-Net). Then `lines 233–243` run a second AE forward pass and call **`optimizer_er.zero_grad()` at line 241 — completely erasing all diffusion gradients on `embedder`/`decoder`** before calling `loss_e.backward(); optimizer_er.step()`! Thus there is **zero joint gradient coupling from diffusion into the AE** — the AE merely keeps taking standalone `10 × RMSE` steps in parallel with U-Net training (refuting App. E.4's claim of bidirectional interaction between generative and imputation losses).
* **Delay Embedding, Masked Forward Noise & No-Op Unpad (`models/img_transformations.py`, `models/our.py`, `models/networks.py`, `models/sampler.py`):**
  * **Diffusion Backbone (`models/our.py:17–41`, `models/networks.py:372–434, 632–673`):** `EDMPrecond` wrapping **`DhariwalUNet`** (`num_blocks=3, channel_mult_emb=4, dropout=0.10, channels_per_head=64`, NOT `SongUNet`), `P_mean=-1.2, P_std=1.2, sigma_data=0.5, sigma_min=0.002, sigma_max=80, rho=7`, trained with `AdamW(lr=1e-4, weight_decay=1e-5)` (`run_irregular.py:117`), `clip_grad_norm_(..., 1.0)` (`line 228`), and `LitEma(decay=0.9999, warmup=100)` (`our.py:39`, `ema.py:5–79`, undisclosed in paper).
  * **Undisclosed Masked Forward Noise (`models/our.py:70–78`):**
    ```python
    n = torch.randn_like(y) * sigma
    masked_noise = n * (mask)
    D_yn = self.net(y + masked_noise, sigma, labels, augment_labels=augment_labels)
    ```
    Missing/imputed pixels (`mask == 0`) receive **ZERO noise** during training (`y + n * mask`), directly contradicting Paper App. B.2 Eq. (2) ($x + \sigma n$) and creating a train/inference mismatch (inference in `models/sampler.py:45, 70` starts from full Gaussian noise across every pixel).
  * **Zero-Padding Receives `mask = 1` & No-Op `unpad` (`models/img_transformations.py:59–108`, `run_irregular.py:216`, `models/our.py:64–66`):** `DelayEmbedder.ts_to_img()` pads unused right/bottom pixels with **`0`** (not `NaN`), so `mask = torch.isnan(x_img).float() * -1 + 1` assigns **`mask = 1` to all zero-padding pixels** (`10/64 = 15.6%` at $L=24$; `904/1024 = 87.5%` on Energy/Weather $L=96$!). Furthermore, `our.py:64–65` calls `self.unpad(x * mask, x.shape)` using the already-padded `x.shape` — a **complete no-op** — and `our.py:66` averages `(weight * (output - x)**2).mean()` over all pixels including masked-out zeros (scaling effective loss by $1 - \text{missing\_rate}$).
  * **Averaging Inverse DE (`models/img_transformations.py:111–170`):** `create_mapping()` builds `ts_idx -> [(row, col), ...]` and `img_to_ts()` computes the elementwise mean over all occurrences (matching Paper Sec. 4.2 & App. A; hardcoded `.cuda()` at `line 170`).
  * **Sampler & Exact NFE (`models/sampler.py:32–71`):** Exact deterministic EDM 2nd-order Heun ODE (`S_churn=0`): `18` Euler steps (`line 55`) + `17` 2nd-order corrections (`line 61`) = **`35` NFE** per batch (`self.betas/alphas/alpha_bars/deterministic` at `lines 16–20` are dead DDPM remnants).
* **Exact Analytic Parameter Counts (Computed from `networks.py`, `TST.py`, `decoder.py`; Omitted in Paper):**
  * `MuJoCo L=24` (`ch=14, unet=64, [1,2,2,2]`): `14.43M` (U-Net) + `1.04M` (TST) + `39K` (BiGRU `h=27`) = **`15.51M` total**.
  * `Stock L=24` (`ch=6, unet=128, [1,2,2,2]`): `57.56M` (U-Net) + `1.04M` (TST) + `29K` (BiGRU `h=23`) = **`58.63M` total**.
  * `Energy L=24` (`ch=28, unet=128, [1,2,2,4]`): `103.38M` (U-Net) + `1.04M` (TST) + `60K` (BiGRU `h=34`) = **`104.48M` total**.
  * `Electricity L=24` (`ch=321, unet=128, [1,2,2,4]`): `104.06M` (U-Net) + `1.05M` (TST) + `1.53M` (BiGRU `h=180`) = **`106.63M` total**.
  * `Energy L=768` (`ch=28, unet=128, [1,2,4,8]` in YAML): `358.97M` (U-Net) + `1.04M` (TST) + `60K` (BiGRU `h=34`) = **`360.07M` total**.

---

### 2.4 Evaluation Scripts & Oracle Checkpoint-Selection Leakage Audit

* **CRITICAL LEAKAGE — Continuous Oracle Checkpoint Selection on `test_loader` Discriminative Score (`run_irregular.py:247–285`):**
  * Every `args.logging_iter = 10` epochs (`line 247`, i.e., **100 times** across `1,000` epochs), `run_irregular.py` samples a full synthetic dataset matching `test_loader` (`ori_train_set` = 100% of real windows, `lines 255–265`), runs `scores = evaluate_model_irregular(real_sig, gen_sig, args)` (`line 267`), and checks:
    ```python
    if curr_disc_score < best_disc_score:
        new_scores = evaluate_model_irregular(real_sig, gen_sig, args, calc_other_metrics=True)
        ...
        save_checkpoint(..., disc_score=best_disc_score, pred_score=pred_score, fid_score=fid_score, correlation_score=correlation_score)
    ```
    (`run_irregular.py:275–284`). Not only does training select checkpoints directly on the primary benchmark metric (`disc_mean`) computed on 100% of real data with zero validation split, it also scores `pred`, `fid`, and `corr` **exclusively on the single synthetic sample draw `gen_sig` that won the minimum-discriminative-score lottery**!
* **CATASTROPHIC BUG IN `metrics/predictive_metrics.py:133` (`iterations = 2`):**
  * `predictive_score_metrics()` (`lines 116–220`) trains a 1-layer CPU `GRUPredictorIrregular(input_dim=dim, hidden_dim=int(dim/2))` (predicting **all `dim` features** rather than TimeGAN's last-feature `GRUPredictorShortTerm`, which is defined at `lines 89–113` but never called) for **`iterations = 2`** (`line 133` — a leftover debug constant instead of TimeGAN's `5,000` iterations!). Line 130 also passes `ori_data` instead of `generated_data` to `extract_time()` for `generated_time`. Out-of-the-box predictive scores therefore evaluate an untrained 2-step random GRU!
* **Discriminative Evaluator (`metrics/discriminative_torch.py:57–133`):**
  * 1-layer unidirectional `nn.GRU(input_size=d, hidden_size=8 if d==1 else int(d/2))`, `iterations = 2000`, **`batch_size = 32`** (not TimeGAN's `128`), `Adam(lr=1e-3)`. `train_test_divide()` (`lines 6–34, 86`) applies an **unseeded** 80/20 random split to stride-1 overlapping windows — leaking `L-1` out of `L` timesteps between discriminator train and test sets!
* **Context-FID Evaluator (`metrics/context_fid.py:655–684`):**
  * Instantiates and fits a **fresh `TS2Vec` encoder from scratch** (`device=0`, `output_dims=320`, `batch_size=8`, `lr=1e-3`, `max_train_length=3000`, `n_iters=200` if `size<=100k` else `600`) on **100% of `ori_data`** inside every `calc_other_metrics=True` call (`lines 656–658`).
* **Correlational Score Evaluator (`metrics/correlation_score.py:17–136`):**
  * Confirms Stage 1 Anomaly #14: `CrossCorrelLoss.compute` (`lines 112–115`) sums `|cacf_fake - cacf_real|` over lower-triangular pairs `torch.tril_indices(n, n)` (including diagonal `i == j`, `line 45`) and divides by hardcoded **`10.`** (`return loss / 10.`, `line 115`), regardless of $d$. Resamples both `x_real` and `x_fake` with replacement via unseeded `np.random.randint` (`lines 13–15, 127–128`).
* **Single-Iteration Evaluation & `NaN` SDs (`metrics/__init__.py:18`, `context_fid.py:669–676`, `correlation_score.py:8–10, 118`):**
  * All four metrics hardcode **`metric_iteration = 1` / `iterations = 1`**, directly explaining why zero SDs appear in Paper Tables 18–20 (and causing `display_scores` with `ddof=1` in `context_fid.py:669` and `correlation_score.py:8` to emit `std = nan, conf_interval = nan`!).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Audit Dimension | Stage 1 (Paper Claim, `arXiv:2510.06699v1`) | Stage 2 (Verified Repo Reality, `ImagenI2R @ 10eb8db6`) | Severity & Impact |
| :--- | :--- | :--- | :--- |
| **1. Data, Splits & Dataset Identity** | Claims 12 datasets (incl. **USHCN** 1,218-station Weather, **KDD-Cup** `10,920`, mixed-type **Traffic**); no split topology, windowing, or scaling disclosed; App. D.2 gives $x_i(t)=\sin(2\pi f_i t+\theta_i)$, $f_i\sim U[0,1]$. | `utils_data.py:151, 216–249`, `configs/`: only 10 datasets (**0 code/configs for `KDD-Cup` & `Traffic`**); **Weather is 21-col Autoformer CSV** (`input_channels: 21`), NOT USHCN; **`NO_HOLDOUT_POPULATION`** (`train_loader` = `test_loader` = 100% stride-1 windows); global `[0,1]` `MinMaxScaler` + blind `[::-1]` time reversal on all 8 CSVs (`lines 171–173`); `sine` uses `sin(U(0,0.1)*j + U(0,0.1))` (`lines 101–111`); external Google Drive download required. | **CRITICAL** — Wrong Weather citation, 2 datasets missing from repo, 100% train=test window overlap, and blind time-reversal risk. |
| **2. Irregular Masking & Noise Protocol** | Sec. 5.2: *"randomly omit 30% of the data in each training sample"*; Sec. 5.5 tests **40% continuous block missingness**; Sec. 5.4 adds $\mathcal{N}(0,\sigma)$ *"independently of data distribution or scale"*. | `utils_data.py:61–65, 176–182`: drops **entire timesteps** (all $d$ cols) with fixed seed `56789` **globally on raw CSV BEFORE stride-1 windowing**; **0 code for 40% continuous block missingness**; Gaussian noise is added **after** `[0,1]` scaling (unseeded) and clipped to `(0,1)` by `TST_Decoder` `F.sigmoid` (`decoder.py:23`); all-NaN windows copy adjacent batch rows (`run_irregular.py:25–39`). | **HIGH** — Block-missingness experiment absent; raw-series pre-window masking shares dates across windows; `sigmoid` clips noisy inputs. |
| **3. Model Architecture & Parameter Counts** | Secs. 3–4 describe TST + EDM U-Net ("two-step"); GRU decoder appears only in Fig. 2; `teacher forcing rate = 0.2` on Stock (Tables 10–12); parameter counts & EMA omitted. | `TST.py`, `decoder.py`, `our.py`, `networks.py`: 6-layer `BatchNorm` TST (`d_model=40, d_ff=2048`, strips timestamps at `run_irregular.py:175`) + **3-layer BiGRU + `F.sigmoid`** (`h = int(40+(d-40)/2)`); **`--ts_rate` is 100% dead code** (`utils_args.py:84`); backbone is **`DhariwalUNet`** (`15.5M–360.1M` params!) with `LitEma(decay=0.9999, warmup=100)`; Heun sampler = **35 NFE** (`sampler.py:46–63`). | **HIGH** — Undisclosed BiGRU/`sigmoid`/EMA/360M-param architecture; dead teacher-forcing hyperparameter in paper tables. |
| **4. Training Objective, Joint Gradients & Masked Noise** | App. B Eq. (1): plain MSE on $\mathcal{O}$; Eq. (2): full-image noise $x + \sigma n$ with masked loss; App. E.4 claims *"joint training"* gives *"interaction between imputation and generative learning"*. | `run_irregular.py:89–94, 215–243`, `our.py:64–78`: AE loss is **`10 × RMSE`** via `Adam(1e-3)`; diffusion denoises **AE reconstructions `x_recon`** even on observed pixels (`line 219`); **`optimizer_er.zero_grad()` (`line 241`) erases all diffusion gradients before AE step** (zero diffusion→AE gradient flow!); `forward_irregular` injects **masked noise `n * mask`** (`our.py:76`, leaving imputed pixels noise-free!), sets **`mask = 1` on zero-padded columns** (`line 216`), and `unpad(x*mask, x.shape)` (`our.py:64`) is a **no-op**. | **CRITICAL** — Core training mechanism (masked forward noise, no-op unpad, unmasked padding, zero diffusion→AE gradients, AE-reconstructed targets) diverges fundamentally from Paper Sec. 4 & App. B/E.4. |
| **5. Hyperparameters & YAML Configs** | Tables 10–12: `16×16`/`16×8` image size on ETT L=24; `energy L=96 bs=128`, `stock L=96 bs=16`; `energy L=768 ch_mult=[1,2,2,4]`; omits `epochs`, `first_epoch`, `weight_decay`. | `configs/`: ETT L=24 uses `8×8`; `energy/stock L=96` batch sizes are **swapped** (`16` vs `128`); `energy L=768` uses `[1,2,4,8]` (`360M` params); **`weather L=768` sets `dataset: energy`** (crashes!); **`electricity L=96` sets `img_resolution: 8` vs `embedding: 16`** (crashes!); **`utils_args.py:68,98` silently overrides `first_epoch: 30` to `2`** across 26/27 YAMLs! | **CRITICAL** — Multiple YAML configs crash or contradict Paper Tables 10–12; CLI default silently kills `first_epoch: 30`. |
| **6. Evaluation Protocol, Bugs & Checkpoint Selection** | App. E.5 promises *"standard deviations"* in Tables 18–20; App. D.3 claims *"higher predictive score"* is better; App. E.7 discloses checking Disc. every 10 epochs. | `run_irregular.py:247–285`, `metrics/`: **continuous oracle checkpointing** picks min `disc_mean` across 100 checkpoints on 100% real data and scores `pred/fid/corr` only on that winning sample draw; **`predictive_metrics.py:133` hardcodes `iterations = 2`** (untrained 2-step GRU!) & passes `ori_data` to `extract_time` (`line 130`); `metric_iteration = 1` (`__init__.py:18`) yields `0`/`NaN` SDs; `discriminative_torch.py` uses `bs=32` + unseeded 80/20 split over stride-1 windows; `context_fid.py:656` hardcodes `device=0` & refits TS2Vec on 100% real data; `img_transformations.py:170` hardcodes `.cuda()`; `np.random.default_rng(seed)` (`run_irregular.py:292`) is discarded (unseeded NumPy). | **CRITICAL** — Oracle test-metric cherry-picking invalidates fair comparison; shipped predictive evaluator is broken (`iterations=2`); non-CUDA crash. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Q1: Head-to-Head Fairness on `P01_uncond_ts_w24` and Irregular Benchmarks

* **NO for adopting ImagenI2R's repo protocol (`NO_HOLDOUT_POPULATION`, raw-series pre-window masking, 100-checkpoint `disc_mean` oracle selection, or its broken `iterations=2` predictive evaluator).** Copying Paper #23's reported numbers into a benchmark table is scientifically invalid due to continuous test-metric cherry-picking (`run_irregular.py:275–284`), stride-1 train/test window leakage (`utils_data.py:189–249`), unseeded NumPy RNG (`run_irregular.py:292`), and internal paper arithmetic/swap errors (Stage 1 Anomalies #4–6).
* **YES for adapting a cleaned `ImagenI2R` baseline into Paper 4's Shared Pipeline `P01_uncond_ts_w24` (both regular `0%` and irregular `30%/50%/70%` & `40%`-block benchmarks).** Once patched, ImagenI2R is a clean, pure-PyTorch (zero custom CUDA builds), high-capacity **2D Delay-Embedding EDM U-Net + TST-BiGRU Completion** reference baseline (`15.5M–104.5M` params at $W=24$, `35` NFE) that directly tests Paper 4's core architectural hypothesis against **DISB (`WindowAxial`)**:
  * **ImagenI2R:** 2D delay-embedding image folding (suffering 15.6%–87.5% zero-padding waste) + separate TST-BiGRU imputer (`F.sigmoid` `(0,1)` bottleneck) + `DhariwalUNet` diffusion (58M–360M params, fixed $L$, continuous-only).
  * **DISB (`WindowAxial`):** Native 1D temporal + cross-feature axial Schrödinger bridge operating directly on `(W, d)` windows with explicit observation mask $m$, zero 2D padding distortion, exact unbounded/quantile continuous + discrete categorical support, and orders-of-magnitude leaner parameter budget.
* **License Note:** Because `models/networks.py` (`DhariwalUNet`/`EDMPrecond`) is `CC-BY-NC-SA 4.0` (non-commercial), ImagenI2R is acceptable for academic benchmark comparisons in Paper 4 but must be tagged non-commercial in the registry.

### 4.2 Q2: Required Clean-Protocol Fixes Before Running ImagenI2R on `P01_uncond_ts_w24` & Irregular Variants

To build a leakage-free, reproducible **Clean ImagenI2R** adapter from commit `10eb8db6`:
1. **Eliminate Oracle Checkpoint Selection (`run_irregular.py:247–285`):** Disable in-loop evaluation on `test_loader` `disc_mean`. Train for a fixed epoch/step budget (or select checkpoints strictly by held-out validation masked denoising loss on a disjoint validation split) and run Paper 4's unified post-hoc `evaluate.py` once on freshly sampled synthetic trajectories against the held-out test split across `≥3` seeds.
2. **Fix Data Split, Time Direction, Scaling & Seeding (`utils_data.py`, `run_irregular.py:291–292`):**
   * Enforce strict chronological or entity holdout splits from `protocol/prepare.py` (disjoint train/val/test before stride-1 windowing, eliminating `L-1`-step window overlap).
   * Fit `MinMaxScaler` on the **training split only** (and remove the blind `ori_data[::-1]` reversal at `utils_data.py:171` for already-chronological series like ETT/Weather/Energy/Electricity; keep reversal only for reverse-chronological Google Stock).
   * Apply irregular missingness masks (30%/50%/70% timestep-wise and/or element-wise; 40% contiguous block) strictly inside the training split (never modifying held-out real test windows), and explicitly seed `np.random.seed(seed)` + `random.seed(seed)` + `torch.manual_seed(seed)` + `torch.cuda.manual_seed_all(seed)`.
3. **Patch Repo Crashes & Broken Config/Metric Traps:**
   * Replace `reconstructed_ts.cuda()` (`models/img_transformations.py:170`) with `reconstructed_ts.to(self.device)` and replace `device=0` (`metrics/context_fid.py:656`) with `args.device` (and fix `dtype=bool` at `line 70`).
   * Fix `utils/utils_args.py:68, 97–99` (`default=None` for `--first_epoch` and `--logging_iter`) so YAML `first_epoch: 30` actually takes effect.
   * Fix `configs/seq_len_768/weather.yaml` (`dataset: weather`), `configs/seq_len_96/electricity.yaml` (`img_resolution: 16`), and `configs/seq_len_96/{energy,weather}.yaml` (`delay: 6, embedding: 16, img_resolution: 16` instead of 87.5% padded `32×32`, or log both repo-verbatim and clean-DE variants).
   * **Never use shipped `metrics/predictive_metrics.py` as-is** (`iterations=2` bug at `line 133` + `extract_time(ori_data)` bug at `line 130`); score all models identically with Paper 4's canonical `evaluate.py` (with proper 5,000-step TSTR predictor, fixed-seed TS2Vec trained on train/test protocol, and normalized correlation score).
4. **Control Undisclosed Completion-Masking Variants (Diagnostic Ablation):** Keep the exact repo mechanism (`masked_noise = n * mask`, `mask=0` on missing entries, `x_recon` input, decoupled `optimizer_er.zero_grad()`) as `ImagenI2R-RepoExact` (with zero-padding masked out via `pad_mask` as a clean-fix diagnostic `ImagenI2R-CleanMask`) so any delta from zero-padding leakage or masked forward noise is transparently measured.

### 4.3 Q3: Exact DISB `WindowAxial` Packing Contract (Head-to-Head vs. Clean ImagenI2R)

| Benchmark Regime & Datasets | Split Topology | Window `W` & Observation/Active Mask `m` | Static `p` / Dynamic `q` & Supplied Design `D` | DISB Encoder & Blockwise Recoupling Grouping | Conditioning & Sampling Mode (vs. ImagenI2R) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`P01_uncond_ts_w24` Core Regular & Irregular (`30%, 50%, 70%`)** (`Stock` $d=6$, `Energy` $d=28$, `Sine` $d=5$, `MuJoCo` $d=14$, `ETTh1/2` & `ETTm1/2` $d=7$, `Weather` [Autoformer 21-col] $d=21$, `Electricity` $d=321$) | Canonical `P01` chronological holdout (real CSVs) / disjoint sequence holdout (`Sine`, `MuJoCo`) — zero stride-1 train/test window overlap | `W = 24`; during **training**, binary observation mask $m_{\text{obs}} \in \{0,1\}^{24 \times q}$ matches exact irregular drop pattern (timestep-wise 30/50/70% or element-wise); at **inference**, full regular grid $m \equiv \mathbf{1}^{24 \times q}$ | `p = 0`; `q = d` continuous channels; `D` = relative step grid `0..23` (no 2D padding pixels) | Train-only quantile or robust/min-max continuous codec (unbounded precision; avoids `TST_Decoder` `F.sigmoid` `(0,1)` boundary distortion). Groups: `{all q continuous channels}` for $q \le 28$; clustered/blockwise feature groups for `Electricity` ($q=321$). | **Unconditional regular generation** trained on irregular observations via masked bridge objective (directly comparable to ImagenI2R's unconditional regular output without needing a separate 3-layer BiGRU imputer or 2D delay embedding). |
| **Medium & Long Irregular (`L = 96, 768`)** (`ETTh1/2`, `ETTm1/2`, `Weather`, `Energy`, `Sine`, `Stock`) | Canonical chronological / disjoint sequence holdout (disjoint windows; no pre-split global scaling) | `W = 96` or `W = 768`; training observation mask $m_{\text{obs}} \in \{0,1\}^{W \times q}$; inference $m \equiv \mathbf{1}$ | `p = 0`; `q = d` continuous channels; `D` = step grid `0..W-1` (eliminates ImagenI2R's 87.5% zero-padding waste on `Energy`/`Weather` $L=96$) | Train-only continuous quantile/standard codec + axial temporal–feature attention (`O(W^2 + q^2)` or windowed axial at $W=768$ without collapsing temporal locality into 2D columns). | Unconditional regular trajectory generation (single bridge model per $W$, matched NFE/runtime budget vs. ImagenI2R's 35-NFE Heun EDM). |
| **Noisy Irregular (`50%` drop + $\mathcal{N}(0,\sigma)$) & `40%` Contiguous Block Missingness** (`Weather`, `Energy`, `ETTh1`, `Stock`; $W \in \{24, 96\}$) | Canonical chronological holdout; noise & contiguous blackout blocks injected strictly inside **train split only** | `W ∈ {24, 96}`; contiguous blackout mask $m_{\text{blk}} \in \{0,1\}^{W \times q}$ (exact block count & length logged); inference $m \equiv \mathbf{1}$ | `p = 0`; `q = d` continuous channels; `D` = step grid `0..W-1` | Train-only robust/quantile continuous codec (no `F.sigmoid` clipping of noisy values outside `[0,1]`). | Unconditional regular generation; optionally evaluate conditional inpainting/imputation of held-out blocks via **Algorithm 11 SMC** (a capability ImagenI2R lacks at inference because its TST AE is discarded). |
| **Mixed-Type Irregular (`Traffic`, UCI Metro Interstate, $W \in \{24, 96\}$)** | Canonical chronological holdout (`train/test` disjoint) | `W ∈ {24, 96}`; irregular mask $m_{\text{obs}}$ across mixed continuous + categorical channels; inference $m \equiv \mathbf{1}$ | `p = 0`; `q = 8` mixed channels (continuous weather/traffic volume + discrete holiday/weather categories); `D` = hourly grid `0..W-1` | Native DISB **joint continuous + discrete categorical bridge** (train-only vocab; exact categorical sampling without ad-hoc embedding postprocessing — note ImagenI2R repo has zero code for `Traffic`). | Unconditional mixed-type regular synthesis. |

---

## Stage 5: Reproducibility Verdict (Per Experiment)

| Experiment (`Model, Dataset, Task`) | Verdict | Strict `file:line` Evidence & Blocker / Fix Summary |
| :--- | :--- | :--- |
| **Standalone Cleaned `ImagenI2R` Baseline (`run_irregular.py` + `models/*`) Adapted onto Paper 4 `P01_uncond_ts_w24` & Clean Irregular (`30%/50%/70%`, `L=24/96/768`) Benchmarks** | **`ALMOST_SURELY_REPRODUCIBLE`** | Pure PyTorch (`27/27` `.py` files pass `ast.parse`; zero custom C++/CUDA builds; full `TSTransformerEncoder` + `TST_Decoder` + `DelayEmbedder` + `EDMPrecond/DhariwalUNet` + `DiffusionProcess` Heun sampler shipped). Requires 5 small, transparent surgical fixes before execution: (1) remove hardcoded `.cuda()` (`models/img_transformations.py:170`); (2) fix discarded `np.random.default_rng` (`run_irregular.py:292`) and `first_epoch` CLI override (`utils/utils_args.py:68, 98`); (3) remove oracle `test_loader` `disc_mean` checkpointing (`run_irregular.py:247–285`); (4) supply clean train-only splits/scaling (no `[::-1]` flip on chronological CSVs) via `protocol/prepare.py`; (5) score with Paper 4's canonical `evaluate.py` instead of shipped `metrics/`. Note `CC-BY-NC-SA 4.0` non-commercial license on `models/networks.py:1–6`. |
| **Paper Tables 1, 2, 3, 5, 17, 18, 19, 20 — `Ours` Rows (`Disc., Context-FID, Corr.`) on `Sine`, `Stock`, `Energy`, `ETTh1/2`, `ETTm1/2`, `Weather` (`L=24, 96`), `Electricity` (`L=24`), `MuJoCo` (`L=24`)** | **`ALMOST_SURELY_REPRODUCIBLE`** *(with unversioned external Drive data & config caveats)* | Training script (`run_irregular.py`), 25 valid YAMLs, and 3 of 4 metrics (`discriminative_torch.py`, `context_fid.py`, `correlation_score.py`) are present (`Sine` is self-contained at `utils_data.py:78–122, 217`). Cannot be rated `FULLY_REPRODUCIBLE` because: (1) all real CSVs + MuJoCo `.pt` files are absent from git (external unversioned Google Drive link at `README.md:40`); (2) `utils_args.py:68, 98` silently overrides `first_epoch: 30` to `2`; (3) `run_irregular.py:292` fails to seed `np.random`; (4) `metrics/__init__.py:18`, `context_fid.py:676`, `correlation_score.py:118` run `1` iteration (`NaN` SDs, contradicting App. E.5); (5) `context_fid.py:656` & `img_transformations.py:170` crash without CUDA; (6) published Tables 1–3 & 17–20 have irreconcilable internal arithmetic mismatches (`Energy`/`Electricity` swap & missing 70% L=768 in Table 17; 18 Table 2 vs Table 18 mismatches; `energy/stock L=96` swapped batch sizes). |
| **Paper Tables 2, 3, 5, 18, 19, 20 — All `Predictive Score` Rows (via Shipped `metrics/predictive_metrics.py`)** | **`BLACK_BOX_AVOID`** | Shipped `metrics/predictive_metrics.py:133` hardcodes **`iterations = 2`** (training a fresh random GRU for only **2 gradient steps** instead of 5,000!) and passes `ori_data` instead of `generated_data` to `extract_time` (`line 130`). Shipped code cannot reproduce any published Predictive Score row without modifying the evaluator. |
| **Paper Tables 1, 3, 17, 20 — `Weather` at `L=768` & Repo Config `Electricity` at `L=96`** | **`BLACK_BOX_AVOID`** *(as shipped; `ALMOST_SURELY_REPRODUCIBLE` for `Weather L=768` after 1-line YAML fix)* | `configs/seq_len_768/weather.yaml` sets **`dataset: energy`** with `input_channels: 21` (crashes with `28 != 21` shape error unless edited to `dataset: weather`); `configs/seq_len_96/electricity.yaml` sets `img_resolution: 8` with `embedding: 16` (resolution mismatch crash). |
| **Paper Table 4 — `KDD-Cup` Ultra-Long (`L=10,920`, `30%/50%/70%` Drop)** | **`BLACK_BOX_AVOID`** | **Zero** code, **zero** dataset loader (`utils_data.py:151`), **zero** CLI dataset option (`utils_args.py:40–41`), **zero** YAML config, **zero** DE/U-Net hyperparameters, and **zero** dataset description/source anywhere in the paper or repo. |
| **Paper Table 13 — `Traffic` Mixed-Type (Numerical + Categorical, `L=24, 96`)** | **`BLACK_BOX_AVOID`** | **Zero** categorical embedding layer, **zero** discrete decoding/postprocessing code, **zero** `Traffic` loader (`utils_data.py:151`), **zero** CLI option (`utils_args.py:40–41`), and **zero** YAML config anywhere in the repo. |
| **Paper Table 6 — `40%` Continuous Block Missingness vs. Random (`Weather`, `Energy`, `L=24, 96`)** | **`BLACK_BOX_AVOID`** | **Zero** contiguous block-missingness masking code exists in `utils_data.py` (only uniform random `torch.randperm` at `lines 63, 116, 180`), and block counts/lengths are unspecified in the paper. |
| **Paper Tables 7, 8a, 8b, 9, 14, 15, 16 & Figures 1, 3–9 — All Ablations, Multi-Baseline Comparisons (`TimeGAN-Δt`, `GT-GAN`, `KoVAE`, `TimeAutoDiff`, `TransFusion`, `NCDE`, `CSDI`), Natural-vs-Unnatural Kernel Studies & Plotting/Wasserstein Scripts** | **`BLACK_BOX_AVOID`** | **Zero** baseline implementations/wrappers, **zero** alternative image transforms (`Vanilla Folding`, `GAF`, old first-pixel inverse DE), **zero** alternative imputers (`GN`, `0`, `LI`, `PI`, `SI`, `NCDE`, `CSDI`), **zero** ablation flags (`Mask Only`, `Without Mask`, independent two-stage), **zero** kernel-analysis scripts (Figs. 1 & 7), and **zero** t-SNE / KDE / Wasserstein / inference-latency scripts exist in `ImagenI2R`; compounded by confirmed cross-table contradictions (Tables 7/8a/8b/15 vs Tables 3/18/20; Table 16 30%/70% dataset swap; Table 9 header typo). Never copy published baseline or ablation tables verbatim; re-run open baselines cleanly under Paper 4's unified harness. |
