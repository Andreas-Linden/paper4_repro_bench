# Figures Inventory — Paper #29: TimeVAE (`arXiv:2111.08095v3`) & KoVAE (`arXiv:2310.02619v2`)

**Sources:**
* **Part A — TimeVAE:** Local arXiv `2111.08095v3.pdf` (10 pages; metadata & page mapping via PDFKit), `29a_timevae/tex_src/main.tex`, and `29a_timevae/tex_src/images/` (12 PNG files total: 7 compiled across 4 figures + 5 uncompiled assets).
* **Part B — KoVAE:** Local arXiv `2310.02619v2.pdf` (27 pages; ICLR 2024 camera-ready; metadata & page mapping via PDFKit), `29b_kovae/tex_src/main.tex`, and `29b_kovae/tex_src/figures/` (27 image files total: 17 compiled across 16 numbered figures + 1 unnumbered wrapfigure inset + 10 uncompiled assets).
* **Epistemic Boundary:** Every caption, text claim, and plot-read observation below was extracted strictly from the local LaTeX sources and downscaled JPEG previews of the original figure assets. No GitHub repositories or external web resources were accessed.

---

# Part A — TimeVAE (`arXiv:2111.08095v3`)

## Summary Table of All 4 Compiled Figures (7 Unique PNG Assets) + 5 Uncompiled Assets

| Compiled Figure | PDF Page | LaTeX Location & Label | Image Asset(s) under `29a_timevae/tex_src/images/` | Type | Status in Compiled PDF |
| :---: | :---: | :--- | :--- | :--- | :--- |
| *(Commented out)* | — | `main.tex` L128–133 (`fig:1`) | `VAE.png` (`1065×544`) | AE vs. VAE schematic | **Not compiled** |
| **Figure 1** | p. 4 | `main.tex` L162–167 (`fig:vae_base`) | `VAE_Detailed.png` (`1235×364`) | Architecture block diagram (Base TimeVAE) | Compiled |
| **Figure 2** | p. 5 | `main.tex` L182–187 (`fig:vae_interpretable_block_diagram`) | `VAE-VAE_Interpretable2.png` (`1203×396`) | Architecture block diagram (Interpretable TimeVAE) | Compiled |
| **Figure 3** | p. 5 | `main.tex` L191–196 (`fig:vae_interpretable_trend_and_seasonality`) | `VAE-Trend_and_Seasonality.png` (`1210×404`) | Architecture diagram (Trend & Seasonality blocks) | Compiled |
| **Figure 4** | p. 8 | `main.tex` L256–266 (`fig:tsne`) | `TimeGAN_tsne_results.png`, `TimeVAE_tsne_results.png`, `RCGAN_tsne_results.png`, `TForcing_tsne_results.png` *(referenced in TeX as `Tforcing_tsne_results.png`)* (4 files, `2400×3300` each) | Empirical 2D t-SNE grids (4 models × 5 train sizes × 4 datasets = 80 panels) | Compiled |
| *(Unused drafts)* | — | *(none)* | `VAE-Level.png`, `VAE-Seasonality.png`, `VAE-Trend.png`, `VAE_Interpretable.png` (4 files) | Earlier draft architecture diagrams | **Not compiled** |

*(Note: `29a_timevae/tex_src/ICLR 2022 Data Generator/` holds an exact duplicate copy of `main.tex` and all 12 PNGs.)*

---

## Detailed Per-Figure Extraction — TimeVAE

### TimeVAE Figure 1: Block Diagram of Components in Base TimeVAE (`images/VAE_Detailed.png`)
* **PDF Location:** Section 3.3, p. 4 (`main.tex` L162–167, `\label{fig:vae_base}`).
* **Axes / Datasets / Models:** Non-empirical architecture schematic (`Base TimeVAE`).
* **Text & Caption Claims:**
  * *Caption:* "Block diagram of components in Base TimeVAE."
  * *Prose (§3.3, L171–175):* Input $X$ of shape $(N, T, D)$ passes through a series of 1D convolutional layers with ReLU activation, is flattened, and passes through *"a fully-connected (dense) linear layer"* of $2m$ neurons to parameterize an $m$-dimensional multivariate Gaussian; sampled $z$ passes through a Dense layer, Reshape into 3D, a series of transposed Conv1D layers with ReLU, and a time-distributed Dense layer yielding $\hat{X}$ of shape $(N, T, D)$.
* **Plot-Read Observations:**
  * Header title inside graphic reads **`Time-VAE (Base)`** (hyphenated, vs. unhyphenated `TimeVAE` in prose).
  * **Prose-vs-Diagram Discrepancy in Encoder:** The `Encoder (Base)` box explicitly depicts `X → Conv1D → ... → Conv1D → Flatten → Dense → [splits into TWO parallel Dense boxes outputting μ and σ] → N(μ, σ²) (multi-variate Gaussian) → Z (sample)`. Thus the diagram contains an **intermediate shared `Dense` layer** between `Flatten` and the two separate `Dense` parameter heads for $\mu$ and $\sigma$, whereas Section 3.3 prose describes only a single $2m$-neuron dense layer directly after `Flatten`.
  * `Decoder (Base)` box shows `Z → Dense → Reshape → Conv1DTransp. → ... → Conv1DTransp. → Time-Dist Dense → X̂`, matching the prose.
  * No layer counts, filter widths, kernel sizes, strides, or activation functions are annotated on the diagram.
* **Scientific Claim:** Illustrates the convolutional-plus-dense encoder/decoder structure of Base TimeVAE requiring no domain-specific time-series priors.

---

### TimeVAE Figure 2: Block Diagram of Components in Interpretable TimeVAE (`images/VAE-VAE_Interpretable2.png`)
* **PDF Location:** Section 3.4, p. 5 (`main.tex` L182–187, `\label{fig:vae_interpretable_block_diagram}`).
* **Axes / Datasets / Models:** Non-empirical architecture schematic (`Interpretable TimeVAE`).
* **Text & Caption Claims:**
  * *Caption:* "Block diagram of components in Interpretable TimeVAE."
  * *Prose (§3.4, L180, L215–217):* Shares the identical `Encoder (Base)` as Base TimeVAE; decoder runs parallel `Trend Block`, $S$ `Seasonal Blocks`, and an optional residual `Decoder (Base)` branch (each individually toggleable), summing their outputs element-wise to produce $\hat{X}$.
* **Plot-Read Observations:**
  * Header reads **`Time-VAE (Interpretable)`**.
  * Left half: `X → Encoder (Base) → [μ, σ] → N(μ, σ²) → Z (sample)`.
  * Right half (`Decoder (Interpretable)`): `Z` fans out via solid arrows to green blocks `Trend Block`, `Seasonal Block 1`, `Seasonal Block 2`, `⋮`, `Seasonal Block s` (lowercase `s` vs. uppercase `S` in prose), and via a **dotted arrow** to blue `Decoder (Base)`. Solid outputs merge and enter a `+` circle together with the dotted output of `Decoder (Base)` to emit `X̂`.
  * **Scope Note:** Despite prominent placement in Section 3.4, no empirical experiment in the paper evaluates this Interpretable TimeVAE decoder (confirmed in §6 Conclusions, L383–385).
* **Scientific Claim:** Illustrates how additive domain-specific temporal decomposition blocks and an optional convolutional residual decoder compose inside the VAE decoder.

---

### TimeVAE Figure 3: Trend and Seasonality Blocks in Interpretable TimeVAE (`images/VAE-Trend_and_Seasonality.png`)
* **PDF Location:** Section 3.4, p. 5 (`main.tex` L191–196, `\label{fig:vae_interpretable_trend_and_seasonality}`).
* **Axes / Datasets / Models:** Non-empirical architecture schematic (`Trend Block` and `j-th Seasonality Block`).
* **Text & Caption Claims:**
  * *Caption:* "Trend and Seasonality Blocks in Interpretable TimeVAE."
  * *Prose (§3.4, L199–213):* Latent vector $z$ estimates polynomial trend coefficients $\theta_{tr} \in \mathbb{R}^{N \times D \times P}$, multiplied by polynomial basis matrix $R \in \mathbb{R}^{P \times T}$ and transposed across axes 1 and 2 to produce $V_{tr} \in \mathbb{R}^{N \times T \times D}$. Each seasonality block $j$ maps $z$ to $\theta_{sn}^j \in \mathbb{R}^{N \times D \times m}$ and gathers along season index array $K$ (`tf.gather`) to produce $V_{sn}^j \in \mathbb{R}^{N \times T \times D}$.
* **Plot-Read Observations:**
  * Left panel (`Trend Block`): `Z → Dense → Dense → Reshape → θ_tr`; separate fixed input `Poly. Space → R`; both enter `Matrix Mult. → Transpose → V_tr`.
  * Right panel (`j^th Seasonality Block`): `Z → Dense → Dense → Reshape → θ^j_sn`; separate fixed input `Season indices → K`; both enter `Season Array Indexing → V^j_sn`.
  * **Prose-vs-Diagram Detail:** Both blocks explicitly show **two sequential `Dense` layers** before `Reshape`, whereas Section 3.4 prose omits the number of dense layers and hidden widths inside the coefficient networks.
* **Scientific Claim:** Details the internal differentiable mapping from latent code $z$ to interpretable polynomial trend and discrete seasonal basis outputs.

---

### TimeVAE Figure 4: Multi-Dataset, Multi-Threshold 2D t-SNE Plots (`images/{TimeGAN,TimeVAE,RCGAN,TForcing}_tsne_results.png`)
* **PDF Location:** Section 4.3 / Section 5, p. 8 (`main.tex` L256–266, `\label{fig:tsne}`).
* **Subfigures (2×2 layout of 5×4 grids = 80 t-SNE subplots):**
  * Top-left: `TimeGAN_tsne_results.png` (`TimeGAN t-SNE plot`)
  * Top-right: `TimeVAE_tsne_results.png` (`TimeVAE t-SNE plot`)
  * Bottom-left: `RCGAN_tsne_results.png` (`RCGAN t-SNE plot`)
  * Bottom-right: `TForcing_tsne_results.png` (`T Forcing t-SNE plot`) — **LaTeX case mismatch:** `main.tex` L263 writes `images/Tforcing_tsne_results.png` (lowercase `f`) while the archive file is `TForcing_tsne_results.png` (capital `F`); inspection of `2111.08095v3.pdf` XObject count (`12 = 1+2+1+4×2` RGBA+SMask images) confirms all 4 grids were embedded in the compiled PDF.
* **Axes, Datasets & Models:**
  * Each of the 4 images is a 5-row × 4-column grid: rows from top to bottom are `p = 2, 5, 10, 20, 100` (% of training data); columns from left to right are `air`, `energy`, `sine`, `stockv`.
  * Axes: unlabeled 2D t-SNE coordinates (typical ranges `[-20, 20]`, except `RCGAN stockv | p=5` spanning `y ∈ [-80, 20]` due to a single blue outlier near `(30, -80)`).
  * Colors: **Red** = original data; **Blue** = synthetic data.
* **Text & Caption Claims:**
  * *Caption:* "t-SNE plots for the TimeGAN (top left), TimeVAE (top right), RCGAN (bottom left), and T-Forcing (bottom right) models for the 4 data sets under various training size percentages ($p$). Red is for original data, and blue for synthetic data. An empty t-SNE chart appears when not enough training data is present for the model to generate synthetic data."
  * *Prose (§5, L356):* TimeVAE *"consistently shows heavy overlap with original data for all datasets and training thresholds even at the 2% training threshold,"* with visible denoising on noisy datasets (`stockv`, `energy`). All methods except TimeVAE are inferior on `sine`; TimeGAN deteriorates on `air` at `p = 2, 5, 10%` and fails to generate on `stockv | p = 2%`.
* **Plot-Read Observations:**
  * **TimeVAE (top-right):** All 20 panels populated (including `stockv | p = 2`).
    * `sine` (`p = 2, 5, 10, 20, 100`): near-uniform red/blue intermingling across all 5 thresholds, matching Table 1 discriminative scores (`0.021–0.053`).
    * `air` (`p = 2..100`): broad red/blue overlap across all thresholds, though denser blue filaments concentrate along interior ridges at `p = 100`.
    * `energy` (`p = 2..100`) & `stockv` (`p = 10, 20, 100`): **pronounced manifold-thinning ("denoising") effect** — blue points collapse onto a thin, smooth 1D ribbon threading through the center of a much wider, fuzzier red cloud. This visually explains why Table 1's RNN discriminator STILL achieves **`0.498 ± 0.006`** (~99.8% accuracy!) on `energy | p = 100` despite tight center-line t-SNE overlap.
    * `stockv | p = 2`: **contradicts strong overlap claim** — red points cluster mainly in the top and bottom-left corners while blue points cluster in the center-left, with substantial separation (consistent with Table 1 discriminative score `0.300 ± 0.147`).
  * **TimeGAN (top-left):** `stockv | p = 2` is an **empty `[0, 1] × [0, 1]` frame** (matching `N/A` in Tables 1–2). On `sine`, red and blue form **completely disjoint half-spaces/clusters at every single threshold (`p = 2..100`)**, matching TimeGAN's poor sine discriminative scores (`0.192–0.437`). On `air` (`p = 10, 20, 100`) and `energy` (`p = 2..100`), blue overlaps red well at `p = 100`, with sparser coverage on `air | p = 5, 10`. On `stockv | p = 100`, blue traces a tight smooth loop inside the broader red manifold.
  * **RCGAN (bottom-left):** `stockv | p = 2` is **empty** (matching `N/A`). On `air`, `energy`, and `sine`, red and blue are largely or completely separated into disjoint clusters at nearly every threshold (`p = 2..100`). On `stockv | p = 5`, blue collapses into a ball around `(0, -5)` with an extreme isolated synthetic outlier at `~(30, -80)`.
  * **T-Forcing (bottom-right):** All 20 panels populated (including `stockv | p = 2`, where blue collapses into a horizontal bar near `y ≈ 2` completely separate from red). Across `air`, `energy`, `sine`, and `stockv`, synthetic samples collapse onto narrow 1D arcs mostly disjoint from the real clouds, consistent with discriminative scores near `0.45–0.50`.
* **Scientific Claim:** Qualitatively argues that Base TimeVAE maintains superior visual manifold overlap across all 4 datasets and remains trainable down to 2% training data where TimeGAN and RCGAN fail on `stockv`.

---
---

# Part B — KoVAE (`arXiv:2310.02619v2`, ICLR 2024)

## Summary Table of All 17 Compiled Figures (16 Numbered + 1 Unnumbered Inset) + 10 Uncompiled Assets

| Compiled Figure | PDF Page | LaTeX Location & Label | Image Asset under `29b_kovae/tex_src/figures/` | Type | Status in Compiled PDF |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **Figure 1** | p. 4 | §3/§4, `main.tex` L212–236 (`fig:arch`) | `arch.pdf` (+ `overpic` text) | Architecture schematic (posterior + Koopman prior) | Compiled |
| **Inset (Unnumbered)** | p. 5 | §4.2, `main.tex` L264–272 *(wrapfigure, no caption/label)* | `prior.pdf` (+ `overpic` text) | Conceptual schematic (nonlinear vs. linear latent prior) | Compiled |
| **Figure 2** | p. 7 | §5.1, `main.tex` L428–433 (`fig:vis_tsne_hist_ireg_50`) | `all_ireg_50_vis_tsne_hist_with_gtgan_cr.pdf` | Empirical 2D t-SNE & KDE PDFs (Irregular 50%, 4 datasets) | Compiled |
| **Figure 3** | p. 8 | §5.2, `main.tex` L437–442 (`fig:spec_cons`) | `spectrum_analysis_constrained_cr.pdf` | Empirical Koopman eigenvalue spectra (Pendulum: unconstrained vs. constrained) | Compiled |
| **Figure 4** | p. 9 | §5.2, `main.tex` L461–468 (`fig:constrained_gen_vis`) | `constrained_gen_vis_tsne_hist_rev_cr.pdf` (+ `overpic` A–D) | Empirical t-SNE (A–C) & KDE PDF (D) on Nonlinear Pendulum | Compiled |
| **Figure 5** | p. 17 | App. F, `main.tex` L622–627 (`fig:spec_reg`) | `stability.pdf` | Empirical Koopman eigenvalue spectra (4 Regular datasets) | Compiled |
| **Figure 6** | p. 18 | App. G, `main.tex` L641–646 (`fig:cal_climate_mean`) | `cal_map_mean_vals_lr.pdf` | Empirical spatial temperature maps (California region mean) | Compiled |
| **Figure 7** | p. 19 | App. G, `main.tex` L648–653 (`fig:central_climate_mean`) | `central_america_map_gen_lr.pdf` | Empirical spatial temperature maps ("Central America" / Central US mean) | Compiled |
| **Figure 8** | p. 19 | App. H (cited in G), `main.tex` L661–669 (`fig:climate_minmax`) | `climate_minmax.pdf` (+ `overpic` A–H) | Empirical spatial max/min temperature maps (both regions) | Compiled |
| **Figure 9** | p. 20 | App. H (cited in G), `main.tex` L672–677 (`fig:climate_cal_mult_examp`) | `all_cal_120.pdf` | Empirical 10-panel generated vs. ground-truth traces (California, $T=120$) | Compiled |
| **Figure 10** | p. 21 | App. H (cited in G), `main.tex` L680–685 (`fig:climate_central_multi_examp`) | `central_america_gens.pdf` | Empirical 10-panel generated vs. ground-truth traces ("Central America", $T=120$) | Compiled |
| **Figure 11** | p. 22 | App. I (cited in H), `main.tex` L716–723 (`fig:vis_tsne_hist_reg`) | `all_reg_vis_tsne_hist_with_gt_gan_cr.pdf` | Empirical 2D t-SNE & KDE PDFs (Regular, 4 datasets) | Compiled |
| **Figure 12** | p. 23 | App. I (cited in H), `main.tex` L725–732 (`fig:vis_tsne_hist_30`) | `all_ireg_30_vis_tsne_hist_with_gt_gan_cr.pdf` | Empirical 2D t-SNE & KDE PDFs (Irregular 30%, 4 datasets) | Compiled |
| **Figure 13** | p. 23 | App. I (cited in H), `main.tex` L734–741 (`fig:vis_tsne_hist_70`) | `all_ireg_70_vis_tsne_hist_with_gtgan_cr.pdf` | Empirical 2D t-SNE & KDE PDFs (Irregular 70%, 4 datasets) | Compiled |
| **Figure 14** | p. 24 | App. I/J (cited in J), `main.tex` L744–749 (`fig:alpha_beta_ab`) | `alpha_beta_stocks_sens.pdf` | Empirical 2D contour heatmap (Regular Stocks discriminative score vs. $\alpha, \beta$) | Compiled |
| **Figure 15** | p. 26 | App. K, `main.tex` L954–959 (`fig:recon_regular`) | `rec_regular_results.pdf` | Empirical 4×5 reconstruction traces (Regular, 4 datasets × 5 channels) | Compiled |
| **Figure 16** | p. 27 | App. K, `main.tex` L961–966 (`fig:recon_irregular`) | `rec_irregular_results.pdf` | Empirical 4×5 inferred traces (Irregular 50%, 4 datasets × 5 channels) | Compiled |
| *(Unused)* | — | *(none)* | `cal_climate.pdf`, `cal_map_gen.pdf`, `cal_map_mean_vals.pdf`, `cal_map_sig_gen.pdf`, `cal_map_sig_gen_lr.pdf`, `central_america_map_gen.pdf`, `climate_california_main.pdf`, `climate_weather_gen.png`, `nonlinear_pendulum_spec.pdf`, `satbility.pdf` (10 files) | High-res duplicates & draft plots | **Not compiled** |

---

## Detailed Per-Figure Extraction — KoVAE

### KoVAE Figure 1: Posterior and Koopman Prior Architecture (`figures/arch.pdf` + `overpic` annotations)
* **PDF Location:** Section 3 / Section 4, p. 4 (`main.tex` L212–236, `\label{fig:arch}`).
* **Axes / Datasets / Models:** Non-empirical architecture schematic (`KoVAE`).
* **Text & Caption Claims:**
  * *Caption:* "A) The posterior is composed of an embedding layer (NCDE), an encoder (GRU + BN), mean/variance computation and sampling (linear + repr. trick), and a decoder (GRU + linear + sigmoid). B) The prior consists of GRU, linear, a repr. trick layer, and our novel Koopman module."
  * *Prose (§4.1–4.2, L246–277):* NCDE embedding maps irregular $x_{t_1:t_N}$ to regular $\tilde{x}_{1:T}$ (omitted in regular setting); encoder GRU + BN produces $\tilde{z}_{1:T}$; two linear layers emit $\mu(\tilde{z}_t), \sigma^2(\tilde{z}_t)$ and reparameterization produces $z_{1:T}$; decoder GRU + linear + sigmoid outputs reconstructed sequence. Prior runs GRU from $\tilde{z}_0 = \vec{0}$ → $\tilde{z}_{1:T}$ → two linear heads + reparameterization → $\bar{z}_{0:T}$ → DMD least-squares Koopman operator $A$ → $z_{1:T} = A\bar{z}_{0:T-1}$.
* **Plot-Read Observations:**
  * Graphic uses color-coded icons overlaid with LaTeX `overpic` labels: purple recurrent node (`GRU`), peach bar (`BN`), pink MLP nodes (`linear`), gray bar (`re-parameterization trick`), sage-green bar (`sigmoid`), white circle with interpolated trajectory (`NCDE`), and white circle with grayscale $4 \times 4$ matrix icon (`Koopman`).
  * Top row (Panel A, posterior): `x_{t_1:t_N} → [NCDE] (embedding) → \tilde{x}_{1:T} → [GRU → BN] (encoder) → \tilde{z}_{1:T} → [2 parallel Linear → Repr. trick] (sampling) → z_{1:T} → [GRU → Linear → Sigmoid] (decoder) → output`.
  * Bottom-right row (Panel B, prior): `\tilde{z}_0 → [GRU] → \tilde{z}_{1:T} → [2 parallel Linear → Repr. trick] → \bar{z}_{0:T} → [Koopman matrix] → z_{1:T}`.
  * Matches prose accurately; layer counts, hidden sizes, and latent dimensions are not indicated in the figure.
* **Scientific Claim:** Summarizes KoVAE's unified architecture for regular and irregular time-series synthesis using a sequential GRU-plus-Koopman-operator prior.

---

### KoVAE Unnumbered Inset Figure: Nonlinear vs. Linear Sequential Prior (`figures/prior.pdf` + `overpic` annotations)
* **PDF Location:** Section 4.2, p. 5 (`main.tex` L264–272, `wrapfigure`, no `\caption`, no `\label`).
* **Axes / Datasets / Models:** Conceptual schematic (non-empirical).
* **Text & Caption Claims:**
  * *Prose (§4.2, L263–273):* Contrasts a standard sequential VAE's nonlinear sequence of conditional Gaussians $p(z_t | z_{<t})$ with KoVAE's assumption of a nonlinear coordinate transformation into a latent space whose sequential Gaussian prior follows linear dynamics ("see inset for an illustration").
* **Plot-Read Observations:**
  * Left trajectory (`nonlinear prior` in blue `overpic` label): winding, highly curved gray trajectory with arrow passing through 5 dark-to-light teal circles (Gaussian densities at consecutive steps).
  * Right trajectory (`linear prior` in magenta `overpic` label): smooth, gently curving arc with arrow passing through 4 evenly spaced dark-to-light teal circles labeled `$t_1$`, `$t_2$`, `$\vdots$`, and `$p(z_t | z_{<t})$`.
* **Scientific Claim:** Visually conveys the inductive bias of mapping complex nonlinear dynamics into a simpler linear latent prior manifold.

---

### KoVAE Figure 2: Qualitative t-SNE & PDF Evaluation — Irregular 50% Setting (`figures/all_ireg_50_vis_tsne_hist_with_gtgan_cr.pdf`)
* **PDF Location:** Section 5.1, p. 7 (`main.tex` L428–433, `\label{fig:vis_tsne_hist_ireg_50}`).
* **Subfigures (2 rows × 4 columns):** Columns = `Sines 50%`, `Stocks 50%`, `Energy 50%`, `MuJoCo 50%`. Top row = 2D t-SNE (`real` blue circles vs. `synthetic` [KoVAE] red circles); Bottom row = 1D KDE PDF (`real` solid blue, `KoVAE` dashed red, `GT-GAN` dashed gray).
* **Axes:**
  * Top row: Y-axis `t-SNE Embedding`: `Sines 50%` `[-6, 6]`, `Stocks 50%` `[-8, 8]`, **`Energy 50%` LOG SCALE `[10^-4, 10^0]`** *(see bug below)*, `MuJoCo 50%` `[-6, 6]`; X-axis `[-14, 14]` across all four.
  * Bottom row: X-axis `Data Value` (`Sines 50%` `[0.2, 1.4]`, `Stocks 50%` `[-0.4, 1.2]`, `Energy 50%` `[0.2, 0.8]`, `MuJoCo 50%` `[0.30, 0.65]`); Y-axis `Data Density Estimate` (`[0, 4]`, `[0, 5.5]`, `[0, 10]`, `[0, 14]`).
* **Text & Caption Claims:**
  * *Caption:* "We qualitatively evaluate our approach with two-dimensional `t-SNE` plots of the synthetic and real data (top row). In addition, we show the probability density functions of the real data, and for KoVAE and GT-GAN synthetic distributions (bottom row)." *(Note: caption says "dashed-black curves" in prose L435 for GT-GAN, rendered as dashed gray.)*
  * *Prose (§5.1, L435):* Strong overlap in t-SNE and matching PDF trends; candidly notes lower variability for KoVAE on `Stocks 50%` compared to real data.
* **Plot-Read Observations:**
  * **PLOT BUG — Log-Scale Y-Axis on `Energy 50%` t-SNE:** The `Energy 50%` t-SNE panel uses a **logarithmic y-axis (`10^-4` to `10^0`)** instead of a linear axis, silently discarding all embedded points with $y \le 0$ and distorting the positive half-plane into an arch! (Same bug recurs in Figs. 12 and 13, whereas Regular Fig. 11 uses linear `[-3, 3]`.)
  * `Sines 50%`: t-SNE shows near-complete red/blue mixing; KoVAE PDF closely tracks the real bimodal shoulder (`~0.55`) and peak (`~0.82`, density `~3.0`), whereas GT-GAN overshoots sharply at `~0.68` (`~3.8`) and leaks beyond `1.0` to `~1.25`.
  * `Stocks 50%`: t-SNE red forms a thinner filament inside the blue ribbon, missing the far-left (`x ≈ -15`) and far-right (`x ≈ +14`) tips; PDF real has a sharp primary mode at `~0.15` (`~4.9`) plus 3 smaller right modes (`~0.35, 0.50, 0.70`), whereas KoVAE captures the `~0.15` spike (`~5.3`) and merges the secondary modes into a single hump near `~0.55` (`~1.6`); GT-GAN misses the left spike entirely (single peak at `~0.27`, density `~3.3`).
  * `Energy 50%`: PDF real peaks near `~0.46` (`~5.5`) with left shoulder at `~0.38`; KoVAE tracks closely (peak `~5.8` at `~0.43`); GT-GAN is overly narrow and tall (`~9.1` at `~0.46`).
  * `MuJoCo 50%`: t-SNE shows thorough overlap; real PDF is narrowly bimodal around `0.47` and `0.50` (peaks `~10.0` and `~9.6`), accurately tracked by KoVAE (`~10.2`, `~10.1`), whereas GT-GAN merges into a single sharp spike (`~13.3`).
* **Scientific Claim:** Visually demonstrates that KoVAE matches empirical marginal densities and 2D t-SNE embeddings substantially closer than GT-GAN under 50% missing observations.

---

### KoVAE Figure 3: Eigenvalue Spectrum of Approximate Koopman Operator — Nonlinear Pendulum (`figures/spectrum_analysis_constrained_cr.pdf`)
* **PDF Location:** Section 5.2, p. 8 (`main.tex` L437–442, `\label{fig:spec_cons}`).
* **Subfigures (2 panels):** Left = `KoVAE` (unconstrained); Right = `Constrained KoVAE` (with $\mathcal{L}_\text{eig}$ targeting $|\lambda_p| = |\lambda_q| = 1$, latent size $\kappa = 4$).
* **Axes:** Complex plane $\operatorname{Re}(\lambda) \in [-1, 1]$ vs. $\operatorname{Im}(\lambda) \in [-1, 1]$ with gray unit circle $|\lambda| = 1$.
* **Text & Caption Claims:**
  * *Caption:* "On the left, we show the spectrum of the approximate Koopman operator without constraints during the training. On the right, we show the spectrum of the approximate Koopman operator for the model that is trained with stability constraints. We can see that, indeed, the absolute value of two eigenvalues is approximately 1."
  * *Prose (§5.2, L457):* Unconstrained KoVAE produces decaying dynamics with all eigenvalues $\ll 1$ (yellow); constrained KoVAE places two eigenvalues $|\lambda_p|, |\lambda_q| \approx 1$ (purple) and the remaining two near zero (yellow).
* **Plot-Read Observations:**
  * Left (`KoVAE`): all 4 yellow dots cluster near the origin on the real axis: 3 overlapping near `(0.0, 0.0)` and 1 near `(0.10, 0.0)`.
  * Right (`Constrained KoVAE`): 2 yellow dots overlap at `(0.0, 0.0)` and 2 purple dots lie strictly on the **positive real axis** ($\operatorname{Im}(\lambda) = 0$) at **`Re(λ) ≈ 0.91`** and **`Re(λ) ≈ 0.99`**.
  * **Physical/Spectral Observation:** Although $|\lambda_p|, |\lambda_q|$ are indeed near $1$ (specifically `~0.91` and `~0.99`), both constrained eigenvalues are **purely real** ($\operatorname{Im}(\lambda) = 0$) rather than a complex conjugate oscillatory pair $e^{\pm i\omega\Delta t}$ expected for a periodic nonlinear pendulum ($\Delta t = 0.1$, natural frequency $\omega_0 = \sqrt{9.8} \approx 3.13\text{ rad/s} \implies \omega_0\Delta t \approx 0.313\text{ rad}$, $\operatorname{Im}(\lambda) \approx \pm 0.31$). Because $\mathcal{L}_\text{eig}$ constrains only the modulus $|\lambda_j| \to 1$ without enforcing nonzero phase, the optimizer satisfied the constraint along the real axis.
* **Scientific Claim:** Shows that eigenvalue-modulus regularization $\mathcal{L}_\text{eig}$ moves two approximate Koopman eigenvalues from near zero to near the unit circle.

---

### KoVAE Figure 4: Physics-Constrained Generation on Nonlinear Pendulum (`figures/constrained_gen_vis_tsne_hist_rev_cr.pdf` + `overpic` A–D)
* **PDF Location:** Section 5.2, p. 9 (`main.tex` L461–468, `\label{fig:constrained_gen_vis}`).
* **Subfigures (4 panels):** (A) t-SNE `KoVAE, α=0` (gray) vs. `real` (blue); (B) t-SNE `KoVAE` (green) vs. `real` (blue); (C) t-SNE `constrained KoVAE` (red) vs. `real` (blue); (D) KDE PDF of all four.
* **Axes:** Panels A–C: `t-SNE Embedding` `[-10, 10]` × `[-12, 12]`. Panel D: `Data Value` `[0.0, 1.0]` vs. `Data Density Estimate` `[0.00, 2.30]`.
* **Text & Caption Claims:**
  * *Caption:* "The `t-SNE` plots of KoVAE with $\alpha=0$ (A), KoVAE (B), and constrained KoVAE (C), and their probability density functions (D) are compared to the true nonlinear pendulum data."
  * *Prose (§5.2, L459):* Constrained KoVAE (red) matches both the t-SNE distribution and PDF of the true nonlinear pendulum far better than unconstrained KoVAE (green) and $\alpha = 0$ (gray).
* **Plot-Read Observations:**
  * Panel A (`α=0`, gray): real forms a crisp wavy 1D contour loop; synthetic gray points disperse heavily across the interior hole of the loop, failing to follow the 1D manifold.
  * Panel B (`KoVAE`, green): follows roughly half of the loop perimeter (right/bottom) while still scattering a large diffuse cloud across the left interior.
  * Panel C (`constrained KoVAE`, red): closely hugs almost the entire perimeter of the wavy blue 1D manifold, with only minor interior spillover near `x ≈ 0, y ∈ [0, 8]` and slight miss on the straight inner vertical branch.
  * Panel D (PDF): Real (solid blue) is symmetric bimodal with peaks at `~0.38` and `~0.62` (height `~1.72`) and a central dip at `0.50` (`~1.38`). Both `α=0` (gray) and unconstrained `KoVAE` (green) collapse the central dip into a tall central peak (`~2.15` and `~2.00`), whereas `constrained KoVAE` (red) recovers the double-peaked U-dip (`~1.65` at `~0.30` and `~0.68`, dip `~1.30` at `0.50`).
  * **Undisclosed Scaling Observation:** Panel D's x-axis spans `[0.0, 1.0]`, proving the noisy pendulum trajectories ($\theta^j(0) \sim \mathcal{U}(0.5, 2.7)$ rad) were MinMax-scaled to `[0, 1]`, a preprocessing step omitted from §5.2 prose.
* **Scientific Claim:** Demonstrates qualitatively that imposing stability constraints on the Koopman prior improves manifold and density fidelity on noisy nonlinear dynamical trajectories.

---

### KoVAE Figure 5: Eigenvalue Spectra for Regular Benchmarks (`figures/stability.pdf`)
* **PDF Location:** Appendix F, p. 17 (`main.tex` L622–627, `\label{fig:spec_reg}`).
* **Subfigures (4 panels):** `Sines`, `Stocks`, `Energy`, `MuJoCo` (regular setting).
* **Axes:** Complex plane $\operatorname{Re}(\lambda)$ vs. $\operatorname{Im}(\lambda) \in [-1, 1]$ with gray unit circle; x-axis `[-1, 1]` for `Sines`, `Stocks`, `MuJoCo`, expanded to **`[-1, 2]`** for `Energy`. Green dots = $|\lambda_i| \le 1$; red dot = $|\lambda_i| > 1$.
* **Text & Caption Claims:**
  * *Caption:* "The spectral distribution of the approximate Koopman operator of the prior for each dataset in the regular setting."
  * *Prose (App. F, L620):* `Sines`, `Stocks`, and `MuJoCo` are stable (all eigenvalues inside unit circle), whereas `Energy` exhibits unstable dynamics with largest eigenvalue $\gg 1$, motivating future spectral regularization.
* **Plot-Read Observations:**
  * `Sines`: dense cluster of green eigenvalues around `(0, 0)` (radius `~0.12`) plus 2 real green eigenvalues at `~0.47` and `~0.91`.
  * `Stocks`: cluster around `(0, 0)` plus 2 real green eigenvalues at `~0.23` and `~0.90`.
  * `Energy`: cluster around `(0, 0)` plus 1 real green eigenvalue at `~0.45` and **1 unstable red real eigenvalue at `Re(λ) ≈ 1.82, Im(λ) = 0`**.
  * `MuJoCo`: cluster around `(0, 0)` plus 2 real green eigenvalues at `~0.19` and `~0.72`.
  * Across all 4 datasets, every non-near-zero eigenvalue is purely real ($\operatorname{Im}(\lambda) \approx 0$).
* **Scientific Claim:** Illustrates Koopman spectral diagnostics on trained KoVAE models, linking `Energy`'s weaker discriminative performance to an unstable outlier eigenvalue (`~1.82`).

---

### KoVAE Figure 6: Temporally-Averaged Temperature Map — California Region (`figures/cal_map_mean_vals_lr.pdf`)
* **PDF Location:** Appendix G, p. 18 (`main.tex` L641–646, `\label{fig:cal_climate_mean}`).
* **Subfigures (3 panels):** Left = geographic map with blue triangles (`Monitoring stations`) and pink circles (`Points of interest`); Middle = ground-truth temporal mean temperature (`ERA5`, 4 months, $T=120$); Right = KoVAE conditional generated temporal mean.
* **Axes / Units:** No latitude/longitude ticks and **no temperature colorbar/scale**.
* **Text & Caption Claims:**
  * *Caption:* "Comparison of the temporally-averaged temperature distribution of the generated signals and ground truth data in California region. left: California region map. middle: ground truth average. right: generated average."
  * *Prose (App. G, L637):* $80 \times 80$ grid (6,400 samples), 80%/20% train/test split; broad spatial pattern aligns well, though fine-scale spatial details are lacking due to absence of spatial constraints.
* **Plot-Read Observations:**
  * Geographic footprint spans **Southern California, Southern Nevada, Arizona, New Mexico, Baja California, and Sonora (NW Mexico)** including the Gulf of California (ocean areas masked in solid light blue — ocean masking is not mentioned in App. G text).
  * Middle (ground truth) resolves sharp topographic features (Sierra Nevada / San Joaquin Valley thermal contrast, Rocky Mountain cold purple pockets in northeast, warm yellow Colorado River/Sonoran corridor).
  * Right (KoVAE generated) reproduces the broad NW–SE warm-to-cool macro-gradient and cold NE pocket, but heavily **blurs/over-smooths** mountainous and valley fine-scale structure (matching the authors' caveat).
  * Missing colorbar prevents reading absolute temperature errors in K or °C.
* **Scientific Claim:** Qualitatively shows coordinate-conditioned KoVAE recovers large-scale spatial temperature means over a complex coastal/mountainous region.

---

### KoVAE Figure 7: Temporally-Averaged Temperature Map — "Central America" Region (`figures/central_america_map_gen_lr.pdf`)
* **PDF Location:** Appendix G, p. 19 (`main.tex` L648–653, `\label{fig:central_climate_mean}`).
* **Subfigures (3 panels):** Left = geographic map (`Monitoring stations` / `Points of interest`); Middle = ground-truth temporal mean; Right = KoVAE generated temporal mean.
* **Axes / Units:** No coordinates and **no temperature colorbar/scale**.
* **Text & Caption Claims:**
  * *Caption:* "Comparison of the temporally-averaged temperature distribution between the generations and ground truth in Central America region. left: Central America region map. middle: ground truth average. right: generated average."
  * *Prose (App. G, L637):* Calls the two studied areas *"two representative regions in the United States: California and Central America areas."*
* **Plot-Read Observations:**
  * **GEOGRAPHIC MISNOMER:** The map in the left panel clearly shows the **Central United States (Midwest & Mississippi River Valley)** — Lake Michigan, Wisconsin, Minnesota, Iowa, Nebraska, Kansas, Missouri, Illinois, Arkansas, Mississippi, Alabama, and the Gulf Coast — **NOT Central America** (Guatemala through Panama).
  * Ground truth (middle) shows a smooth north-to-south latitudinal warming gradient (dark purple north to bright yellow south) with mild mesoscale cloud/elevation mottling; KoVAE generated (right) matches the north–south gradient closely while smoothing out fine mottling. Notice faint horizontal/vertical grid-seam artifacts visible near the bottom-left and right edge of the heatmaps.
* **Scientific Claim:** Qualitatively shows coordinate-conditioned KoVAE accurately captures the smoother latitudinal temperature mean field over the Central US domain.

---

### KoVAE Figure 8: Spatial Maximum and Minimum Temperature Maps — Both Regions (`figures/climate_minmax.pdf` + `overpic` A–H)
* **PDF Location:** Appendix H, p. 19 (cited in Appendix G, L637; `main.tex` L661–669, `\label{fig:climate_minmax}`).
* **Subfigures (2 rows × 4 columns, labeled A–H via `overpic`):**
  * Left 2×2 block (Maximum over time): (A) California GT max, (B) California Generated max, (C) "Central America" GT max, (D) "Central America" Generated max.
  * Right 2×2 block (Minimum over time): (E) California GT min, (F) California Generated min, (G) "Central America" GT min, (H) "Central America" Generated min.
* **Axes / Units:** Unlabeled coordinates and **no colorbar/units**.
* **Text & Caption Claims:**
  * *Caption & Prose (App. G L637):* Generation and ground truth match well on temporal maximum and minimum temperature maps across both regions, lacking fine-scale spatial detail.
* **Plot-Read Observations:**
  * California max (A vs. B) and min (E vs. F): KoVAE captures the coastal-to-desert heat belt and NE cold zone, but completely blurs the crisp Central Valley / Sierra Nevada ridge visible in GT panels A and E.
  * Central US max (C vs. D) and min (G vs. H): Notice in panel D (Generated max), the bright yellow hot zone in the southwest corner is noticeably larger and warmer-colored than in GT panel C, and the dark purple cold pocket in the northeast corner (C) shifts/diffuses differently in D; panels G vs. H align better along the N–S minimum-temperature gradient.
* **Scientific Claim:** Qualitatively extends spatial agreement from temporal means to temporal extrema (max/min) while confirming spatial over-smoothing.

---

### KoVAE Figure 9: Representative Generated Temperature Trajectories — California (`figures/all_cal_120.pdf`)
* **PDF Location:** Appendix H, p. 20 (cited in Appendix G, L637; `main.tex` L672–677, `\label{fig:climate_cal_mult_examp}`).
* **Subfigures:** 10 panels (5 rows × 2 columns), each plotting a single location's 120-step trajectory (`Ground truth` blue line, `Generated` magenta line, shaded pink uncertainty band).
* **Axes:** X-axis `0` to `120` (unlabeled; time steps over 4 months); Y-axis unlabeled numbers in **`255–310`** (consistent with 2m temperature in **Kelvin**; some panels span wide seasonal swings `260–305 K`, while two coastal/oceanic panels [row 3 right, row 4 left] span narrow `287–294 K` ranges).
* **Text & Caption Claims:**
  * *Caption & Prose (App. G L637):* *"The representative generations in the California area."* Claims KoVAE accurately captures temperature dynamics.
* **Plot-Read Observations:**
  * In all 10 panels, the magenta `Generated` line tracks **every individual synoptic weather peak and trough** of the blue `Ground truth` across all 120 steps (including exact day-by-day drops at `t ≈ 22`, `t ≈ 52`, `t ≈ 62`, `t ≈ 105`), wrapped in a narrow pink band (`±2–5 K`, narrower `±0.5–1 K` on the two maritime `287–294 K` stations).
  * **Methodological Observation:** Because the 80%/20% split is purely spatial over the **same single 4-month calendar window**, KoVAE conditioned on coordinates $s$ is performing **spatial interpolation of synchronized synoptic weather trajectories** from immediately adjacent training grid cells rather than generating novel unconditional future weather realizations!
  * **Omissions:** Y-axis unit (`Kelvin`) is omitted, and the shaded pink band's statistical definition (SD? 95% CI? min–max over how many draws?) is completely undocumented.
* **Scientific Claim:** Demonstrates that coordinate-conditioned KoVAE reconstructs accurate 120-step temperature curves at held-out locations within the 4-month California window.

---

### KoVAE Figure 10: Representative Generated Temperature Trajectories — "Central America" / Central US (`figures/central_america_gens.pdf`)
* **PDF Location:** Appendix H, p. 21 (cited in Appendix G, L637; `main.tex` L680–685, `\label{fig:climate_central_multi_examp}`).
* **Subfigures:** 10 panels (5 rows × 2 columns), `Ground truth` (blue), `Generated` (magenta), narrow pink band.
* **Axes:** X-axis `0` to `120` (unlabeled); Y-axis unlabeled numbers in **`248–300`** (Kelvin).
* **Text & Caption Claims:**
  * *Caption & Prose (App. G L637):* *"The representative generations in the Central America area."* Claims accurate capture of smoother Central US dynamics.
* **Plot-Read Observations:**
  * Even tighter visual alignment and narrower pink bands than California (Fig. 9): almost all 10 panels share an abrupt ~20 K warming transition around `t ≈ 62–65` (e.g., from `~260–270 K` up to `~285–295 K`), tracked nearly verbatim by the generated curves. Same omissions as Fig. 9 (unlabeled Kelvin axis, undefined pink band, same spatial-interpolation caveat over a single shared 4-month period).
* **Scientific Claim:** Shows coordinate-conditioned KoVAE closely reproduces 120-step temperature trajectories at held-out grid cells in the Central US region.

---

### KoVAE Figure 11: Qualitative t-SNE & PDF Evaluation — Regular Setting (`figures/all_reg_vis_tsne_hist_with_gt_gan_cr.pdf`)
* **PDF Location:** Appendix I, p. 22 (cited in Appendix H, L658; `main.tex` L716–723, `\label{fig:vis_tsne_hist_reg}`).
* **Subfigures (2 rows × 4 columns):** `Sines`, `Stocks`, `Energy`, `MuJoCo` (regular setting). Top = 2D t-SNE (`Original` blue vs. `Synthetic` red); Bottom = 1D KDE PDF (`Original` solid blue, `KoVAE (Ours)` dashed red, `GT-GAN` dashed gray).
* **Axes:**
  * Top row: **All 4 panels use linear axes** (`Sines`: `[-18, 18] × [-9, 9]`; `Stocks`: `[-19, 19] × [-10, 10]`; **`Energy`: `[-15, 15] × [-3, 3]` linear!**; `MuJoCo`: `[-17, 17] × [-8, 8]`).
  * Bottom row: `Data Value` (`[0.4, 1.4]`, `[-0.2, 1.0]`, `[0.1, 0.9]`, `[0.30, 0.65]`) vs. `Data Density Estimate` (`[0, 4]`, `[0, 5.5]`, `[0, 7]`, `[0, 14]`).
* **Text & Caption Claims:**
  * *Caption & Prose (App. H, L658):* Qualitative comparison against GT-GAN on regularly sampled data showing close overlap in t-SNE and PDF.
* **Plot-Read Observations:**
  * `Sines`: Near-perfect t-SNE overlap and almost exact PDF match (KoVAE slightly overshoots `~0.83` peak `~3.0` vs. `~2.8`); GT-GAN shifts left with tall sharp spike `~3.8` at `~0.70` and tail past `1.0`.
  * `Stocks`: Good t-SNE overlap along the folded ribbon (slightly thinner red loop in upper-left lobe); PDF captures main spike at `~0.15` (`~3.6` vs. real `~5.0`, under-peaking slightly) and smooths over the three minor right modes; GT-GAN under-peaks further (`~3.0`).
  * `Energy`: Linear y-axis `[-3, 3]` shows strong central red/blue overlap with slightly narrower vertical spread for synthetic at the top/bottom tips; both KoVAE and GT-GAN PDFs align closely with real (KoVAE slightly left-shifted at peak `~6.0`, GT-GAN slightly right-shifted at `~6.2`).
  * `MuJoCo`: Strong t-SNE overlap; KoVAE recovers both sharp central PDF peaks (`~0.47, ~0.50`, heights `~11.2, ~11.1` vs. real `~10.2, ~9.9`), whereas GT-GAN merges/distorts the twin peaks (left peak `~10.1`, right peak suppressed to `~8.4`).
  * *Minor Legend Style Shift:* Uses `Original` / `Synthetic` / `KoVAE (Ours)` here (and in Figs. 12–13), whereas main-text Fig. 2 used `real` / `synthetic` / `KoVAE`.
* **Scientific Claim:** Visually confirms KoVAE's superior regular-setting distributional match over GT-GAN across all four benchmarks.

---

### KoVAE Figure 12: Qualitative t-SNE & PDF Evaluation — Irregular 30% Setting (`figures/all_ireg_30_vis_tsne_hist_with_gt_gan_cr.pdf`)
* **PDF Location:** Appendix I, p. 23 (cited in Appendix H, L658; `main.tex` L725–732, `\label{fig:vis_tsne_hist_30}`).
* **Subfigures (2 rows × 4 columns):** `Sines 30%`, `Stocks 30%`, `Energy 30%`, `MuJoCo 30%`.
* **Axes:** Top row: `Sines 30%` `[-18, 18] × [-9, 9]`; `Stocks 30%` `[-19, 19] × [-10, 10]`; **`Energy 30%` LOG SCALE `[-15, 15] × [10^-6, 10^0]`** *(bug)*; `MuJoCo 30%` `[-17, 17] × [-8, 8]`. Bottom row: `Data Value` vs. `Data Density Estimate` (`[0, 6]`, `[0, 5.5]`, `[0, 8]`, `[0, 17]`).
* **Text & Caption Claims:**
  * *Caption & Prose (App. H, L658):* Qualitative comparison against GT-GAN at 30% dropped observations.
* **Plot-Read Observations:**
  * **PLOT BUG:** `Energy 30%` t-SNE y-axis is logarithmic (`10^-6` to `10^0`), hiding all $y \le 0$ points.
  * `Sines 30%`: KoVAE PDF overlays real almost pixel-for-pixel (peak `~3.1` at `~0.83`), whereas GT-GAN collapses into a sharp tall peak (`~5.3` at `~0.68`).
  * `Stocks 30%`: t-SNE red misses the far-left tip (`x ≈ -15`) and upper-right tip (`y ≈ 9`); PDF KoVAE captures the `~0.15` peak (`~4.0` vs. real `~5.1`) but produces a prominent spurious secondary hump around `~0.55` (`~2.2` vs. real `~0.8`); GT-GAN collapses into a broad single mode peaking at `~2.5`.
  * `Energy 30%`: KoVAE slightly overshoots peak (`~6.6` vs. real `~5.6`); GT-GAN overshoots further (`~7.5`).
  * `MuJoCo 30%`: KoVAE captures the double-peak shape (`~9.0, ~11.2` vs. real `~10.3, ~10.0`), while GT-GAN spikes sharply to `~15.5`.
* **Scientific Claim:** Visually supports KoVAE's distributional fidelity over GT-GAN under 30% observation dropout.

---

### KoVAE Figure 13: Qualitative t-SNE & PDF Evaluation — Irregular 70% Setting (`figures/all_ireg_70_vis_tsne_hist_with_gtgan_cr.pdf`)
* **PDF Location:** Appendix I, p. 23 (cited in Appendix H, L658; `main.tex` L734–741, `\label{fig:vis_tsne_hist_70}`).
* **Subfigures (2 rows × 4 columns):** `Sines 70%`, `Stocks 70%`, `Energy 70%`, `MuJoCo 70%`.
* **Axes:** Top row: `Sines 70%` `[-18, 18] × [-9, 9]`; `Stocks 70%` `[-19, 19] × [-10, 10]`; **`Energy 70%` LOG SCALE `[-15, 15] × [10^-6, 10^0]`** *(bug)*; `MuJoCo 70%` `[-17, 17] × [-8, 8]`. Bottom row: `Data Value` (`[0.2, 1.2]`, `[-0.1, 1.7]`, `[0.2, 0.8]`, `[0.30, 0.65]`) vs. `Data Density Estimate` (`[0, 8]`, `[0, 5.5]`, `[0, 7.5]`, `[0, 13]`).
* **Text & Caption Claims:**
  * *Caption & Prose (App. H, L658):* Qualitative comparison against GT-GAN at 70% dropped observations.
* **Plot-Read Observations:**
  * **PLOT BUG:** `Energy 70%` t-SNE y-axis is logarithmic (`10^-6` to `10^0`), discarding all $y \le 0$ points.
  * `Sines 70%`: KoVAE matches the real bimodal shoulder and right peak closely (`~3.5` vs. `~3.0`), whereas GT-GAN severely collapses into a needle spike (`~7.4` at `~0.73`).
  * `Stocks 70%`: t-SNE overlap is noticeably tighter than at 30%/50% (matching Table 3 Stocks discriminative improvement from `0.162` at 30% to `0.101` at 70%!). On PDF, KoVAE under-peaks the `~0.15` spike (`~3.0` vs. real `~5.0`) while matching overall support `[0, 0.85]`; GT-GAN shifts right (`~3.7`) and exhibits a long spurious tail out to `~1.6`!
  * `Energy 70%`: KoVAE peaks at `~6.4` slightly left of real (`~5.6`), while GT-GAN peaks at `~7.0` slightly right of real (note: quantitatively in Table 3, GT-GAN beats KoVAE on `Energy 70%` discriminative score: `0.325` vs. `0.392`).
  * `MuJoCo 70%`: KoVAE accurately matches the twin peaks (`~10.3, ~10.3`); GT-GAN forms a single narrow peak (`~12.2`).
* **Scientific Claim:** Visually demonstrates KoVAE remains robust even when 70% of observations are dropped.

---

### KoVAE Figure 14: Hyperparameter Sensitivity Heatmap for $(\alpha, \beta)$ on Regular Stocks (`figures/alpha_beta_stocks_sens.pdf`)
* **PDF Location:** Appendix I / J, p. 24 (cited in Appendix J, L947; `main.tex` L744–749, `\label{fig:alpha_beta_ab}`).
* **Axes:** X-axis $\alpha \in [5\times 10^{-4}, 1.0]$ (log scale, 19 grid points listed in App. J Eq. L944–945); Y-axis $\beta \in [5\times 10^{-4}, 1.0]$ (log scale, same 19 grid points → $19 \times 19 = 361$ grid points); Colorbar: `Discriminative Score` from `0.01` (pale cream) to `~0.21` (dark indigo/black).
* **Plotted Dataset & Model:** Regular `Stocks`; `KoVAE`.
* **Text & Caption Claims:**
  * *Caption:* "Each point in this plot represents the discriminative score for stocks regularly sampled data set when trained with specific $\alpha$ and $\beta$ values. The star marker denotes the best discriminative score for some $\alpha = 9\mathrm{e}{-3}, \beta = 9\mathrm{e}{-4}$ values. In addition, most of the values in the figure present better performance than the second-best method."
  * *Prose (App. J, L942–947):* Grid search over 19 values per axis (`1.0` down to `0.0005` — note LaTeX typo `0.00 05` in L945); claims most grid combinations beat the second-best model.
* **Plot-Read Observations:**
  * **Strong Anisotropy ($\alpha$-dominated, $\beta$-insensitive):** Contour bands run almost **purely vertically**, demonstrating that discriminative performance depends overwhelmingly on the Koopman predictive weight **$\alpha$** and is nearly invariant to the KL weight **$\beta$** across 3+ orders of magnitude (`5e-4` to `1.0`)!
  * **Optimal Valley:** The palest cream band (`Discriminative Score ≈ 0.01–0.03`) spans $\alpha \in [5\times 10^{-3}, 3\times 10^{-2}]$ across virtually the entire $\beta$ range; the dark star marker sits at $(\alpha = 9\times 10^{-3}, \beta = 9\times 10^{-4})$ corresponding to Table 1's best score `0.009`.
  * **Degradation Regions:** For $\alpha \le 2\times 10^{-3}$, score degrades to `0.10–0.16` (peaking `~0.20` at $\alpha \approx 8\times 10^{-4}, \beta = 1.0$). For $\alpha \ge 0.2$, score degrades to `0.10–0.19` (dark purple strip at $\alpha \to 1.0$).
  * **Caption Claim vs. Table 1 Second-Best Check:** In Table 1 (`Stocks`), the actual second-best model is **`TimeVAE` (`0.036`)**, whereas `GT-GAN` is 3rd at `0.077`. Visually, the `< 0.04` cream/peach zone covers roughly ~25–30% of the log-grid area (NOT "most of the values"), whereas the `< 0.077` zone (cream + light orange + medium orange) covers roughly ~55–65% — strongly suggesting the caption's *"second-best method"* was compared against `GT-GAN` (`0.077`) rather than `TimeVAE` (`0.036`).
* **Scientific Claim:** Argues KoVAE is robust across a broad band of $(\alpha, \beta)$ hyperparameters on regular Stocks, with optimal Koopman predictive weight near $\alpha \sim 10^{-2}$.

---

### KoVAE Figure 15: Regular Reconstruction Traces (`figures/rec_regular_results.pdf`)
* **PDF Location:** Appendix K, p. 26 (`main.tex` L954–959, `\label{fig:recon_regular}`).
* **Subfigures (4 rows × 5 columns):** Rows = `sine`, `stock`, `energy`, `mujoco`; Columns = first 5 channels of each dataset (1 representative sequence per dataset). Solid line = original; dashed line = KoVAE reconstruction.
* **Axes:** All tick labels omitted (x = time, y = feature value).
* **Text & Caption Claims:**
  * *Caption:* "We plot the original signals (solid lines) vs. reconstructed signals (dashed lines) for Sine, Stock, Energy, and Mujoco in the regular setting. Overall, our model matches the data well."
* **Plot-Read Observations:**
  * `sine` (row 1): All 5 channels show smooth monotonic/curved quarter-wave segments closely tracked by dashed reconstructions (slight constant vertical offset on cols 4–5 and slight slope error on col 1).
  * `stock` (row 2): All 5 channels display nearly identical downward price trajectories (consistent with collinear Open/High/Low/Close/Adj Close channels); dashed curves capture the smooth downward macro-trend while smoothing away the initial sharp drop and daily fluctuations.
  * `energy` (row 3): Dashed curves track sharp spikes (cols 1, 2, 4) and gradual decays (cols 3, 5) accurately, with slight downward bias on col 5.
  * `mujoco` (row 4): Good match on cols 3–5, noticeable lag/undershoot on col 2, and a spurious oscillation/spike near the right end of col 1.
* **Scientific Claim:** Qualitatively verifies that KoVAE's autoencoder reconstructs multi-channel trajectories across all four regular benchmarks.

---

### KoVAE Figure 16: Irregular 50% Inferred Reconstruction Traces (`figures/rec_irregular_results.pdf`)
* **PDF Location:** Appendix K, p. 27 (`main.tex` L961–966, `\label{fig:recon_irregular}`).
* **Subfigures (4 rows × 5 columns):** Rows = `sine`, `stock`, `energy`, `mujoco` under 50% dropped observations; Columns = first 5 channels. Solid line = original; dashed line = inferred reconstruction.
* **Axes:** All tick labels omitted (x = time, y = feature value).
* **Text & Caption Claims:**
  * *Caption:* "We plot the original signals (solid lines) vs. inferred signals (dashed lines) for Sine, Stock, Energy, and Mujoco in the irregular 50% case. Overall, our model recovers the data well, except for stock, where the output signal represents the average."
* **Plot-Read Observations:**
  * `sine` (row 1) and `mujoco` (row 4): Dashed inferred curves closely match the smooth ground-truth trajectories across all 5 channels despite 50% missingness.
  * `energy` (row 3): Tracks broad plateaus and steps (cols 3–5) well while smoothing high-frequency square-wave transitions (cols 1–2).
  * `stock` (row 2): **Complete collapse to a near-flat horizontal mean line** across all 5 collinear channels, missing every peak, trough, and the steep end-of-window rally (candidly acknowledged in the caption).
* **Scientific Claim:** Demonstrates NCDE-equipped KoVAE can infer missing observations on smooth/structured dynamics (`sine`, `energy`, `mujoco`) while reverting toward a mean estimate on aperiodic random-walk `stock` trajectories.
