# Figures Inventory — Paper #18: Time Weaver (`arXiv:2403.02682v3`)

**Source:** Local arXiv `2403.02682v3.pdf` (28 pages) and `tex_src/` (18 graphic files included across 17 compiled figures; 172 additional uncompiled/ignored graphic assets exist in `tex_src/`, including an extracted PowerPoint archive under `figures/ppt/`, draft qualitative plots under `figures/qualitative/`, unused user electricity plots, and ICML template files).  
**Epistemic boundary:** All captions, text claims, and plot-read observations were extracted strictly from local paper files (`2403.02682v3.pdf`, `tex_src/*.tex`, and the included PDF/PNG figure files). Every compiled figure was visually inspected directly via `read_file`. No external repository or web resource was consulted.

---

## Summary Table of All 17 Compiled Figures (18 Graphic Files)

| Compiled Figure | Graphic File(s) (`tex_src/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `figures/motivation.pdf` | p. 1 | `fig:motivation` | Motivational schematic (metadata-conditioned Air Quality synthesis) | Compiled |
| **Figure 2** | `figures/advantages_updated.pdf` | p. 2 | `fig:motivation_metrics` | Empirical horizontal bar chart (`Δ J-FTSD (%)`, `Δ TSTR (%)` vs. GANs) | Compiled |
| **Figure 3** | `figures/arch.pdf` | p. 4 | `fig:arch` | Architecture schematic (Time Weaver diffusion + metadata tokenizers/attention) | Compiled |
| **Figure 4** | `figures/metrics.png` | p. 6 | `fig:metric_comparison` | Empirical sensitivity curves (4 perturbations on Air Quality across 4 FD metrics) | Compiled |
| **Figure 5** | `figures/experiments.pdf` *(page 1 of 5)* | p. 8 | `fig:qual_synth` | Qualitative waveforms + aggregated density histograms (4 datasets: TW vs. GAN) | Compiled |
| **Figure 6** | `figures/cliplike.pdf` | p. 15 | `fig:cliplike` *(broken pre-caption)*, `fig:jftsd_training_fig` | Architecture schematic (CLIP-inspired contrastive training for J-FTSD) | Compiled |
| **Figure 7** | `figures/csdi.pdf` | p. 16 | `fig:csdi` | Architecture schematic (`Time Weaver-CSDI` denoiser modifications in red) | Compiled |
| **Figure 8** | `figures/sssd.pdf` | p. 18 | `fig:sssd` | Architecture schematic (`Time Weaver-SSSD` denoiser modifications in red) | Compiled |
| **Figure 9** | `figures/timegan.pdf` | p. 20 | `fig:timegan` | Qualitative failure traces (TTS-GAN & TimeGAN at epochs 100, 1000, 10000) | Compiled |
| **Figure 10** | `appendix_results/figures/jftsd_training.pdf` | p. 23 | `fig:jftsd_training` | Empirical learning curve (J-FTSD vs. Epochs on Air Quality: TW vs. WaveGAN) | Compiled |
| **Figure 11** | `appendix_results/figures/causality_orig-cropped.pdf` | p. 24 | `fig:causality` | Qualitative rainfall-to-PM2.5 response traces (Air Quality, 2 rows) | Compiled |
| **Figure 12** | `appendix_results/figures/tsne_cropped.pdf` | p. 25 | `fig:tsne` | Empirical t-SNE scatter plots of $\phi_{\text{time}}$ embeddings (ECG & Air Quality) | Compiled |
| **Figure 13** | `appendix_results/figures/qualitative_user_77_year_2014.pdf`, `appendix_results/figures/legends.pdf` | p. 25 | *(none)* | Qualitative monthly Electricity traces (`month = 01..12`, user 77, year 2014) | Compiled |
| **Figure 14** | `appendix_results/figures/traffic_qualitative.png` | p. 26 | `fig:traffic_qualitative` | Qualitative 3×3 grid of `Time Weaver-CSDI` Traffic test samples | Compiled |
| **Figure 15** | `appendix_results/figures/air_quality_qualitative.png` | p. 26 | `fig:air_quality_qualitative` | Qualitative 6×5 grid of `Time Weaver-CSDI` Air Quality test samples | Compiled |
| **Figure 16** | `appendix_results/figures/ecg_real.png` | p. 27 | `fig:ecg_real_qualitative` | Qualitative 8×2 grid of real PTB-XL ECG test samples (2 samples × 8 leads) | Compiled |
| **Figure 17** | `appendix_results/figures/ecg_generated.png` | p. 28 | `fig:ecg_generated_qualitative` | Qualitative 8×2 grid of generated ECG samples (2 samples × 8 leads) | Compiled |

*(Uncompiled / Ignored Graphic Assets in `tex_src/`: `00README.json` ignores `figures/advantages.pdf`, `figures/metrics.pdf`, `figures/fid_scores/label_flipping.pdf`, `figures/two_row_distribution.pdf`, `figures/two_row_qual.pdf`, `figures/tsne-combine-for-all.pdf`, `figures_latex/Fig4.pdf`, `figures/qualitative/*`, `appendix_results/figures/qualitative_user_{96,120,190,256}_year_*.pdf`, `appendix_results/figures/traffic_qualitative.pdf`, and an unzipped PowerPoint deck under `figures/ppt/media/image1..95.png`; `figures/TSTR_percentage.png`, `figures/arch.png`, `figures/csdi.png`, `figures/sssd.png`, `figures/experiments.png`, `figures/motivation.png`, `figures/cliplike.png`, `figures/timegan.png`, `figures/advantages.png` are unreferenced PNG counterparts. Also note `figures/experiments.pdf` contains 5 pages internally; only page 1 is compiled into Figure 5, while pages 2–5 are draft versions of Figures 15, 14, 16, and 17.)*

---

## Figure 1: Motivational Overview (`figures/motivation.pdf`)

* **PDF Location:** Section 1, p. 1 (`figures_latex/motivation.tex`, `\label{fig:motivation}`).
* **Text & Caption Claims:**
  * Caption: *TIME WEAVER generates realistic metadata-specific time series. Consider generating the air quality index of a particular location (`XYZ`) given the expected precipitation (green) for a specific month (`May`). TIME WEAVER uses these metadata features to generate samples (red) that closely match reality (blue).*
  * Section 1 (p. 2): Introduces Time Weaver as a diffusion model that conditions multivariate time series synthesis on heterogeneous categorical, continuous, and time-varying metadata.
* **Plot-Read Observations (`read_file`):**
  * Purely conceptual schematic with no numeric axes, ticks, or dataset units.
  * Left side shows two yellow-outlined `Metadata` boxes: top box has a green continuous time-varying curve labeled `Precipitation`, bottom box lists static categorical values `Location: XYZ`, `Month: May`.
  * Yellow arrows enter a black-outlined `Time Weaver` box; a black output arrow points to a stylized `Air Quality Index` plot containing two smooth curves: `Real` (blue) and `Time Weaver` (red) closely tracking a single initial peak and subsequent decay.

---

## Figure 2: Headline Percentage Improvements Over GANs (`figures/advantages_updated.pdf`)

* **PDF Location:** Section 1 / Section 2 top right, p. 2 (`figures_latex/motivation_metrics.tex`, `\label{fig:motivation_metrics}`).
* **Text & Caption Claims:**
  * Caption: Shows the percentage improvement of Time Weaver over state-of-the-art GAN models on four diverse datasets on J-FTSD (lower is better) and TSTR (higher is better).
  * Abstract (p. 1): Claims Time Weaver outperforms GANs *"by up to 30% in downstream classification tasks"* (matching ECG `Δ TSTR = 30.7%`).
* **Plot-Read Observations (`read_file`):**
  * Two side-by-side horizontal bar panels sharing Y-axis `Dataset` (top to bottom): `Traffic`, `Air Quality`, `Electricity`, `ECG`.
  * Left panel: orange bars, X-axis `Δ J-FTSD (%)` (`0, 50, 100`). Right panel: green bars, X-axis `Δ TSTR (%)` (`0, 10, 20, 30`).
  * Exact printed bar values compared against verbatim Table 2 means:

| Dataset | Printed `Δ J-FTSD (%)` | Exact Formula `(Best GAN − Best TW) / Best GAN` (Table 2) | Printed `Δ TSTR (%)` | Exact Formula `(Best TW − Best GAN) / Best GAN` (Table 2) |
| :--- | :---: | :---: | :---: | :---: |
| `Traffic` | **97.9%** | `(17.70 − 0.36) / 17.70 = 97.966%` (`Pulse2Pulse` vs. `TW-SSSD`) | **22.2%** | `(0.66 − 0.54) / 0.54 = 22.222%` (`WaveGAN` vs. `TW-CSDI`) |
| `Air Quality` | **84.5%** | `(14.25 − 2.2) / 14.25 = 84.561%` (`WaveGAN` vs. `TW-CSDI`) | **26.2%** | `(0.77 − 0.61) / 0.61 = 26.230%` (`WaveGAN` vs. `TW-CSDI`) |
| `Electricity` | **78.5%** | `(2.8 − 0.6) / 2.8 = 78.571%` (`Pulse2Pulse` vs. `TW-CSDI`) | **9.85%** | `(0.78 − 0.71) / 0.71 = 9.859%` (`Pulse2Pulse` vs. `TW-CSDI`) |
| `ECG` | **43.1%** | `(9.55 − 5.43) / 9.55 = 43.141%` (`WaveGAN` vs. `TW-SSSD`) | **30.7%** | `(0.85 − 0.65) / 0.65 = 30.769%` (`WaveGAN` vs. `TW-SSSD`) |

  * **Discrepancy / Nuance Flags:**
    1. All 8 displayed numbers are **truncated** rather than rounded to 3 significant digits (e.g., `97.966% → 97.9%`, `30.769% → 30.7%`).
    2. On `Traffic`, the two panels mix different Time Weaver backbones and different GAN baselines (`TW-SSSD` vs. `Pulse2Pulse` for `Δ J-FTSD`; `TW-CSDI` vs. `WaveGAN` for `Δ TSTR`).

---

## Figure 3: Time Weaver Architecture Overview (`figures/arch.pdf`)

* **PDF Location:** Section 3 / Section 4, p. 4 (`figures_latex/arch.tex`, `\label{fig:arch}`).
* **Text & Caption Claims:**
  * Caption: Depicts forward diffusion $q(x_t \mid x_{t-1})$ from clean $x_0$ to noisy $x_T$ and reverse denoising via $\theta_{\text{denoiser}}$ conditioned on metadata embedding $z = \theta_{\text{condn}}(\theta_{\text{token}}^{\text{cat}}(c_{\text{cat}}) \oplus \theta_{\text{token}}^{\text{cont}}(c_{\text{cont}}))$.
  * Caption contains a technical misstatement repeated from Section 2: *"The denoiser, $\theta_{\text{denoiser}}$, is trained to estimate the amount of noise added to obtain $x_t$ from $x_{t-1}$"* (standard DDPM estimates total noise added to $x_0$ to obtain $x_t$).
* **Plot-Read Observations (`read_file`):**
  * Non-empirical diagram. Left-to-right top row shows blue sine wave $x_0$ progressively corrupted through $x_{t-1}$, $x_t$ (labeled $q(x_t \mid x_{t-1})$), to Gaussian noise $x_T$.
  * Right-to-left metadata branch: blue dashed `Metadata` box splits into `Categorical` (piecewise step green trace) and `Continuous` (piecewise continuous green trace) → yellow dashed `Tokenizers` box containing $\theta_{\text{token}}^{\text{cat}}$ (producing $z_{\text{cat}}$) and $\theta_{\text{token}}^{\text{cont}}$ (producing $z_{\text{cont}}$) → `Concat` ($\oplus$) → green `Q K V` self-attention block $\theta_{\text{condn}}$ → embedding $z$ injected into every reverse denoising step including the salmon-colored $\theta_{\text{denoiser}}$ block between $x_t$ and $x_{t-1}$.

---

## Figure 4: Metric Sensitivity Under Synthetic Perturbations (`figures/metrics.png`)

* **PDF Location:** Section 5, p. 6 (`figures_latex/metric_comparison.tex`, `\label{fig:metric_comparison}`).
* **Text & Caption Claims:**
  * Caption & Section 6 (p. 7): Compares four FD-based metrics on the **Air Quality** dataset under four synthetic perturbations: (1) `Gaussian Perturbation` (noise variance), (2) `Time Warping` (scaling/warping factor), (3) `Imputation` (local-mean imputation percentage), and (4) `Label Flipping` (metadata label-flipping probability).
  * Claims `J-FTSD Score (Ours)` (solid red) exhibits the highest sensitivity across all perturbations and is the only metric that increases under label flipping, while `FTSD Score` (blue dashed), `Context-FID Score` (pink dash-dot), and `J-FTSD Score (Intra-Modal)` (green dotted) remain flat or show lower sensitivity.
* **Plot-Read Observations (`read_file`):**
  * 1×4 line plots sharing Y-axis label `Frechet Distance` (independent Y ranges per panel):
    1. **`Gaussian Perturbation`** (X: `Noise Variances` `0.0` to `0.5`, step `0.1`; Y: `0.00` to `~0.16`):
       * `J-FTSD Score (Ours)` (red): `0.0→0.000`, `0.1→~0.048`, **`0.2→~0.044` (dip)**, `0.3→~0.067`, `0.4→~0.160`, **`0.5→~0.149` (dip)**.
       * `FTSD Score` (blue dashed): `0.0→0.000`, `0.1→~0.024`, `0.2→~0.022`, `0.3→~0.032`, `0.4→~0.072`, `0.5→~0.068` (roughly half the J-FTSD curve with identical non-monotonic dips).
       * `Context-FID Score` (pink) and `J-FTSD (Intra-Modal)` (green): visually indistinguishable from `0.000` across all variances (`≤ 0.003`).
    2. **`Time Warping`** (X: `Warping Factor` `-0.5` to `0.5`, step `0.1`; Y: `0.00` to `~0.09`):
       * `J-FTSD Score (Ours)` (red): `0.0→0.000`, but **strongly non-monotonic / jagged on both sides**: `-0.5→~0.049`, `-0.4→~0.080`, `-0.3→~0.056`, `-0.2→~0.061`, **`-0.1→~0.088` (global peak at smallest negative warp!)**, `0.1→~0.030`, `0.2→~0.075`, `0.3→~0.046`, `0.4→~0.067`, `0.5→~0.063`.
       * `FTSD Score` (blue dashed): follows the exact same non-monotonic oscillation at ~half amplitude (`~0.025–0.046`).
       * `Context-FID Score` (pink): small monotonic ramp on negative side (`~0.007` at `-0.5` down to `~0.001` at `+0.5`).
       * `J-FTSD (Intra-Modal)` (green): flat at `~0.000`.
    3. **`Imputation`** (X: `Imputation Percentage` `0.0` to `0.5`, step `0.1`; Y: `0.00` to `~0.21`):
       * `J-FTSD Score (Ours)` (red): `0.0→0.000`, `0.1→~0.123`, **`0.2→~0.045` (sharp 63% drop!)**, `0.3→~0.135`, `0.4→~0.180`, `0.5→~0.210`.
       * `FTSD Score` (blue dashed): mirrors the dip (`0.1→~0.062`, `0.2→~0.023`, rising to `~0.106` at `0.5`).
       * `Context-FID` & `J-FTSD (Intra-Modal)`: flat near `0.000`.
    4. **`Label Flipping`** (X: `Label Flipping Probability` `0.0` to `0.5`, step `0.1`; Y: `0.00` to `~0.05`):
       * `J-FTSD Score (Ours)` (red): strictly monotonically increasing: `0.0→0.000`, `0.1→~0.004`, `0.2→~0.013`, `0.3→~0.023`, `0.4→~0.035`, `0.5→~0.048`.
       * All three other metrics (`FTSD`, `Context-FID`, `J-FTSD Intra-Modal`): completely flat at `~0.000`.
  * **Critical Scale & Non-Monotonicity Flags:**
    1. **50×–400× scale gap vs. Table 2:** On Air Quality, Figure 4 J-FTSD spans `0.00–0.21` (with 50% label flipping reaching only `~0.048`), whereas Table 2 Air Quality J-FTSD ranges from `2.2` (`Time Weaver-CSDI`) to `22.07` (`Pulse2Pulse`). No normalization or scaling explanation is provided for this difference.
    2. **Non-monotonicity** appears in 3 of 4 panels (`Gaussian Perturbation`, `Time Warping`, `Imputation`) for both J-FTSD and FTSD, unexplained in prose.

---

## Figure 5: Main-Body Qualitative Samples & Value Histograms (`figures/experiments.pdf`, p. 1)

* **PDF Location:** Section 6, p. 8 (`figures_latex/timeseries_qualitative.tex`, `\label{fig:qual_synth}`).
* **Text & Caption Claims:**
  * Caption & Section 6 (p. 9): 4×4 grid across `Air Quality`, `ECG`, `Electricity`, `Traffic` (columns). Rows 1 & 3 show the best-performing `Time Weaver` model; Rows 2 & 4 show the best-performing `GAN` model. Blue = `Real Samples For Test Metadata`; Red = `Generated Samples For Test Metadata`. Top two rows contrast generated and real time series under identical unseen test metadata; bottom two rows compare aggregated value histograms across unseen test metadata.
* **Plot-Read Observations (`read_file`):**
  * **Top 2 rows (Time-domain waveforms):**
    * **Col 1 (`Air Quality`):** X `Time` `0..95`, Y `Value` `[-1.0, 0.5]` (Row 1 TW) and `[-1.5, 0.5]` (Row 2 GAN). TW red curve closely tracks blue real curve (with subtle pink shaded band); GAN misses the peak and oscillates noisily.
    * **Col 2 (`ECG`) — MAJOR OMISSION & HORIZON TRUNCATION:**
      * **ZERO blue (real) waveform is plotted in either Row 1 (Time Weaver) or Row 2 (GAN)!** Only the red generated curve is visible, directly contradicting the caption's claim that the top two rows show both real (blue) and generated (red) time series.
      * **X-axis spans `0..250`** (only ~25% of the `L=1000` ECG horizon). Row 1 (TW) shows clean repeating PQRST complexes (peaks up to `~1.1`, baseline `~-0.1`); Row 2 (GAN) shows noisy jittery baseline with irregular spikes (`-0.25` to `0.75`).
    * **Col 3 (`Electricity`):** X `Time` `0..95`, Y `Value` `[-1, 2.2]`. Both blue and red show shaded spread bands (indicating aggregation over multiple samples sharing the displayed condition, or multiple draws). TW matches the real envelope (`-1` flat morning, rise at `t≈38` to `~2.0`); GAN collapses flat near `0.2` after `t=40`.
    * **Col 4 (`Traffic`):** X `Time` `0..95`, Y `Value` `[-1.5, 2.0]`. TW red tracks the 4-day diurnal blue pattern almost exactly (with small pink spread near `t≈75`); GAN exhibits phase-shifted and amplitude-mismatched oscillations.
  * **Bottom 2 rows (Aggregated Value Histograms + KDE overlays):**
    * **Col 1 (`Air Quality`):** X `Value` `[-2, 4.5]`, Y `Density` `[0, 1.1]`. TW matches the right-skewed spike near `-1.0` closely (slight red overshoot near `-1.0`); GAN shifts peak right toward `~-0.3` and misses the `-1.0` mode.
    * **Col 2 (`ECG`):** TW X `Value` `[-0.5, 3.0]`, Y `Density` `[0, 10]` (sharp spike at `0`, TW red peak `~10` exceeds blue peak `~6.5`); GAN X `Value` `[-6, 3]`, Y `Density` `[0, 6.5]` (wide low-density red tail down to `-5`, confirming outlier leakage).
    * **Col 3 (`Electricity`):** TW X `Value` `[-5, 15]`, Y `Density` `[0, 0.4]` (bimodal real blue around `-1.0` and `0.5`, closely matched by TW); GAN X `Value` `[-2, 12]`, Y `Density` `[0, 0.4]` (also surprisingly close bimodally in Row 4, despite poor conditional waveform in Row 2!).
    * **Col 4 (`Traffic`):** X `Value` `[-2, 2]`, Y `Density` `[0, 1.2–1.4]`. TW closely matches the sharp boundary spike at `-1.5` and trimodal bulk; GAN produces an artificial boundary spike at `+2.0` (`Density ≈ 1.4`) and misses the `-1.5` mode.
  * **Normalization Contradiction Flag:** Both waveforms and histograms for **Electricity** (`[-1, 15]`) and **Traffic** (`[-1.5, 2.0]`) extend far outside `[-1, 1]`, directly contradicting Appendix A.5.1's claim (p. 19) that all datasets except Air Quality used min-max normalization to `[-1, 1]`.

---

## Figure 6: Contrastive Training of J-FTSD Feature Extractors (`figures/cliplike.pdf`)

* **PDF Location:** Appendix A.3, p. 15 (`figures_latex/cliplike.tex`, `\label{fig:cliplike}` [pre-caption] and `\label{fig:jftsd_training_fig}` [post-caption]).
* **Text & Caption Claims:**
  * Caption: Illustrates CLIP-inspired contrastive training of $\phi_{\text{time}}$ and $\phi_{\text{meta}}$ on a toy time series (first half triangle wave labeled `1` / `"triangle"`, second half sine wave labeled `0` / `"sine"`), extracting patches of length $L_{\text{patch}}$ and maximizing diagonal dot products $z_{x_i} \cdot z_{c_i}$ via symmetric cross-entropy loss.
* **Plot-Read Observations (`read_file`):**
  * Non-empirical diagram showing stacked `Heterogeneous Metadata` patches (green step wave `"triangle"` / `"sine"`, bracketed window $L_{\text{patch}}$) entering green trapezoid $\phi_{\text{meta}}$, and stacked `Time Series` patches (blue triangle+sine wave, bracketed $L_{\text{patch}}$) entering blue trapezoid $\phi_{\text{time}}$, feeding an $N \times N$ dot-product similarity matrix with orange diagonal cells.
  * **Diagram Typo & Broken Cross-Reference:**
    1. Matrix cell `(row 1, col 2)` (intersection of $z_{x_1}$ and $z_{c_2}$) is misprinted as **`z_{x_1} · z_{c_1}`** instead of `z_{x_1} · z_{c_2}`.
    2. Because `\label{fig:cliplike}` precedes `\caption`, Section 5 (p. 5) renders *"This is visually depicted in **Sec. A.3**"* instead of `Fig. 6`.

---

## Figure 7: `Time Weaver-CSDI` Architecture (`figures/csdi.pdf`)

* **PDF Location:** Appendix A.4.1, p. 16 (`figures_latex/csdi.tex`, `\label{fig:csdi}`).
* **Text & Caption Claims:**
  * Caption & Appendix A.4.1: Highlights modifications to conditional CSDI (Tashiro et al., 2021) in red: 1D convolution + permutation of noisy input $\mathbf{x}$ and additive injection of metadata embedding $\mathbf{z}$ at the input of every residual layer.
* **Plot-Read Observations (`read_file`):**
  * Non-empirical architecture schematic showing:
    * Red input branch: `Input x` `(F, 1, L)` → `Conv1D` → `(F, C, L)` → `Permute` → `(C, F, L)`.
    * Red conditioning branch: `Metadata embedding z` `(C, F, L)` added (`+`) at Residual layer 0 entry (together with `(C, F, L)` projected from `Diffusion embedding of t` `(128, 1, 1)` → `Fully-connected and SiLU` → `(128, 1, 1)` → `Conv1x1 and expand`), AND also routed via a second red arrow to `+` after the residual `Conv1x1` (`Input to the next layer`).
    * Black CSDI backbone retained inside each residual layer: `Temporal Transformer Layer` `(C, F, L)` → `Feature Transformer layer` `(C, F, L)` → `Conv1x1` `(2C, F, L)` → `+` with `Side info.` (`Time embedding (128, 1, L)` + `Feature embedding (16, F, 1)` → `Expand and Concatenate (144, F, L)` → `Conv1x1 (2C, F, L)`) → `Gated activation unit` `(C, F, L)` → split into residual `Conv1x1` and skip `Conv1x1` → summed `Skip connections` → `Conv1x1 and ReLU` `(C, F, L)` → `Conv1x1` → `output`.
  * **Diagram / Table Discrepancies:**
    1. Final output arrow below bottom-right `Conv1x1` is mislabeled `(C, F, L)` instead of `(F, L)` / `(1, F, L)`.
    2. Diffusion step embedding is `(128, 1, 1)` in Fig. 7 (matching prose p. 17: *"128-dimensional representation, which is projected to $d_{\text{meta}}$"*), whereas Table 6 lists `Diffusion step embedding = 256`.

---

## Figure 8: `Time Weaver-SSSD` Architecture (`figures/sssd.pdf`)

* **PDF Location:** Appendix A.4.2, p. 18 (`figures_latex/sssd.tex`, `\label{fig:sssd}`).
* **Text & Caption Claims:**
  * Caption & Appendix A.4.2: Highlights modifications to conditional SSSD (Alcaraz & Strodthoff, 2023) in red, replacing the 71-dim binary ECG label vector with the heterogeneous metadata embedding $z$.
* **Plot-Read Observations (`read_file`):**
  * Non-empirical schematic with symbol legend (`σ(z)=Sigmoid`, `T(z)=Tanh`, `R(z)=ReLu`, `S(z)=Swish`, `+=Addition`, `·=Multiplication`, `X=Matrix multiplication` [unused in graph], `+= = Addition Assignment`, `P=Permutation`, `S4`, `T-Emb`, `FC`, `1D Conv`, `z=Metadata Embedding`).
  * `Noise Input` `(B, F, L) (N(μ, σ²))` → `1D Conv` `(B, C, L)` → `R(z)` → enters `Residual layer 0` `+` with `Diffusion embedding` (`T-Emb (B, 128)` → `FC (B, 512)` → `S(z)` → `FC (B, 512)` → `S(z)` → `FC (B, C, 1)`).
  * Inside residual layer: `1D Conv (B, 2*C, L)` → `S4 (B, 2*C, L)` → **`+=` (red metadata branch: `z (B, L, d_emb)` → `FC (B, L, 2*C)` → `P (B, 2*C, L)`)** → second `S4 (B, 2*C, L)` → channel split (`(B, :C, L)` through `T(z)` and `(B, C:, L)` through `σ(z)`) → elementwise `·` `(B, C, L)` → residual `1D Conv (B, C, L)` (plus residual bypass) and skip `1D Conv (B, Skip C, L)` → summed `Skip connections` → `1D Conv (B, Skip C, L)` → `R(z)` → `1D Conv (B, F, L)` → `Output`.
  * **Notation Mismatch:** Diagram writes `(B, L, d_emb)` for metadata embedding `z`, whereas Section 4 and Appendix A.4 call this dimension $d_{\text{meta}}$ (reserving $d_{\text{emb}}$ for J-FTSD extractors).

---

## Figure 9: Non-Convergence of TTS-GAN and TimeGAN (`figures/timegan.pdf`)

* **PDF Location:** Appendix A.5.4, p. 20 (`figures_latex/timegan.tex`, `\label{fig:timegan}`).
* **Text & Caption Claims:**
  * Caption & Appendix A.5.4: Shows generated (red) vs. real test (blue) samples after 100, 1000, and 10000 epochs for `TTS-GAN` (Row 1) and `TimeGAN` (Row 2) on `Traffic` (left 3 cols) and `Air Quality` (right 3 cols), concluding neither model converged to realistic samples.
* **Plot-Read Observations (`read_file`):**
  * 2×6 grid split vertically into `Traffic` (left 3 panels, `Time 0..95`) and `Air Quality` (right 3 panels, `Time 0..95`).
  * **TTS-GAN (Row 1):**
    * `Traffic`: Epoch 100 & 1000 show extreme high-frequency square/sawtooth oscillations spanning `[-0.8, 0.5]`; Epoch 10000 shows smoother but misaligned low-frequency waves (`[-0.9, 0.1]`) failing to match real peaks (`+0.8`).
    * `Air Quality`: Real blue curve stays around `[-1.0, -0.77]`; TTS-GAN red curve spans `[-1.0, -0.53]` (Ep. 100) and `[-1.1, -0.65]` (Ep. 1000 & 10000) with artificial periodic lobes.
  * **TimeGAN (Row 2):**
    * `Traffic`: Epoch 100 & 1000 collapse nearly flat (`~-0.12` and `~-0.25`; note Ep. 1000 Y-axis goes up to `1.5`); Epoch 10000 shows weak slow drift (`-0.25` to `-0.55`).
    * `Air Quality`: Epoch 100 collapses flat at `~-1.04`; Epoch 1000 collapses flat at `~-0.70`; Epoch 10000 produces erratic steps (`-1.0` to `-0.57`).
  * **Normalization Observation:** All `Air Quality` real traces in Fig. 9 lie strictly in `[-1.0, -0.77]` and `Traffic` real traces lie strictly in `[-0.95, +0.80]` — consistent with `[-1, 1]` min-max normalization on *both* datasets here, contrasting with Fig. 5 / Fig. 14 / Fig. 15 where Traffic spans `[-1.5, +2.0]` and Air Quality spans `[-1.0, +4.0]`.

---

## Figure 10: Training Convergence Rate (`appendix_results/figures/jftsd_training.pdf`)

* **PDF Location:** Appendix A.8, p. 23 (`appendix_results/figures_latex/jftsd_training.tex`, `\label{fig:jftsd_training}`).
* **Text & Caption Claims:**
  * Caption & Section 6 (p. 9) / Appendix A.8 (p. 23): Compares `J-FTSD` vs. `Epochs` during training on the **Air Quality** dataset for `Time Weaver-CSDI` (blue, labeled `Time Weaver`) vs. `WaveGAN` (orange), claiming Time Weaver achieves a faster rate of decrease of J-FTSD.
* **Plot-Read Observations (`read_file`):**
  * Single line plot: X-axis `Epochs` (`0, 10, 20, 30, 40, 50, 60`, extending to `~65`), Y-axis `J-FTSD` (`10, 20, 30, 40, 50, 60`).
  * Approximate plot-read coordinates (7 discrete vertices per curve):
    * **`Time Weaver` (blue):** `ep 0 → ~42.3`, `ep 10 → ~26.0`, `ep 20 → ~19.0`, `ep 30 → ~12.2`, `ep 40 → ~12.2` (plateau), `ep 50 → ~9.6`, `ep ~65 → ~6.5`.
    * **`WaveGAN` (orange):** `ep 0 → ~62.0`, `ep 10 → ~41.8`, `ep 20 → ~34.0`, `ep 30 → ~28.0`, `ep 40 → ~25.5`, `ep 50 → ~21.3`, `ep ~65 → ~23.8` (rises after epoch 50).
  * **Methodological & Consistency Observations:**
    1. Neither model reaches its Table 2 Air Quality J-FTSD (`2.2` for TW-CSDI, `14.25` for WaveGAN) within the plotted `65` epochs; total training epoch budgets are never disclosed.
    2. Comparison is by **epoch count**, not wall-clock GPU time, despite Appendix A.5.2 noting WaveGAN checkpoints were saved every 100 epochs (whereas Fig. 10 evaluates roughly every 10 epochs up to ~65).

---

## Figure 11: Rainfall vs. PM2.5 Qualitative Causal Check (`appendix_results/figures/causality_orig-cropped.pdf`)

* **PDF Location:** Appendix A.9, p. 24 (`appendix_results/figures_latex/causality.tex`, `\label{fig:causality}`).
* **Text & Caption Claims:**
  * Caption & Appendix A.9: Shows *"two instances from the dataset with a sudden spike in rainfall"* (Air Quality dataset). Left = `Rain` (`Rain Level`), Center = `Real PM2.5`, Right = `Generated PM2.5` (`Time Stamps` `0..95`). Claims the generated PM2.5 channel faithfully replicates the sudden spike coinciding with rainfall (while explicitly noting *"this is not rigorous proof of causality"*).
* **Plot-Read Observations (`read_file`):**
  * 2×3 grid (`Time Stamps` `0..95`):
    * **Row 1:** `Rain` spikes from `0` to `~55` at **`t ≈ 75`**. `Real PM2.5` stays in `[-0.9, -0.5]` except a sharp upward spike to **`+0.30` at `t ≈ 74–75`**. `Generated PM2.5` stays in `[-0.95, -0.45]` with a sharp upward spike to **`+1.05` at `t ≈ 75`** (3.5× higher than real, plus an extra unprompted spike to `~0.0` at `t ≈ 90`).
    * **Row 2:** `Rain` spikes from `0` to `~55` at **`t ≈ 51`**. `Real PM2.5` stays in `[-0.9, -0.3]` except a sharp upward spike to **`+0.30` at `t ≈ 50–51`**. `Generated PM2.5` stays in `[-0.95, -0.3]` with an upward spike to **`+0.35` at `t ≈ 51`** (plus an initial point at `t = 0` near `-0.3`).
  * **Forensic Observation — Overlapping Stride-24 Duplicate Event:** Comparing Row 1 (`t = 24..95`) and Row 2 (`t = 0..71`) reveals that **both rows depict the EXACT SAME physical rainfall event shifted by exactly 24 timestamps (`75 − 51 = 24`)**, with identical `Rain` peak (`~55`), identical `Real PM2.5` peak (`+0.30`), and identical surrounding `Real PM2.5` trajectory! Thus the "two instances" are consecutive stride-24 overlapping windows from the same station-month rather than two independent rainfall events.

---

## Figure 12: t-SNE Visualization of J-FTSD Time Series Embeddings (`appendix_results/figures/tsne_cropped.pdf`)

* **PDF Location:** Appendix A.10, p. 25 (`appendix_results/figures_latex/tsne_explanation.tex`, `\label{fig:tsne}`).
* **Text & Caption Claims:**
  * Caption & Appendix A.10: Shows 2D t-SNE projections of $\phi_{\text{time}}$ embeddings on `ECG Dataset` (left) and `Air Quality Dataset` (right). On ECG, samples with the most common heart disease statement cluster together; on Air Quality, embeddings group into 4 clusters that are hard to interpret due to heterogeneous metadata.
* **Plot-Read Observations (`read_file`):**
  * Two scatter plots (`TSNE 1` vs. `TSNE 2`):
    * **Left (`ECG Dataset`):** `TSNE 1 ∈ [-60, 60]`, `TSNE 2 ∈ [-45, 45]`; binary colorbar `Disease` (`0` = blue, `1` = orange). Orange points form a dense compact cluster on the left (`TSNE 1 ∈ [-55, -20]`) with small satellite clusters near `(-25, 43)` and `(-20, -30)`; blue points occupy the right half (`TSNE 1 ∈ [-15, 60]`) with minor overlap around `TSNE 1 ∈ [-15, 10]`.
    * **Right (`Air Quality Dataset`):** `TSNE 1 ∈ [-50, 55]`, `TSNE 2 ∈ [-50, 40]`; discrete colorbar **`K-means Cluster`** (`0` blue, `1` orange, `2` green, `3` red). Four contiguous quadrant-like partitions are colored by K-means (`k = 4`): green (upper-left), blue (upper-middle), orange (bottom-middle), red (right, slightly separated). Because labels come from running K-means (`k = 4`), the visual 4-cluster partition is imposed by K-means rather than independently grounded in metadata labels.

---

## Figure 13: Additional Qualitative Electricity Samples (`appendix_results/figures/qualitative_user_77_year_2014.pdf` + `legends.pdf`)

* **PDF Location:** Appendix A.11, p. 25 (`appendix_results/figures_latex/electricity_qualitative.tex`; **no `\label`**).
* **Text & Caption Claims:**
  * Caption: *Generated time series samples from the Electricity dataset.* (Does not specify which user, year, or model backbone is plotted.)
* **Plot-Read Observations (`read_file`):**
  * Source filename reveals the slice is **`user_77`, `year_2014`** (unused files for users 96, 120, 190, 256 exist in `tex_src/appendix_results/figures/`).
  * 2×6 grid titled `month = 01` through `month = 12`; X-axis `Time` (`0..95`, ticks `0, 50`), Y-axis `Value` (`~[-1.5, 3.0]`, ticks `0.0, 2.5`).
  * Legend (`legends.pdf`): Red = `Synthesized Samples`, Blue = `Real Samples`. Both curves have tight shaded bands (aggregation across days of each month for user 77 in 2014). Red tracks blue closely across seasonal shifts (high winter peaks `~2.3–3.0` in months `01, 02, 11, 12`; lower summer profiles `~0.5–1.0` in months `04–09`).
  * **Normalization Observation:** Y-values span `[-1.5, 3.0]`, again inconsistent with `[-1, 1]` min-max normalization stated in Appendix A.5.1.

---

## Figure 14: Additional Qualitative Traffic Samples (`appendix_results/figures/traffic_qualitative.png`)

* **PDF Location:** Appendix A.11, p. 26 (`appendix_results/figures_latex/traffic_qualitative.tex`, `\label{fig:traffic_qualitative}`).
* **Text & Caption Claims:**
  * Caption: *Qualitative Results from the TIME WEAVER-CSDI model for the Traffic dataset.*
* **Plot-Read Observations (`read_file`):**
  * 3×3 grid of 9 test samples; X-axis `Time` (`0..95`), Y-axis `Value` (`~[-1.5, 2.0]`). Legend: Red = `Generated Samples For Test Metadata`, Blue = `Real Samples For Test Metadata`.
  * Nearly every panel exhibits near-exact point-by-point alignment between red and blue trajectories (including sharp weekday/weekend profile transitions in Row 1 Col 2, Row 1 Col 3, Row 2 Col 3), with only narrow pink uncertainty bands on a few intervals (e.g., Row 3 Cols 2–3).
  * **Split-Leakage Contextual Flag:** Because Traffic slices 48,204 hourly rows with `W = 96, stride = 24` (75% overlap) and splits windows **randomly 80-10-10**, most test windows overlap by 72 hours with adjacent training windows; additionally, values span `[-1.5, 2.0]` rather than `[-1, 1]`.

---

## Figure 15: Additional Qualitative Air Quality Samples (`appendix_results/figures/air_quality_qualitative.png`)

* **PDF Location:** Appendix A.11, p. 26 (`appendix_results/figures_latex/air_quality_qualitative.tex`, `\label{fig:air_quality_qualitative}`).
* **Text & Caption Claims:**
  * Caption: *Qualitative results from the TIME WEAVER-CSDI model for the Air Quality dataset.*
* **Plot-Read Observations (`read_file`):**
  * 6×5 grid (6 rows = 6 unlabeled pollutant channels × 5 test samples; X-axis `Time` `0..95`, Y-axis `Value` ranging `[-1, 1]` in Col 1, `[-1, 4]` in Cols 2 & 4, `[-1, 3]` in Cols 3 & 5).
  * Red generated curves (with narrow pink spread bands) closely follow blue real curves across most channels and samples, capturing sharp spikes (e.g., Row 2 Col 2 peak `~3.5`, Row 6 Cols 2–5 multi-day diurnal O3-like cycles up to `+4`). Note Row 1 Col 1 matches the exact Air Quality trajectory shown in Figure 5 (Row 1 Col 1).

---

## Figure 16: Real ECG Test Samples (`appendix_results/figures/ecg_real.png`)

* **PDF Location:** Appendix A.11, p. 27 (`appendix_results/figures_latex/ecg_real_qualitative.tex`, `\label{fig:ecg_real_qualitative}`).
* **Text & Caption Claims:**
  * Caption: *Real time series samples from the ECG dataset.*
* **Plot-Read Observations (`read_file`):**
  * 8×2 grid (8 unlabeled ECG leads × 2 real test samples; X-axis `Time` `0..1000`, blue curves, legend `Real Samples For Test Metadata`).
  * **Y-axis ranges:** Left column spans **`[-5, +5]`** (with R-wave peaks reaching `~+7` in Row 1); Right column spans **`[-10, +10]`** (with peaks from `~-11` to `~+10`). Notice visible baseline wander in Left Row 4 (`t = 300..900`) and distinct heart rates (~11 beats/1000 steps on Left vs. ~19 beats/1000 steps on Right).

---

## Figure 17: Generated ECG Samples (`appendix_results/figures/ecg_generated.png`)

* **PDF Location:** Appendix A.11, p. 28 (`appendix_results/figures_latex/ecg_generated_qualitative.tex`, `\label{fig:ecg_generated_qualitative}`).
* **Text & Caption Claims:**
  * Caption: *Generated time series samples from the ECG dataset.* (Does not specify whether `Time Weaver-CSDI` or `Time Weaver-SSSD` generated these samples, nor whether they correspond to the same test metadata conditions as Figure 16.)
* **Plot-Read Observations (`read_file`):**
  * 8×2 grid (8 unlabeled ECG leads × 2 generated samples; X-axis `Time` `0..1000`, red curves, legend `Generated Samples For Test Metadata`).
  * Waveforms display clean, morphologically plausible, synchronized 8-lead PQRST beats (~11 beats/1000 steps on Left, ~13 beats/1000 steps on Right).
  * **5×–10× Amplitude / Scale Discrepancy vs. Figure 16:** Left column Y-axis spans **`[-2, +1]`** (peaks `-1.9` to `+1.0`) and Right column Y-axis spans **`[-1.0, +0.5]`** (peaks `-1.0` to `+0.75`), whereas Figure 16 real ECG samples span `[-5, +5]` and `[-10, +10]` — indicating either un-denormalized generated plots vs. raw/differently-scaled real plots, or substantial amplitude compression.
