# Figures Inventory — Paper #22: ImagenTime (`arXiv:2410.19538v1`)

**Source:** Local arXiv `2410.19538v1.pdf` (32 pages) and `tex_src/figures/` (10 PDF image files total).  
**Epistemic boundary:** All captions, text claims, and plot-read observations are extracted strictly from local paper files (`2410.19538v1.pdf`, `tex_src/main.tex`, and `tex_src/figures/*.pdf`), inspected directly via `read_file`. No external repository or web resource was consulted.

---

## Summary Table of All 10 Image Files (7 Compiled Figures + 1 Unused Asset)

| Compiled Figure | Image File (`tex_src/figures/`) | File Size | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Figure 1** | `arch_lr.pdf` | 123 KB | p. 5 | `fig:arch` | Pipeline architecture schematic (training & inference, with `\begin{overpic}` text overlays) | Compiled |
| *(Unused)* | `arch.pdf` | 485 KB | — | *(none)* | Higher-resolution duplicate of `arch_lr.pdf` (identical vector/raster artwork without text overlays) | **Not included** in `main.tex` / PDF |
| **Figure 2** | `mix_tsne_density.pdf` | 103 KB | p. 7 | `fig:mix_tsne_density` | 2×3 empirical t-SNE & KDE density grid (`MuJoCo`, `Temp Rain`, `KDD Cup`) with `A–F` overlays | Compiled |
| **Figure 3** | `transforms.pdf` | 21 KB | App. A, p. 15 | `fig:transforms` | 1×4 illustrative signal & image-transform grid (`Time Series`, `GAF`, `STFT (real)`, `Delay Embedding`) with `A–D` overlays | Compiled |
| **Figure 4** | `short_tsne_density.pdf` | 130 KB | App. C.3, p. 20 | `fig:short_tsne_density_cont` | 2×3 empirical t-SNE & KDE density grid (`Stock`, `Energy`, `MuJoCo`) with `A–F` overlays | Compiled |
| **Figure 5** | `long_tsne_density.pdf` | 27 KB | App. C.5, p. 21 | `fig:long_tsne_density_cont` | 2×2 empirical t-SNE & KDE density grid (`Temp Rain`, `NN5 Daily`) with `A–D` overlays | Compiled |
| **Figure 6** | `very_long_tsne_density.pdf` | 32 KB | App. C.7, p. 22 | `fig:very_long_tsne_density_cont` | 2×2 empirical t-SNE & KDE density grid (`Traffic`, `KDD Cup`) with `A–D` overlays | Compiled |
| **Figure 7 (top-left)** | `scaling_laws_stocks_difftime.pdf` | 21 KB | App. C.11, p. 24 | `fig:comparative_analysis` (`fig:diff_time_stocks`) | Empirical scaling curve (`DiffTime`, Stocks Discriminative Score vs. Model Params) | Compiled |
| **Figure 7 (top-right)** | `scaling_laws_stocks_ls4.pdf` | 21 KB | App. C.11, p. 24 | `fig:comparative_analysis` (`fig:ls4_stocks`) | Empirical scaling curve (`LS4`, Stocks Discriminative Score vs. Model Params) | Compiled |
| **Figure 7 (bottom)** | `scaling_laws_stocks_ours.pdf` | 19 KB | App. C.11, p. 24 | `fig:comparative_analysis` (`fig:ours_stocks`) | Empirical scaling curve (`Ours`, Stocks Discriminative Score vs. Model Params) | Compiled |

*(Note: Datasets `FRED-MD`, `Sine`, `ETTh1/2`, `ETTm1/2`, `Physionet`, and `USHCN` have no visual plots anywhere in the paper.)*

---

## Figure 1: ImagenTime Training & Inference Pipeline (`arch_lr.pdf`)

* **PDF Location:** Section 4, p. 5 (`tex_src/main.tex` L188–211, `\label{fig:arch}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical architecture schematic (no quantitative axes or benchmark dataset identified).

### Text / Caption Claims
* **Caption (p. 5):** Training pipeline (top) transforms a time series signal to an image (e.g., delay embedding), processes it with a diffusion model, and outputs its cleaned version. Inference (bottom) samples from a standard normal distribution, obtains a clean image via the trained diffusion model, and transforms the image back to the time series domain.
* **Section 4 prose (p. 5):** Identifies three blocks—`ts2img` ($\mathcal{T}$), learnable EDM diffusion model (the only parameterized component), and parameter-less deterministic inverse `img2ts` ($\mathcal{T}^{-1}$)—and states that during training noise is added to yield $x_{\text{img}}(t)$, processed by the diffusion model whose output $s(x_{\text{img}}, t)$ represents the cleaned image.

### Plot-Read Observations (`2410.19538v1.pdf` p. 5 & `tex_src/figures/arch_lr.pdf`)
* **Top Row (`Training`, separated by a horizontal gray bar):**
  1. `Time Series`: Rounded box containing a single univariate trajectory (high plateau with small oscillations on the left, steep drop to a trough, partial recovery on the right).
  2. Arrow labeled `T` ($\mathcal{T}$) → `Img.`: A `12 × 12` viridis-colored square heatmap showing smooth vertical/diagonal color bands (yellow-green on left columns, dark blue-purple on right columns, with a single anomalous bright-yellow corner pixel at bottom-right).
  3. Arrow labeled `+N` ($+\mathcal{N}$) → `Noisy Img.`: Same `12 × 12` heatmap corrupted with pixel-wise additive noise.
  4. Arrow labeled `in` → red-bordered rounded box labeled `U-Net`: Schematic of a 3-resolution 2D U-Net (paired blue/magenta feature blocks at each encoder/decoder stage, two horizontal skip connections across top two levels, single arrow across bottom bottleneck).
  5. Arrow labeled `out` → `Clean Img.`: Identical `12 × 12` heatmap matching the input `Img.` (including the bottom-right bright-yellow pixel).
* **Bottom Row (`Inference`):**
  1. `Noise`: `12 × 12` random viridis noise grid.
  2. Arrow labeled `in` → blue-bordered `U-Net` (same 3-level schematic).
  3. Arrow labeled `out` → `Clean Img.`: A different generated `12 × 12` viridis heatmap (predominantly green-yellow with a dark corner pixel at bottom-right).
  4. Arrow labeled `T⁻¹` ($\mathcal{T}^{-1}$) → `Time Series`: A newly generated, noisier/spikier univariate waveform inside a rounded box.
* **Legend (bottom-right):** Red oval = `trained`; blue oval = `frozen`.
* **Diagrammatic Simplifications Noted:** Inference shows a single arrow through the blue `U-Net` box rather than iterative multi-step ODE denoising (18 or 36 sampling steps); conditional masking (Sec. 5.4) is not depicted.

---

## Unused Image Asset: `arch.pdf`

* **Location:** `tex_src/figures/arch.pdf` (485 KB vs. 123 KB for `arch_lr.pdf`; not referenced in `main.tex`, absent from `2410.19538v1.pdf`).
* **Plot-Read Observations (`tex_src/figures/arch.pdf`):** Visually identical artwork, pixel tiles, U-Net schematic, and color borders to `arch_lr.pdf` (without the LaTeX `\begin{overpic}` text labels, which are added in `main.tex`). Appears to be the uncompressed original graphic replaced by the lower-resolution `arch_lr.pdf` for arXiv file-size reduction.

---

## Figure 2: Main-Body Qualitative Evaluation — Mixed Regimes (`mix_tsne_density.pdf`)

* **PDF Location:** Section 5.1 / 5.2, p. 7 (`tex_src/main.tex` L276–285, `\label{fig:mix_tsne_density}`).
* **Layout & Axes:** 2×3 panel grid overlaid with letters `A`, `B`, `C` (top row) and `D`, `E`, `F` (bottom row).
  * **Columns:** Col 1 = `MuJoCo` (short-term), Col 2 = `Temp Rain` (long-term), Col 3 = `KDD Cup` (ultra-long-term).
  * **Top Row (`tSNE`, panels A–C):** 2D scatter plots, X-axis ticks `-10, 0, 10`, Y-axis ticks `-10, 0, 10` (Y-limits approx. `[-15, 15]` in A–B, `[-18, 18]` in C). Three semi-transparent colored dot series (no inline legend on top row; colors match bottom-row legend: blue = `Real`, red = `Ours`, yellow/orange = `GT-GAN` in A or `LS4` in B–C).
  * **Bottom Row (`Density`, panels D–F):** 1D kernel density estimate curves for `Real` (solid blue), `Ours` (dashed red), and baseline (dashed orange: `GT-GAN` in D; `LS4` in E–F).
    * **D (`MuJoCo`):** X-axis `[0.32, 0.64]` (ticks `0.4, 0.5, 0.6`), Y-axis `[0, 11.5]` (ticks `0, 5, 10`).
    * **E (`Temp Rain`):** X-axis `[-0.05, 1.05]` (ticks `0.0, 0.5, 1.0`), Y-axis `[0, 20]` (ticks `0, 10, 20`).
    * **F (`KDD Cup`):** X-axis `[-2.5, 2.5]` (ticks `-2, 0, 2`), Y-axis `[0.00, 0.96]` (ticks `0.00, 0.25, 0.50, 0.75`).

### Text / Caption Claims
* **Caption (p. 7):** Plots 2D t-SNE embeddings of synthetic data from `Ours` and SOTA tools vs. `Real` data (top), and compares their probability density functions (bottom).
* **Section 5.1 (p. 6):** Claims Fig. 2A shows `Ours` point clouds are closer to `Real` than `GT-GAN` on `MuJoCo`, and Fig. 2D shows `Ours` generates densities similar to `Real` whereas `GT-GAN` introduces noticeable errors.
* **Section 5.2 (p. 7):** References **`Fig. 2(B, D)`** *(panel-letter bug — should be `2(B, E)`)* and **`App. C.3`** *(section-ref bug — should be `App. C.5`)* for long-term qualitative results.
* **Section 5.3 (p. 8):** References **`Fig. 2(C, E)`** *(panel-letter bug — should be `2(C, F)`)* and **`App. C.3`** *(section-ref bug — should be `App. C.7`)* for ultra-long qualitative results.

### Plot-Read Observations (`2410.19538v1.pdf` p. 7 & `tex_src/figures/mix_tsne_density.pdf`)
* **Panel A (`MuJoCo` t-SNE):** `Real` (blue) and `Ours` (red) tightly trace an outer C-shaped / horseshoe ring opening toward `(-10, -2)`. `GT-GAN` (yellow) collapses significantly toward the interior center around `(0, 0)`, missing outer lobes.
* **Panel B (`Temp Rain` t-SNE):** `Real` (blue) and `Ours` (red) spread broadly across `[-14, 14] × [-14, 14]`; `LS4` (yellow) shows a dense central concentration near `(0, 1)` with reduced coverage of outer margins.
* **Panel C (`KDD Cup` t-SNE):** `Real` (blue) forms ~6–7 tight discrete clusters around the periphery (`(-9, 11)`, `(1, 15)`, `(3, 10)`, `(9, 8)`, `(14, 0)`, `(-1, -13)`, etc.); `Ours` (red) hits those peripheral clusters (plus an extra red-only cluster near `(-15, -3)` and `(-1, -13)`/`(7, -12)` with weak/absent blue overlap!), whereas `LS4` (yellow) collapses almost entirely into one central blob around `(0, -2)`.
* **Panel D (`MuJoCo` Density):** `Real` (blue) is bimodal with peaks near `x ≈ 0.465` (`y ≈ 9.4`) and `x ≈ 0.498` (`y ≈ 10.4`). `Ours` (red) captures both modes (`y ≈ 8.9` and `y ≈ 11.2`, slightly overshooting the right peak). `GT-GAN` (orange) smooths over the dip between modes into a broad single-peaked hump (`y ≈ 8.7`).
* **Panel E (`Temp Rain` Density):** Extreme right-skewed spike at `x = 0.0` (peaking at `y ≈ 19` for `Real`, `y ≈ 17.5` for `LS4`, and `y ≈ 16` for `Ours`), followed by a flat heavy right tail to `1.0`. Visually, `LS4` tracks the `x = 0` peak height closer to `Real` than `Ours` (consistent with Table 2 `marg↓`: `LS4 = .083` vs. `Ours = .409`).
* **Panel F (`KDD Cup` Density):** `Real` (blue) peaks sharply near `x ≈ -0.65` (`y ≈ 0.74`). `Ours` (red) closely matches the shape (`y ≈ 0.69` peak at `x ≈ -0.55`). `LS4` (orange) sharply overshoots the peak (clipped at top frame edge `y > 0.96` around `x ≈ -0.4`).
* **Cross-Figure Inconsistency Flag (vs. Appendix Figs. 4, 5, 6):** Despite depicting the same three datasets (`MuJoCo`, `Temp Rain`, `KDD Cup`), **none** of the panels in Fig. 2 match the corresponding panels in Figs. 4, 5, and 6—most strikingly, `Temp Rain` Density peaks at `~19` in Fig. 2E vs. `~13.5` in Fig. 5C (with far sparser t-SNE point clouds in Fig. 5A than Fig. 2B), and `KDD Cup` Density spans `[-2.5, 2.5]` in Fig. 2F vs. `[-5.0, 5.0]` in Fig. 6D (where an extra LS4 secondary bump appears at `x ≈ +2.7`).

---

## Figure 3: Illustrative Domain Transformations (`transforms.pdf`)

* **PDF Location:** Appendix A, p. 15 (`tex_src/main.tex` L462–469, `\label{fig:transforms}`; referenced in Sec. 3 p. 3 and App. A p. 15).
* **Layout & Axes:** 1×4 horizontal panel strip with overlaid letters `A`, `B`, `C`, `D` at bottom-left of each panel.
  * **A (`Time Series`):** Line plot, X-axis `[0, 31]` (ticks `0, 20`), Y-axis `[0.45, 0.57]` (ticks `0.50, 0.55`).
  * **B (`Gramian Angular Field`):** `32 × 32` viridis image, X-axis `0..31` (ticks `0, 20`), Y-axis `0..31` (ticks `0, 10, 20, 30`, top-down).
  * **C (`STFT (real)`):** `32 × 32` viridis image, X-axis `0..31` (ticks `0, 20`), Y-axis `0..31` (ticks `0, 10, 20, 30`, top-down).
  * **D (`Delay Embedding`):** `16 × 16` viridis image, X-axis `0..15` (ticks `0, 10`), Y-axis `0..15` (ticks `0, 5, 10, 15`, top-down).

### Text / Caption Claims
* **Caption (p. 15):** Plots a time series signal (A) and its image transformations via Gramian Angular Field (B), STFT (C), and Delay Embedding (D).
* **Section 3 (pp. 3–4) & Appendix A (pp. 15–16):** Explains that GAF scales linearly in height and width with sequence length $L$; STFT produces $2K \times H \times W$ storing both real and imaginary components normalized to $[-1, 1]$; Delay Embedding forms an $n \times q$ matrix zero-padded to $n \times n$.

### Plot-Read Observations (`2410.19538v1.pdf` p. 15 & `tex_src/figures/transforms.pdf`)
* **Panel A (`Time Series`):** A 32-step signal (`t = 0..31`) starting near `0.557`, drifting down to `~0.534` at `t = 14`, spiking up to `~0.556` at `t = 15`, dropping sharply to `~0.487` at `t = 16`, then declining to `~0.456` at `t = 31`.
* **Panel B (`Gramian Angular Field`):** Symmetric `32 × 32` heatmap with bright yellow top-left quadrant (`0..15 × 0..15`), sharp bright cross-line at index `15`, and darker blue-purple bottom-right quadrant (`16..31 × 16..31`), confirming $L \times L$ scaling.
* **Panel C (`STFT (real)`):** `32 × 32` heatmap showing ONLY the real component (imaginary component omitted from visual). Top two rows (`y = 0, 1`) are nearly uniform teal; rows `2..31` show high-contrast alternating checkerboard-like yellow/purple textures across columns `0..31`.
* **Panel D (`Delay Embedding`):** `16 × 16` heatmap showing non-zero signal columns ONLY in columns `0..8` (full height `0..15`) and column `9` (partially filled rows `0..13`), while columns `10..15` (and bottom-right of column `9`) are solid dark-purple zero-padding. The yellow-to-green transition shifts upward by 2 rows per column, visually matching embedding dimension $n = 16$ with skip/delay $m = 2$ (and partial tail padding) on the $L = 32$ series—illustrating right-hand zero-padding to square $n \times n$.
* **Omission:** `Folding` (discussed in App. A and ablated in Table 5) is not shown in Fig. 3.

---

## Figure 4: Short-Term Qualitative Analysis (`short_tsne_density.pdf`)

* **PDF Location:** Appendix C.3, p. 20 (`tex_src/main.tex` L727–735, `\label{fig:short_tsne_density_cont}`).
* **Layout & Axes:** 2×3 panel grid (`A–C` top t-SNE, `D–F` bottom Density) across `Stock` (note singular title vs. plural `Stocks` in tables), `Energy`, and `MuJoCo`. Models: `Real` (blue), `Ours` (red), `GT-GAN` (orange).
  * **t-SNE ranges:** `Stock` `[-15, 16] × [-15, 16]`; `Energy` `[-15, 19] × [-6, 6]`; `MuJoCo` `[-16, 16] × [-16, 15]`.
  * **Density ranges:** `Stock` X `[0.0, 0.9]`, Y `[0, 4.8]`; `Energy` X `[0.15, 0.80]`, Y `[0, 6.0]`; `MuJoCo` X `[0.32, 0.64]`, Y `[0, 11.5]`.

### Text / Caption Claims
* **App. C.3 prose (p. 19) & Caption (p. 20):** Reports qualitative t-SNE (`A, B, C`) and density (`D, E, F`) evaluations for `Stocks`, `Energy`, and `MuJoCo`, claiming both visual results and Table 11 Wasserstein distances (`Ours` vs. `GT-GAN`: Stocks `2.84` vs. `6.20`, Energy `3.20` vs. `3.35`, MuJoCo `1.05` vs. `3.83`) demonstrate ability to learn the true distribution.

### Plot-Read Observations (`2410.19538v1.pdf` p. 20 & `tex_src/figures/short_tsne_density.pdf`)
* **Panels A & D (`Stock`):** In t-SNE (A), `Real` (blue) and `Ours` (red) overlap closely along an infinity/figure-eight loop (`x ∈ [-13, 14]`), whereas `GT-GAN` (yellow) misses parts of the far-left red/blue arc and over-populates the lower-right lobe. In Density (D), `Real` has a dominant spike at `x ≈ 0.15` (`y ≈ 4.7`) plus smaller bumps at `0.35`, `0.48`, `0.70`; `Ours` matches the main peak (`y ≈ 4.6`) closely (smoothing out the `0.35` secondary peak), whereas `GT-GAN` severely underestimates the main peak (`y ≈ 3.1`) and shifts right.
* **Panels B & E (`Energy`):** In t-SNE (B), `Real` (blue) and `Ours` (red) both extend into the right-hand red/blue tail at `x ∈ [10, 18]` where `GT-GAN` (yellow) has virtually no samples; conversely `GT-GAN` clusters heavily at bottom-left `(-12, -4)`. In Density (E), `Real` peaks around `x ≈ 0.43` (`y ≈ 5.5`) with a small shoulder at `x ≈ 0.61`; `Ours` slightly underestimates the `0.61` shoulder and shifts faintly left, while `GT-GAN` peaks higher (`y ≈ 5.9`) and shifts right (`x ≈ 0.46`). (Consistent with small Table 11 Wasserstein gap: `3.20` vs. `3.35`.)
* **Panels C & F (`MuJoCo`):** In t-SNE (C), `Real` and `Ours` overlap tightly across the horizontal bands, while `GT-GAN` leaves visible yellow-only regions on the outer right/left edges and middle gap. Note that Fig. 4C uses a **different t-SNE projection** from Fig. 2A (horizontal S/band structure vs. C-shaped horseshoe in Fig. 2A). In Density (F), `Ours` matches the bimodal `Real` density closely (`~8.9` and `~11.2` vs. `Real` `~9.6` and `~10.6`), while `GT-GAN` smears out the bimodal dip (`~9.1` single peak).
* **Omission:** `Sine` (Table 10) is absent. Stronger short-term baselines (`KoVAE`, `DiffTime`) are NOT plotted—only `GT-GAN` is visually compared.

---

## Figure 5: Long-Term Qualitative Analysis (`long_tsne_density.pdf`)

* **PDF Location:** Appendix C.5, p. 21 (`tex_src/main.tex` L766–774, `\label{fig:long_tsne_density_cont}`).
* **Layout & Axes:** 2×2 panel grid overlaid with `A`, `B` (top t-SNE) and `C`, `D` (bottom Density) across `Temp Rain` and `NN5 Daily`. Models: `Real` (blue), `Ours` (red), `LS4` (orange).
  * **t-SNE ranges:** `Temp Rain` `[-15, 14] × [-16, 16]`; `NN5 Daily` `[-14, 13] × [-18, 21]`.
  * **Density ranges:** `Temp Rain` X `[-0.08, 1.08]`, Y `[0, 14]`; `NN5 Daily` X `[-4.5, 10.5]`, Y `[0, 0.58]`.

### Text / Caption Claims
* **App. C.5 prose (p. 21) & Caption (p. 21):** States it includes t-SNE for `Temp Rain` and `NN5 Daily` (`Fig. 5(A, B)`) and density analysis (**erroneously cited as `Fig. 5(D, E)`** — panel `E` does not exist; density panels are `C, D`), claiming superiority along with Table 11 Wasserstein distances (`Temp Rain`: `2.85` vs. `3.27`; `NN5 Daily`: `5.21` vs. `5.23`).

### Plot-Read Observations (`2410.19538v1.pdf` p. 21 & `tex_src/figures/long_tsne_density.pdf`)
* **Panels A & C (`Temp Rain`):** Top t-SNE (A) is noticeably sparser than Fig. 2B; `LS4` (yellow) still concentrates near the center `(-4..4, -4..4)` while `Real` (blue) and `Ours` (red) span the wider square. Bottom Density (C) peaks at `x = 0.0` with `Real ≈ 13.7`, `LS4 ≈ 13.5`, and `Ours ≈ 11.7`—visually showing `LS4` closer to `Real` at the zero mode than `Ours` (matching Table 2 `marg↓ = .083` vs. `.409`), and contradicting Fig. 2E's `~19` peak height (likely different KDE bandwidth or subsampling).
* **Panels B & D (`NN5 Daily`):** Top t-SNE (B) shows very sparse points (~100–120 per class): `LS4` (yellow) collapses tightly into a central disk `x ∈ [-5, 5], y ∈ [-8, 5]`; `Ours` (red) clusters partially along the top (`y ∈ [10, 18]`) and scattered outer points, leaving much of `Real` (blue) on the bottom-left/bottom-right uncovered (consistent with the near-identical Table 11 Wasserstein distances `5.21` vs. `5.23`!). Bottom Density (D) shows all three curves closely aligned (peaking near `x ≈ -0.6` at `y ≈ 0.53` `Real`, `0.51` `Ours`, `0.57` `LS4`, with `Ours` showing a faint shoulder near `x ≈ 1.5`).
* **Omission:** `FRED-MD` is completely absent from Fig. 5 and Table 11.

---

## Figure 6: Ultra-Long-Term Qualitative Analysis (`very_long_tsne_density.pdf`)

* **PDF Location:** Appendix C.7, p. 22 (`tex_src/main.tex` L806–814, `\label{fig:very_long_tsne_density_cont}`).
* **Layout & Axes:** 2×2 panel grid overlaid with `A`, `B` (top t-SNE) and `C`, `D` (bottom Density) across `Traffic` and `KDD Cup`. Models: `Real` (blue), `Ours` (red), `LS4` (orange).
  * **t-SNE ranges:** `Traffic` `[-17, 19] × [-15, 13]`; `KDD Cup` `[-16, 15] × [-15, 11]`.
  * **Density ranges:** `Traffic` X `[-5.0, 5.0]`, Y `[0.0, 0.53]`; `KDD Cup` X `[-5.0, 5.0]`, Y `[0.00, 0.94]`.

### Text / Caption Claims
* **App. C.7 prose (p. 21) & Caption (p. 22):** Reports t-SNE for `Traffic` and `KDD-Cup` (`Fig. 6(A, B)`) and density analysis (**erroneously cited as `Fig. 6(D, E)`** — panel `E` does not exist; density panels are `C, D`), referencing Table 11 Wasserstein distances (`Traffic`: `3.19` vs. `4.63`; `KDD-Cup`: `6.59` vs. `11.84`).

### Plot-Read Observations (`2410.19538v1.pdf` p. 22 & `tex_src/figures/very_long_tsne_density.pdf`)
* **Panels A & C (`Traffic`):** Top t-SNE (A) shows a diagonal band from top-left `(-14, 10)` to bottom-right `(16, -7)`: `Real` (blue) and `Ours` (red) track this diagonal closely, while `LS4` (yellow) scatters off-diagonal into the upper-right and lower-left corners. Bottom Density (C) shows a bimodal `Real` density (peaks at `x ≈ -0.9` with `y ≈ 0.43` and `x ≈ 0.1` with `y ≈ 0.50`); `Ours` (red) tracks both peaks (`~0.42` and `~0.44`) with a slightly deeper central trough (`~0.34`), whereas `LS4` (orange) overshoots the left peak (`~0.52`) and underestimates the right peak (`~0.41`).
* **Panels B & D (`KDD Cup`):** Top t-SNE (B) shows ~6–7 discrete clusters for `Real` (blue) matched largely by `Ours` (red) (though `Ours` again has extra red clusters at top-left `(-11, 8)`, top-right `(12, 8)`, and far-right `(13, -5)` with minimal/no blue points!), while `LS4` (yellow) collapses into a single central ball near `(-2, 2)`. Bottom Density (D) shows `Real` peaking at `x ≈ -0.65` (`y ≈ 0.74`), `Ours` matching closely (`y ≈ 0.69`), and `LS4` overshooting the peak (`y > 0.94`, clipped) plus exhibiting a spurious secondary bump near `x ≈ +2.7` (`y ≈ 0.06`) that is cropped out of Fig. 2F's narrower `[-2.5, 2.5]` X-range.

---

## Figure 7: Scaling Analysis on `Stocks` Data (`scaling_laws_stocks_{difftime,ls4,ours}.pdf`)

* **PDF Location:** Appendix C.11, p. 24 (`tex_src/main.tex` L938–960, `\label{fig:comparative_analysis}` containing 3 uncaptioned minipage PDFs).
* **Layout & Axes:** Three separate line-with-error-bar plots (blue line with circular markers, red vertical capped error bars), arranged 2 side-by-side on top (`DiffTime`, `LS4`) and 1 centered below (`Ours`).
  * **X-axis (`Model Params`):** **Log-scaled** (minor gridlines follow logarithmic decade spacing), labeled with exact parameter counts tested.
  * **Y-axis (`Discriminative score`, lower is better):** **DIFFERENT Y-SCALES ON ALL THREE PANELS**!
    * **Top-Left (`DiffTime Scaling Laws over Stocks Data`):** X = `240k, 440k, 757k, 1.4M, 2.7M, 5.9M, 10M, 14M, 20M, 28M, 39M, 53M` (12 points); Y = `[0.01, 0.215]` (ticks every `0.025`).
    * **Top-Right (`LS4 Scaling Laws over Stocks Data`):** X = `690k, 2.1M, 7.3M, 16.2M, 26.8M, 35.4M, 43.2M, 49.5M` (8 points); Y = `[0.12, 0.49]` (ticks every `0.05`).
    * **Bottom (`Ours Scaling Laws over Stocks Data`):** X = `500k, 1M, 2M, 4M, 10M, 15M, 25M, 50M` (8 points); Y = `[0.002, 0.041]` (ticks every `0.005`).

### Text / Caption Claims
* **Caption (p. 24):** *"Scaling analysis of different models on Stocks data. A lower discriminative score is better."*
* **Section C.11 prose (pp. 23–24):** Claims merely increasing model parameters does not improve performance of baselines (`DiffTime`, `LS4`) and references Tables 18 (`Ours`), 19 (`LS4`), and 20–21 (`DiffTime`).

### Plot-Read Observations (`2410.19538v1.pdf` p. 24 & individual PDFs) & Cross-Check vs. Tables 18–20 & Table 1
All plotted centers and symmetric red error bars (`mean ± SD`) match the exact `Stocks disc↓` entries in **Tables 20, 19, and 18**, respectively:
* **Top-Left (`DiffTime` vs. Table 20):** Wildly erratic, non-monotonic trajectory: `240k` `0.153 ± 0.008` → `440k` `0.142 ± 0.050` (huge error bar `[0.092, 0.192]`) → `757k` `0.108 ± 0.015` → `1.4M` `0.179 ± 0.010` → `2.7M` `0.117 ± 0.007` → sharp dip at `5.9M` to **`0.027 ± 0.012`** (even lower than `Ours` in Table 1!) → jumps back to `10M` `0.185 ± 0.013` → `14M` `0.097 ± 0.010` → `20M` `0.166 ± 0.008` → `28M` `0.085 ± 0.016` → `39M` `0.182 ± 0.025` → `53M` `0.128 ± 0.012`.
  * *Discrepancy vs. Table 1 & Table 16:* Table 16 says `DiffTime` on `Stocks` uses `240k` params, and Table 1 reports `DiffTime = .050 ± .017`, whereas Fig. 7 / Table 20 at `240k` plots **`.153 ± .008`** (3× worse!).
* **Top-Right (`LS4` vs. Table 19):** Starts high at `690k` (`0.427 ± 0.047`), drops to minimum at `2.1M` (`0.199 ± 0.065` — matching Table 1's `LS4 = .199 ± .065`), then generally degrades with wide error bars: `7.3M` (`0.306 ± 0.071`), `16.2M` (`0.238 ± 0.066`), `26.8M` (`0.312 ± 0.029`), `35.4M` (`0.323 ± 0.099`, widest error bar), `43.2M` (`0.302 ± 0.022`), `49.5M` (`0.354 ± 0.020`). Note X-axis label `690k` vs. Table 19 `0.69M`.
* **Bottom (`Ours` vs. Table 18):** Flat plateau at **`0.009–0.011`** across a 50× parameter range (`500k`: `0.009 ± 0.006`, `1M`: `0.009 ± 0.005`, `2M`: `0.009 ± 0.005`, `4M`: `0.011 ± 0.006`, `10M`: `0.009 ± 0.006`, `15M`: `0.010 ± 0.004`, `25M`: `0.009 ± 0.005`), then degrades sharply at `50M` to **`0.032 ± 0.007`** (showing ImagenTime itself also degrades at very large scale on small `Stocks` data!). Note X-axis label `500k` vs. Table 18 `0.5M`.
  * *Major Discrepancy vs. Table 1 & Table 16:* Table 16 reports `Ours` on `Stocks` has `575K` parameters, yet Table 1 reports `Ours` on `Stocks` as **`.037 ± .006`** — **4.1× worse** than the `0.009 ± 0.006` plotted at `500k` (and worse than EVERY parameter count up to `50M` in Fig. 7 / Table 18)!
