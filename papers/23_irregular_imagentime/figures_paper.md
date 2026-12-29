# Figures Inventory — Paper #23: Irregular ImagenTime / Completion-Masking Diffusion (`arXiv:2510.06699v1`)

**Source:** Local arXiv `2510.06699v1.pdf` (28 pages) and `tex_src/figs/` (10 image files total: 9 PDFs + 1 PNG).  
**Epistemic boundary:** All captions, text claims, visual observations, and vector-extracted plot coordinates are derived strictly from local paper files (`2510.06699v1.pdf`, `tex_src/main.tex`, and `tex_src/figs/*`). No external repository or web source was accessed.

---

## Summary Table of All 10 Image Files (9 Numbered Figures + 1 Unnumbered Inline Graphic; 0 Unused Assets)

| Compiled Figure | Image File (`tex_src/figs/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `unnatural_neigh_opt.pdf` | p. 3 | `fig:unnatural_neigh` | Toy 2D synthetic neighborhood & conv-kernel study (6 panels A–F) | Compiled |
| **Figure 2** | `arch_opt.pdf` | p. 4 | `fig:arch` | Architecture & training/inference pipeline schematic (3 rows) | Compiled |
| **Figure 3** | `disc_time_graph.pdf` | p. 5 | `fig:disc_time_graph` | Empirical scatter: Discriminative Score vs. Training Time (hours) | Compiled |
| **Figure 4** | `70_tsne_density.pdf` | p. 8 | `fig:70_tsne_density` | Qualitative 2D t-SNE & KDE PDFs at 70% drop (Energy, Weather, Stocks) | Compiled |
| *(Unnumbered inline)* | `delay_embedding.pdf` | p. 16 | `fig:delay_embedding` *(no `\caption`)* | Delay Embedding $16\times 16$ heatmap beside Table 9 | Compiled (inside Table 9 float) |
| **Figure 5** | `inference_time_vs_length.pdf` | p. 17 | `fig:inference_time_vs_length` | Empirical line plot: Inference Time per Sample (sec) vs. Sequence Length | Compiled |
| **Figure 6** | `disc_time_graph_inference.pdf` | p. 17 | `fig:disc_time_graph_inference` | Empirical scatter: Discriminative Score vs. Inference Time (Seconds) | Compiled |
| **Figure 7** | `stocks_kernel_exp.png` | p. 21 | `fig:unnatural_neigh_cont` | Real-world Stocks neighborhood & conv-kernel study (6 panels A–F) | Compiled |
| **Figure 8** | `50_tsne_density.pdf` | p. 24 | `fig:50_tsne_density` | Qualitative 2D t-SNE & KDE PDFs at 50% drop (ETTh1, ETTm2, Sine) | Compiled |
| **Figure 9** | `30_tsne_density.pdf` | p. 24 | `fig:30_tsne_density` | Qualitative 2D t-SNE & KDE PDFs at 30% drop (ETTh1, ETTm2, Sine) | Compiled |

---

## Figure 1: Synthetic Toy Study — Unnatural vs. Natural Neighborhoods (`unnatural_neigh_opt.pdf`)

* **PDF Location:** Section 2/3 boundary (referenced in Sec. 4.1–4.2 & App. D.5), p. 3 (`main.tex` L111–128, `\label{fig:unnatural_neigh}`).
* **Axes / Plotted Data:** Six side-by-side panels (A–F, labeled via LaTeX `overpic` overlay; scores printed via `overpic` below D–F). Panels A–C have no tick labels; Panels D–F share a grayscale colorbar on the right spanning `0.10` to `~0.28` (ticks at `0.10`, `0.15`, `0.20`, `0.25`).
* **Caption & Text Claims:**
  * Caption (p. 3): *A data point (A) is mapped to an image with zeros and the coordinates in the center (B). Denoising the entire image yields inferior kernels (D) in comparison to masking (E). Constructing natural neighborhoods (C) yields consistent kernels and better scores (F).*
  * Main text (Sec. 4.1–4.2, pp. 4–5) & App. D.5 (p. 21): 1,000 2D samples drawn from a 4-component multivariate Gaussian centered at $(1,1), (1,-1), (-1,1), (-1,-1)$ are mapped into $3\times 4$ images with $s[1,1]=p[0], s[1,2]=p[1]$ and either zeros elsewhere ($\mathcal{S}_{\text{irregular}}$, Panel B) or linear/nonlinear functions of $p[0], p[1]$ elsewhere ($\mathcal{S}_{\text{regular}}$, Panel C). A `Conv2D(kernel=3×4, out_channels=64) -> ReLU -> Deconv` diffusion score network is evaluated by score-estimation loss on the two center pixels only: Setup (i) unmasked on $\mathcal{S}_{\text{irregular}}$ = `0.71`; Setup (ii) masked on $\mathcal{S}_{\text{irregular}}$ = `0.67`; Setup (iii) masked on $\mathcal{S}_{\text{regular}}$ = **`0.32`**. Panels D–F show channel-averaged spatial $L_1$ norms of the first-layer $3\times 4$ conv kernels.
* **Plot-Read / Visual Observations (`read_file`):**
  * **Panel A:** 4 compact red circular scatter clusters arranged symmetrically in a $2\times 2$ square (no axes/ticks).
  * **Panel B:** $3\times 4$ blue-red heatmap where all 10 border pixels are uniform lavender-gray (0) and the 2 central pixels `[1,1]` and `[1,2]` are deep blue (negative) and bright red (positive).
  * **Panel C:** $3\times 4$ grid populated with non-zero blue/lavender/off-white/red values across all 12 cells.
  * **Panel D (`score = 0.71`):** All 10 border positions are bright light-gray/white (`~0.24–0.28`), while the two central active pixels `[1,1]` and `[1,2]` are nearly black (`~0.10–0.11`) — showing the unmasked kernel weights concentrate on the 10 zero-valued border pixels rather than the two signal pixels.
  * **Panel E (`score = 0.67`):** Left central pixel `[1,1]` is bright white (`~0.28`), right central pixel `[1,2]` is mid-gray (`~0.21`), and border pixels are dark (`~0.10–0.16`) — uneven focus between the two center pixels.
  * **Panel F (`score = 0.32`):** Both central pixels `[1,1]` and `[1,2]` are symmetrically bright (`~0.26–0.28`), surrounded by moderate/consistent dark-gray weights (`~0.10–0.17`) across neighbors.

---

## Figure 2: Model Architecture & Pipeline Schematic (`arch_opt.pdf`)

* **PDF Location:** Section 4, p. 4 (`main.tex` L147–164, `\label{fig:arch}`).
* **Axes / Plotted Data:** Non-empirical 3-row architecture diagram (`AE train`, `Train`, `Inference`) with LaTeX `overpic` text overlays.
* **Caption & Text Claims:**
  * Caption (p. 4): *In the first step (top), we train a TST-based autoencoder, which we use during the second step (middle), where a vision diffusion model is trained with masking over non-active pixels. Inference (bottom) is done similarly to ImagenTime.*
  * Main text (Sec. 4.2, p. 5): $\mathcal{T}$ and $\mathcal{T}^{-1}$ denote the delay-embedding transform and its inverse; fire and snowflake icons indicate trainable and frozen modules, respectively.
* **Plot-Read / Visual Observations (`read_file`):**
  * **Top row (`AE train`):** `irregular signal` (line plot with 3 missing gaps) → `TST encoder` (standard Transformer encoder block diagram with `N×` Multi-Head Attention + Add & Norm + Feed Forward + Add & Norm; **red border + fire icon**) → `GRU decoder` (standard recurrent GRU cell diagram with $h_{t-1}, x_t, r_t, z_t, \tilde{h}_t, h_t$; **red border + fire icon**) → `regular signal` (continuous imputed line plot). **Key observation:** The GRU decoder appears ONLY here in Figure 2 and is never described in Sections 3–4 text!
  * **Middle row (`Train`):** `irregular signal` → `autoencoder` (green encoder trapezoid + purple decoder trapezoid with **fire icon — trainable!**) → completed continuous signal → arrow labeled $\mathcal{T}$ → `image` (red-tinted 2D matrix with a **blue vertical zero-padding strip on the right** and **black polygon contours marking missing/masked pixel clusters**) → `noisy img.` (red/blue speckled Gaussian noise matrix) → `U-Net` (3-level symmetric encoder-decoder with skip arrows, **red border + fire icon**) → `denoised` (red matrix with blue right-side zero-padding strip). **Key observation:** The fire icon on `autoencoder` indicates joint fine-tuning during diffusion training, corroborating Appendix E.4 rather than a strictly frozen two-stage pipeline.
  * **Bottom row (`Inference`):** `noise` (speckled red/blue noise image) → `U-Net` (**blue border + snowflake icon — frozen**) → denoised red/blue-bordered image → arrow labeled $\mathcal{T}^{-1}$ → generated continuous regular time series. Note: TST autoencoder is completely absent at inference time.

---

## Figure 3: Discriminative Score vs. Training Time (`disc_time_graph.pdf`)

* **PDF Location:** Section 5.1, p. 5 (`main.tex` L212–220, `\label{fig:disc_time_graph}`, wrapfigure).
* **Layout & Axes:**
  * X-axis: `Time (hours)` (range `~0–40`, ticks at `0, 10, 20, 30, 40`).
  * Y-axis: `Discriminative Score` (range `~0.05–0.30`, ticks at `0.1, 0.2, 0.3`).
  * 6 scatter points: `Ours` (blue) vs `KoVAE` (red) across 3 sequence lengths: star = `24`, pentagon = `96`, circle = `768`.
* **Caption & Text Claims:**
  * Caption (p. 5): *Discriminative score vs. training time for our approach and KoVAE across different lengths (24, 96, and 768). Lower discriminative scores and shorter training times are better.*
  * Main text (Sec. 5.1, p. 5): Averaged over all missing rates and datasets for each sequence length and method separately; claims average speedup of **$\approx 6.5\times$** and average discriminative improvement of **$\approx 3.4\times$** over KoVAE.
* **Plot-Read / Vector-Extracted Coordinates (Exact from Matplotlib PDF Stream) vs. Tables 1, 17, 18–20:**

| Series | Plotted Time (hours) | Table 1 Mean Time (hours) | Table 17 Mean Time (hours) | Plotted Disc. Score | Tables 18–20 Mean Disc. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Ours (24)` (blue star) | **`1.48`** | `1.48` (10 ds) / `1.47` (8 ds) | `1.65` (8 ds, Energy=Elec swap) | **`0.062`** | `0.0616` (10 ds) / `0.0676` (9 ds) |
| `Ours (96)` (blue pentagon) | **`1.98`** | **`1.54`** *(discrepancy: +0.44 h)* | **`1.54`** | **`0.069`** | `0.0688` (8 ds) |
| `Ours (768)` (blue circle) | **`5.98`** | **`6.64`** *(discrepancy: −0.66 h)* | `5.11` (30%/50% only) | **`0.073`** | `0.0732` (8 ds) |
| `KoVAE (24)` (red star) | **`7.25`** | **`7.45`** *(discrepancy: −0.20 h)* | `8.00` (8 ds) | **`0.183`** | `0.1829` (10 ds) / `0.1899` (9 ds) |
| `KoVAE (96)` (red pentagon) | **`14.53`** | **`15.57`** *(discrepancy: −1.04 h)* | **`14.53`** *(exact match!)* | **`0.224`** | `0.2234` (8 ds) |
| `KoVAE (768)` (red circle) | **`39.25`** | `39.33` (8 ds) | `36.55` (30%/50% only) | **`0.290`** | `0.2896` (8 ds) |

* **Key Observation:** All 6 plotted Y-values match the exact arithmetic means of Tables 18–20 (`10` datasets for len 24 including MuJoCo; `8` datasets for lengths 96 and 768) within marker-centroid tolerance ($\le 0.001$). However, 4 of the 6 X-values (`Ours (96)`, `Ours (768)`, `KoVAE (24)`, `KoVAE (96)`) disagree with the averages of Table 1 (`KoVAE (96)` matches Table 17's `14.53 h` instead of Table 1's `15.57 h`, pointing to stale or inconsistent table/plot updates). The summed ratio of plotted times $(7.25+14.53+39.25)/(1.48+1.98+5.98) = 6.47\times$ matches the text's `6.5×` claim, and mean per-length Disc. ratio $(0.1829/0.0616 + 0.2234/0.0688 + 0.2896/0.0732)/3 = 3.39\times$ matches the `3.4×` claim.

---

## Figure 4: Qualitative Evaluation at 70% Missing Rate (`70_tsne_density.pdf`)

* **PDF Location:** Section 5.3, p. 8 (`main.tex` L451–462, `\label{fig:70_tsne_density}`).
* **Layout & Axes:** 2×3 grid (panels A–C top row: `tSNE`; panels D–F bottom row: `Density` KDE PDFs). Columns: `Energy` (len 24), `Weather` (len 96), `Stocks` (len 768).
  * Colors: `Real` = solid blue / blue dots; `Ours` = dashed orange / orange dots; `KoVAE` = dashed green / green dots.
* **Caption & Text Claims:**
  * Caption (p. 8): *2D t-SNE embeddings (top) and probability density functions (bottom) for real data vs. synthetic data from our method and KoVAE, under a 70% missing rate. From left to right: Energy (length 24), Weather (length 96), and Stock (length 768) datasets.*
  * Main text (Sec. 5.3, p. 6): Claims high overlap in t-SNE and closely aligned PDF trends for Ours vs. Real. (Also notes text says *"real (blue), KoVAE (green), and our data"* without naming orange for Ours, though the bottom legends show orange.)
* **Plot-Read / Visual Observations (`read_file`):**
  * **Panel A & D (`Energy`, len 24):** Real (blue) and Ours (orange) cover the full J-shaped t-SNE manifold (`x ∈ [-12, 12], y ∈ [-10, 7]`), whereas KoVAE (green) misses the left horizontal lobe (`x < -4`) completely. In Panel D (`x ∈ [0.2, 0.75]`, density `0–6`), Real peaks at `~5.1` (`x ≈ 0.40–0.44`), Ours slightly overshoots the left peak (`~5.7` at `x ≈ 0.39`) and tracks the right shoulder closely, while KoVAE shifts rightward and peaks higher (`~6.1` at `x ≈ 0.44`).
  * **Panel B & E (`Weather`, len 96):** Real (blue) and Ours (orange) span the entire circular cloud (`x ∈ [-16, 16], y ∈ [-10, 12]`), while KoVAE (green) collapses into a dense central band (`y ∈ [-5, 4]`). In Panel E (`x ∈ [0.25, 0.68]`), Real and Ours both peak near `~6.7–7.1` at `x ≈ 0.35`, whereas KoVAE produces a narrower, shifted spike peaking at `~9.0` near `x ≈ 0.39`.
  * **Panel C & F (`Stocks`, len 768):** Real (blue) and Ours (orange) trace narrow multi-loop 1D-like trajectories across `x ∈ [-15, 18], y ∈ [-15, 17]`, while KoVAE (green) collapses onto a separate thick C-shaped arc (`x ∈ [-16, 6], y ∈ [-10, 8]`) with very little overlap with Real. In Panel F (`x ∈ [0.0, 0.8]`), Real has a multi-modal distribution (main peak `~6.7` at `x ≈ 0.17`, secondary peaks near `0.35` and `0.50`); Ours tracks all modes closely (main peak slightly shifted right at `~6.2`), whereas KoVAE spikes sharply at `~9.2` (`x ≈ 0.18`) and misses the right tail (`x > 0.45`).
  * **Cross-reference anomaly:** Notice that Figure 4 plots `Energy / Weather / Stocks` at **70% drop**, whereas Table 16 (p. 24) puts `Energy / Weather / Stocks` under **`30% Drop`** and `ETTh1 / ETTm2 / Sine` under **`70% Drop`**!

---

## Unnumbered Inline Graphic (Table 9): Delay Embedding Illustration (`delay_embedding.pdf`)

* **PDF Location:** Appendix A, p. 16 (`main.tex` L728–733, `\label{fig:delay_embedding}`, placed inside the `table` environment next to Table 9 with **no `\caption`** and never referenced by `\ref`).
* **Caption & Text Claims:** No caption. Placed beside Table 9 (`tab:ablation_de`) illustrating Delay Embedding in Appendix A.
* **Plot-Read / Visual Observations (`read_file` & PDF inspection):**
  * Displays a single square `16 × 16` Viridis-colored heatmap titled `Delay Embedding` (`x` ticks `0, 10`, `y` ticks `0, 5, 10, 15`).
  * Columns `0–9` contain non-zero yellow/light-green diagonal-banded values (showing shifted copies of a sequence along columns, with bottom-right cell of column 9 cut off at row 14–15), while columns `10–15` are dark purple (zero padding).
  * **Hidden PDF artifact:** Inspecting the embedded PDF text/OCR stream reveals `delay_embedding.pdf` is actually a **cropped 1-panel slice** (MediaBox `[0, 0, 119.2, 121.0]`) of a larger 4-panel figure containing hidden off-canvas panels labeled `Time Series`, `Gramian Angular Field`, and `STFT (real)` (likely cropped directly from a multi-panel ImagenTime figure).

---

## Figure 5: Inference Time per Sample vs. Sequence Length (`inference_time_vs_length.pdf`)

* **PDF Location:** Appendix C, p. 17 (`main.tex` L775–781, `\label{fig:inference_time_vs_length}`).
* **Layout & Axes:**
  * X-axis: `Sequence Length` (`0` to `20,000`, ticks every `5,000`).
  * Y-axis: `Inference Time per Sample (sec)` (`0` to `~4.5`, ticks `0, 1, 2, 3, 4`).
  * 2 curves (16 measured points each): `Ours` (blue circles) vs `KoVAE` (red squares).
* **Caption & Text Claims:**
  * Caption (p. 17): *Comparison of inference time per sample in seconds vs. sequence length of our model and KoVae [sic] model.*
  * Appendix C.1 (p. 17): Claims Ours maintains *"nearly constant inference time regardless of sequence length"*, with a turning point at sequence length `≈ 4500` beyond which Ours outperforms KoVAE; Appendix C.2 states Ours uses 18 sampling steps regardless of length.
  * **Internal text contradiction:** Appendix C.3 (p. 17) contradicts C.1 by stating Ours maintains *"linear inference times as sequence lengths scale."*
  * **Omitted experimental conditions:** Does not specify dataset, feature count $d$, image resolution schedule across lengths up to 20k, batch size, or GPU hardware.
* **Plot-Read / Exact Vector-Extracted Curve Coordinates (from Matplotlib PDF Stream):**

| Sequence Length | `Ours` Inference Time (sec) | `KoVAE` Inference Time (sec) | Speed Ratio (`KoVAE / Ours`) |
| :---: | :---: | :---: | :---: |
| `24` | `1.100` | `0.006` | `0.005×` (`Ours` is `183×` slower) |
| `96` | `1.164` | `0.025` | `0.021×` (`Ours` is `46.6×` slower) |
| `768` | `1.183` | `0.228` | `0.193×` (`Ours` is `5.19×` slower) |
| `1,536` | `1.234` | `0.452` | `0.366×` |
| `3,072` | `1.284` | `0.891` | `0.694×` |
| `4,608` | `1.311` | `1.298` | `0.990×` *(crossover at `~4,660`)* |
| `6,144` | `1.327` | `1.682` | `1.27×` |
| `7,680` | `1.363` | `2.051` | `1.50×` |
| `9,216` | `1.377` | `2.430` | `1.76×` |
| `10,920` | `1.390` | `2.702` | `1.94×` |
| `12,288` | `1.394` | `2.960` | `2.12×` |
| `13,824` | `1.400` | `3.262` | `2.33×` |
| `15,360` | `1.406` | `3.550` | `2.52×` |
| `16,896` | `1.411` | `3.825` | `2.71×` |
| `18,432` | `1.416` | `4.090` | `2.89×` |
| `19,968` | `1.420` | `4.345` | `3.06×` |

* **Key Observation:** `KoVAE` scales steeply and linearly with length (`~0.217 ms/step`), whereas `Ours` starts with a high fixed 18-step U-Net overhead (`1.100 s` at `L=24`) and grows very slowly (`+0.320 s` over `24 → 19,968`, i.e. nearly flat/sublinear), crossing `KoVAE` just above `L = 4,608` (`~4,660`).

---

## Figure 6: Discriminative Score vs. Single-Sequence Inference Time (`disc_time_graph_inference.pdf`)

* **PDF Location:** Appendix C, p. 17 (`main.tex` L783–789, `\label{fig:disc_time_graph_inference}`).
* **Layout & Axes:**
  * X-axis: `Time (Seconds)` (`~0.0` to `1.25`, ticks `0.0, 0.5, 1.0`).
  * Y-axis: `Discriminative Score` (`~0.05` to `0.30`, ticks `0.1, 0.2, 0.3`).
  * 6 scatter points: `Ours` (blue) vs `KoVAE` (red) for lengths `24` (star), `96` (pentagon), `768` (circle).
* **Caption & Text Claims:**
  * Caption (p. 17): *Comparison of discriminative score vs. inference time of a single sequence for our approach and KoVAE across different sequence lengths (24, 96, and 768). Lower discriminative scores indicate higher fidelity, and shorter inference times reflect greater efficiency.*
  * Appendix C.2 (p. 17): Notes Ours uses 18 sampling steps regardless of length, yielding stable inference times and consistently low discriminative scores.
* **Plot-Read / Exact Vector-Extracted Coordinates (from Matplotlib PDF Stream):**
  * `KoVAE (24)`: `x = 0.006 s`, `y = 0.183` (matches Fig. 5 & Table 18 10-ds mean `0.1829`).
  * `KoVAE (96)`: `x = 0.025 s`, `y = 0.224` (matches Fig. 5 & Table 19 mean `0.2234`).
  * `KoVAE (768)`: `x = 0.228 s`, `y = 0.290` (matches Fig. 5 & Table 20 mean `0.2896`).
  * `Ours (24)`: **`x = 1.002 s`**, `y = 0.062` — **MISMATCH with Figure 5**, where `Len = 24` is plotted at **`1.100 s`** (`-0.098 s` discrepancy!).
  * `Ours (96)`: `x = 1.164 s`, `y = 0.069` (exact match to Fig. 5 `1.164 s`).
  * `Ours (768)`: `x = 1.183 s`, `y = 0.073` (exact match to Fig. 5 `1.183 s`).
* **Key Observation:** At all three benchmarked lengths (`24, 96, 768`), KoVAE clusters on the far left (much faster single-sample inference: `0.006–0.228 s`) with poor fidelity (`0.183–0.290`), whereas Ours clusters at the bottom-right (`1.00–1.18 s`, `5×–167×` slower per single sequence) with vastly superior fidelity (`0.062–0.073`).

---

## Figure 7: Real-World Stocks Study — Unnatural vs. Natural Neighborhoods (`stocks_kernel_exp.png`)

* **PDF Location:** Appendix E.1, p. 21 (`main.tex` L1018–1029, `\label{fig:unnatural_neigh_cont}`).
* **Layout & Axes:** Six panels (A–F, blue labels baked into PNG; scores `0.81`, `0.79`, `0.29` overlaid via LaTeX `overpic` beneath D–F). Panels D–F share a grayscale colorbar on the right spanning `~0.85` to `2.35` (ticks `1.0, 1.5, 2.0`).
* **Caption & Text Claims:**
  * Caption (p. 21): *Unnatural vs. natural neighborhoods on stock data. A data point (A) is mapped to an image with zeros and its coordinates centered (B). Denoising the entire image produces inferior kernels (D) compared to masking (E). Constructing natural neighborhoods (C) yields consistent kernels and improved scores (F).*
  * Main text (Sec. 4.2, p. 5) & App. E.1 (p. 21): Replicates the toy experiment on the real-world `Stocks` dataset using a larger convolutional kernel; score-estimation loss on active pixels drops only slightly with simple masking (`0.81 -> 0.79`), whereas natural-neighbor filling reduces loss to **`0.29`**. (Exact kernel size, channel count, and construction details for Panel B/C are not written out in App. E.1.)
* **Plot-Read / Visual Observations (`read_file`):**
  * **Panel A:** Single univariate green time-series curve (length ~24 steps, upward trending with a dip near step 1–2 and peak at the end; no axes).
  * **Panel B:** `6 × 6` heatmap where the top row (`row 0`) and bottom row (`row 5`) are uniform solid dark blue (zero-padded border rows), while the middle 4 rows (`rows 1–4`, all 6 columns = 24 active pixels) hold smooth orange-to-dark-red stock values.
  * **Panel C:** `6 × 6` heatmap where all 6 rows × 6 columns contain non-zero blue/white/red imputed/natural values (note: Panel C's central rows appear differently normalized/colored from Panel B, transitioning from dark blue in row 1 to bright red in rows 4–5).
  * **Panel D (`score = 0.81`, unmasked on B):** `6 × 6` grayscale kernel $L_1$-norm map where top and bottom zero-padded rows are bright white/light gray (`~2.0–2.3`), while interior active cells are dark gray/black (`~0.9–1.6`) — confirming the unmasked kernel focuses heavily on zero rows.
  * **Panel E (`score = 0.79`, masked on B):** Top and bottom rows are completely black (`~0.85–1.0`), while the 4 central active rows are bright/mid gray (`~1.5–2.3`) with higher intensity near row 1 and cell `[4,1]`.
  * **Panel F (`score = 0.29`, masked on C):** Top and bottom rows remain dark (`~1.0–1.2`, slightly lighter than Panel E's near-black rows), while the interior 4 rows show varied bright-to-mid weights (`~1.2–2.3`).

---

## Figure 8: Qualitative Evaluation at 50% Missing Rate (`50_tsne_density.pdf`)

* **PDF Location:** Appendix E.6, p. 24 (`main.tex` L1140–1150, `\label{fig:50_tsne_density}`).
* **Layout & Axes:** 2×3 grid (A–C: `tSNE`; D–F: `Density` KDE PDFs). Columns: `ETTh1` (short = 24), `ETTm2` (medium = 96), `Sine` (long = 768). Colors: Real (blue), Ours (orange), KoVAE (green).
* **Caption & Text Claims:**
  * Caption (p. 24): *2D t-SNE embeddings (top) and probability density functions (bottom) for the 50% missing rate on ETTh1 (short), ETTm2 (medium), and Sine (long) datasets.*
  * Appendix E.6 text (p. 23): Accompanied by Table 16 Wasserstein distances (`50% Drop`: ETTh1 `1.62` vs `4.78`, ETTm2 `1.84` vs `5.92`, Sine `1.50` vs `6.25`).
* **Plot-Read / Visual Observations (`read_file`):**
  * **Panel A & D (`ETTh1`, len 24):** Real (blue) and Ours (orange) span a full oval (`x ∈ [-13, 13], y ∈ [-11, 11]`), while KoVAE (green) compresses into a horizontal middle band (`y ∈ [-5, 5]`). In Panel D (`x ∈ [0.2, 0.85]`), Real and Ours overlap closely (peak `~5.1` at `x ≈ 0.46`, matching right shoulder near `0.62`), whereas KoVAE over-concentrates with a narrow peak of `~7.0` at `x ≈ 0.51`.
  * **Panel B & E (`ETTm2`, len 96):** Real (blue) and Ours (orange) cover a C-shaped/multi-lobed cloud (`x ∈ [-11, 11], y ∈ [-13, 14]`), though Ours slightly under-covers the topmost blue arc around `y ∈ [10, 14]`; KoVAE (green) collapses mainly along the left/bottom C-edge. In Panel E (`x ∈ [0.2, 0.8]`), Real is clearly bimodal (peaks `~4.4` at `0.42` and `~5.8` at `0.53`, trough `~3.1` at `0.47`). Ours reproduces both modes cleanly (slightly shallower trough `~4.0`), whereas KoVAE shifts both peaks slightly right/up (`~5.1` and `~5.8`) and misses the left tail (`x < 0.35`).
  * **Panel C & F (`Sine`, len 768):** Real (blue) and Ours (orange) fill the entire `[-8, 6] × [-5, 8]` t-SNE rectangle uniformly, whereas KoVAE (green) undergoes severe mode collapse into a small dense green square (`x ∈ [-1.5, 3.5], y ∈ [-4, 1]`). In Panel F (`x ∈ [0.0, 1.0]`), Real and Ours are visually indistinguishable broad bell curves peaking at `~2.4` (`x ≈ 0.53`), while KoVAE collapses into a sharp narrow spike peaking above `10` at `x ≈ 0.52`.

---

## Figure 9: Qualitative Evaluation at 30% Missing Rate (`30_tsne_density.pdf`)

* **PDF Location:** Appendix E.6, p. 24 (`main.tex` L1152–1162, `\label{fig:30_tsne_density}`).
* **Layout & Axes:** 2×3 grid (A–C: `tSNE`; D–F: `Density` KDE PDFs). Columns: `ETTh1` (short = 24), `ETTm2` (medium = 96), `Sine` (long = 768). Colors: Real (blue), Ours (orange), KoVAE (green).
* **Caption & Text Claims:**
  * Caption (p. 24): *2D t-SNE embeddings (top) and probability density functions (bottom) for the 30% missing rate on ETTh1 (short), ETTm2 (medium), and Sine (long) datasets.*
  * Main text (Sec. 5.3, p. 6) promised *"additional results, including the regular and irregular 30% and 50% settings"* in App. E.6, yet **no regular (0% missing) plot exists** in Appendix E.6.
  * **Cross-reference anomaly:** Figure 9 plots `ETTh1 / ETTm2 / Sine` at **30% missing rate**, whereas Table 16 lists `Energy / Weather / Stocks` under **`30% Drop`** and `ETTh1 / ETTm2 / Sine` under **`70% Drop`**!
* **Plot-Read / Visual Observations (`read_file`):**
  * **Panel A & D (`ETTh1`, len 24):** Real (blue) and Ours (orange) cover the full `[-12, 12] × [-14, 13]` cloud, while KoVAE (green) concentrates in a tilted central region (`x ∈ [-6, 8]`). In Panel D, Real and Ours overlap almost identically (peak `~5.2` at `x ≈ 0.46`), while KoVAE spikes narrowly to `~7.2` at `x ≈ 0.50`.
  * **Panel B & E (`ETTm2`, len 96):** Real (blue) and Ours (orange) align well across the lower and central lobes (`y ∈ [-16, 12]`), while Ours misses a small upper-right Real blue cluster (`x ∈ [4, 9], y ∈ [15, 19]`); KoVAE (green) clusters tightly on the left/center (`x ∈ [-10, 4]`). In Panel E, Real is bimodal (`~4.3` at `0.42`, `~5.8` at `0.54`, trough `~3.2`), Ours captures both modes (`~5.1` at `0.42`, `~4.8` at `0.53`), whereas KoVAE collapses into a single dominant peak (`~7.8` at `0.51`).
  * **Panel C & F (`Sine`, len 768):** Real (blue) and Ours (orange) fill `[-9, 7] × [-9, 6]` broadly, whereas KoVAE (green) again exhibits severe mode collapse into a tight rectangle (`x ∈ [-1.5, 4], y ∈ [-2, 3.5]`). In Panel F, Real and Ours are nearly identical broad distributions (peak `~2.4`), while KoVAE collapses into a sharp spike peaking above `10.5` at `x ≈ 0.52`.
