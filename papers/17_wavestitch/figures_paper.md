# Figures Inventory — Paper #17: WaveStitch (`arXiv:2503.06231v3`)

**Source:** Local arXiv `2503.06231v3.pdf` (25 pages) and `tex_src/images/` (24 image files total: 11 compiled across 7 figures, 2 referenced only in the uncompiled appendix source, and 11 unused/legacy image assets).  
**Epistemic boundary:** All captions, text claims, and visual plot-read observations are extracted strictly from the local paper files (`2503.06231v3.pdf`, `tex_src/*.tex`, and `tex_src/images/*`). No external repository or web resource was consulted.

---

## Summary Table of All 24 Image Files in `tex_src/images/`

| Compiled Figure | Image File (`tex_src/images/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `problemsc2.drawio.pdf` | p. 2 | `fig:arbitconst` | Conceptual problem illustration (denormalized table & C1/C2 conditions) | Compiled |
| **Figure 2(a)** | `subplot_1.pdf` | p. 3 | `fig:autoreg` / `fig:enter-label` | Conceptual sliding-window autoregressive step $i$ | Compiled |
| **Figure 2(b)** | `subplot_2.pdf` | p. 3 | `fig:autoreg` / `fig:enter-label` | Conceptual sliding-window autoregressive step $i+1$ (stride & overlap) | Compiled |
| **Figure 3** | `fwdbckwd.drawio.pdf` | p. 5 | `fig:fwdbckwd` | Forward diffusion & backward denoising schematic | Compiled |
| **Figure 4(a)** | `c.drawio.pdf` | p. 6 | `fig:constraintfigure` / `fig:year` | Conceptual Root-level condition $(B, *, *)$ | Compiled |
| **Figure 4(b)** | `m.drawio.pdf` | p. 6 | `fig:constraintfigure` / `fig:month` | Conceptual Intermediate-level condition $(*, \text{January}, *)$ | Compiled |
| **Figure 4(c)** | `f.pdf` | p. 6 | `fig:constraintfigure` / `fig:day` | Conceptual Bottom-level condition $(*, *, 15)$ | Compiled |
| **Figure 5** | `training.drawio.pdf` | p. 9 | `fig:training` | Metadata-conditioned denoiser training schematic | Compiled |
| **Figure 6** | `syntha1.drawio.png` | p. 12 | `fig:stitch` | Pipelined parallel inference conditioning with self-guidance & stitching | Compiled |
| **Figure 7(a)** | `acfplotBeijingAirQuality_wavestitch_grad_simplecoeff.pdf` | p. 22 | `fig:quality` / `fig:acfbeijing` | **Empirical plot:** Per-channel Autocorrelation (BQ, lags 0–100, R/I/B) | Compiled |
| **Figure 7(b)** | `crosscorrplotBeijingAirQuality_wavestitch_grad_simplecoeff.pdf` | p. 22 | `fig:quality` / `fig:crosscorrbeijing` | **Empirical plot:** 11×11 Cross-feature Correlation heatmaps (BQ, R/I/B) | Compiled |
| *(Uncompiled App.)* | `repainting.drawio.pdf` | — | `fig:repaintingrp` | RePaint-based conditional denoising schematic (`sections/appendix.tex`) | **Not compiled** (appendix commented out in `main.tex`) |
| *(Uncompiled App.)* | `stitch.drawio.pdf` | — | `fig:stitchrp` | RePaint-based overlap-overwrite stitching schematic (`sections/appendix.tex`) | **Not compiled** (appendix commented out in `main.tex`) |
| *(Unused)* | `acfplotBeijingAirQuality.pdf` | — | *(none)* | Earlier-version BQ ACF empirical grid (likely RePaint WaveStitch) | **Not included** in `main.tex` / PDF |
| *(Unused)* | `crosscorrplotBeijingAirQuality.pdf` | — | *(none)* | Earlier-version BQ Cross-corr heatmap grid (no NaN stripe in WaveStitch I) | **Not included** in `main.tex` / PDF |
| *(Unused)* | `acfplotPanamaEnergy.pdf` | — | *(none)* | Empirical ACF grid for PanamaEnergy (`PE`, 4 channels, R/I/B) | **Not included** in `main.tex` / PDF |
| *(Unused)* | `crosscorrplotPanamaEnergy.pdf` | — | *(none)* | Empirical 4×4 Cross-corr heatmap grid for PanamaEnergy (`PE`, R/I/B) | **Not included** in `main.tex` / PDF |
| *(Unused)* | `syntha1.drawio.pdf` | — | *(none)* | Earlier-draft PDF counterpart of Fig. 6 (omits `-∇` signs & `+` nodes; typo `L_self^(j+1)` on bottom row) | **Not included** in `main.tex` / PDF |
| *(Unused)* | `problemsc.drawio.pdf` | — | *(none)* | Earlier draft of Fig. 1 with explicit tabular left panel (`District, Brand, Date, Quarter, Revenue`) | **Not included** in `main.tex` / PDF |
| *(Unused)* | `problemsc1.drawio.pdf` | — | *(none)* | Vertical-orientation earlier draft of Fig. 1 | **Not included** in `main.tex` / PDF |
| *(Unused)* | `problemscen.drawio.pdf` | — | *(none)* | Earlier tabular + hierarchy-tree example (`Auxiliary feature levels for District A`) | **Not included** in `main.tex` / PDF |
| *(Unused)* | `c.pdf` | — | *(none)* | Base plot of Fig. 4(a) without `Brand A/B/C` overlay annotations | **Not included** in `main.tex` / PDF |
| *(Unused)* | `m.pdf` | — | *(none)* | Base plot of Fig. 4(b) without `January Brand A/B/C` overlay annotations | **Not included** in `main.tex` / PDF |
| *(Unused)* | `Figure_1.png` | — | *(none)* | Unannotated 4-panel shaded time-series draft sketch | **Not included** in `main.tex` / PDF |

*(Note: Commented-out LaTeX blocks in `sections/method_1.tex` L152 and `sections/method_2.tex` L21–33 also reference nonexistent files `images/syntha.drawio.pdf`, `images/ctype.pdf`, `images/mtype.pdf`, and `images/ftype.pdf`.)*

---

## Figure 1: Problem Illustration — Partially Observed Revenues (`problemsc2.drawio.pdf`)

* **PDF Location:** Section 1, p. 2 (`sections/introduction.tex` L5–11, `\label{fig:arbitconst}`).
* **Axes / Plotted Datasets / Plotted Models:** Conceptual schematic (no real dataset, no numeric ticks). Horizontal arrow labeled `Timesteps`; vertical arrow labeled `Revenue`.
* **Text & Caption Claims:**
  * Caption (p. 2): *Time series (signal) of partially observed yearly revenues (in green), grouped by metadata District, Brand and Month. We want to generate missing data under varying conditions, like C1: (District A + Brand Y), or C2: (District B + Month August).*
  * Main text (p. 2): Concatenating all district–brand combinations into a single denormalized table defines timesteps via row indices; C1 represents a contiguous missing block while C2 represents fine-grained dispersed gaps.
* **Plot-Read Observations (`read_file` on PDF p. 2 & `problemsc2.drawio.pdf`):**
  * Shows four sequential area-chart blocks along the horizontal `Timesteps` axis grouped hierarchically under `District A` (`Brand X`, `Brand Y`) and `District B` (`Brand X`, `Brand Y`).
  * A dashed-box legend at top center indicates `Data to generate`.
  * **C1** encloses the entire `District A / Brand Y` curve (shaded solid dark charcoal/black with vertical monthly stripes inside a dashed rounded rectangle).
  * **C2** points via two arrows to two narrow hatched dark-red vertical bars inside `District B / Brand X` and `District B / Brand Y` (representing a single month, August, across both brands in District B).
  * All remaining observed segments are shaded pale sage green.
  * **Visual observation:** The underlying curve shape for `Brand X` and `Brand Y` in `District A` and `District B` is a synthetic schematic silhouette with no numeric scales or Month axis labels printed on the figure itself.

---

## Figure 2 (Subfigures 2a & 2b): Autoregressive Synthesis with Sliding Windows (`subplot_1.pdf`, `subplot_2.pdf`)

* **PDF Location:** Section 1, p. 3 (`sections/introduction.tex` L35–52, `\label{fig:autoreg}`; note both subfigures share a duplicated LaTeX label `\label{fig:enter-label}` at L41 and L47).
* **Axes / Plotted Datasets / Plotted Models:** Conceptual schematic (no real dataset, no model results). X-axis: `Timestep` with ticks `0`, `5`, `10`; Y-axis: unlabeled (no ticks).
* **Text & Caption Claims:**
  * Caption (p. 3): *Autoregressive synthesis with sliding windows. (a) Signal generation Step $i$. (b) Signal generation Step $i+1$.*
  * Main text (p. 3, Challenge 3): Illustrates how autoregressive methods incur high runtime costs by generating signals sequentially using a sliding window to propagate temporal dependencies across consecutive segments.
* **Plot-Read Observations (`read_file` on PDF p. 3, `subplot_1.pdf`, `subplot_2.pdf`):**
  * Plots a rising sinusoidal green waveform over `Timestep` $\in [0, 9]$.
  * **2(a) (`subplot_1.pdf`):** Dark-gray vertical shaded band (`Step: i`) covers approximately `Timestep ∈ [2, 6]` (window width 4), highlighting the dark-green active curve segment while preceding timesteps `[0, 2]` appear faded light green.
  * **2(b) (`subplot_2.pdf`):** Previous window `Step: i` (`[2, 6]`) is shaded light gray; new window `Step: i+1` (`[5, 9]`) is shaded dark gray. Red right-arrow marks `Stride` (`2 → 5`, stride = 3); blue double-headed arrow marks `Overlap` (`[5, 6]`, overlap = 1).
  * **Visual observation:** Pure schematic; visually clarifies window width $w$, stride $s$, and overlap $w - s$.

---

## Figure 3: Diffusion Process Schematic (`fwdbckwd.drawio.pdf`)

* **PDF Location:** Section 2.1, p. 5 (`sections/background.tex` L13–19, `\label{fig:fwdbckwd}`).
* **Axes / Plotted Datasets / Plotted Models:** Conceptual schematic (no real dataset, no numeric axes).
* **Text & Caption Claims:**
  * Caption (p. 5): *Diffusion process. $\mathbf{x}_0^{(:)}$ and $\mathbf{x}_T^{(:)}$ represent the clean and fully noised time window respectively.*
  * Main text (p. 4–5): Standard DDPM forward noising (Eqs. 1–2) and reverse denoising (Eq. 3).
* **Plot-Read Observations (`read_file` on PDF p. 5 & `fwdbckwd.drawio.pdf`):**
  * Four rectangular waveform boxes arranged left-to-right: $\mathbf{x}_0^{(:)}$ (clean green sine wave, labeled `Initial signal window` on left), $\mathbf{x}_1^{(:)}$ (moderately noisy sine wave), $\mathbf{x}_2^{(:)}$ (noisier), ellipsis `...`, and $\mathbf{x}_T^{(:)}$ (pure Gaussian-like green noise, labeled `Noisy signal window` on right).
  * Top left-to-right block arrow labeled `Forward Diffusion`; bottom right-to-left block arrow labeled `Backward denoising`.

---

## Figure 4 (Subfigures 4a, 4b, 4c): Granularity of Metadata Conditions (`c.drawio.pdf`, `m.drawio.pdf`, `f.pdf`)

* **PDF Location:** Section 2.3, p. 6 (`sections/background.tex` L55–74, `\label{fig:constraintfigure}`).
* **Axes / Plotted Datasets / Plotted Models:** Conceptual illustration for Example 1 (1 year of daily sales for 3 brands A, B, C; total ~1,095 timesteps). X-axis: `Timesteps` (`0`, `200`, `400`, `600`, `800`, `1000`); Y-axis: `Signal Value` (unnumbered).
* **Text & Caption Claims:**
  * Caption (p. 6): *(a) Root (coarse-grained) $(B, *, *)$, (b) Intermediate $(*, \text{January}, *)$, and (c) Bottom level (fine-grained) $(*, *, 15)$ conditions in Example 1.*
  * Main text (p. 6, Example 1): Concatenates 365 daily sales entries per brand (`Brand A`, `Brand B`, `Brand C`) into one sequence. Root condition masks one contiguous 365-step block (`Brand B`); intermediate condition masks 3 monthly blocks (January of each brand); bottom condition masks isolated single timesteps (day 15 of each month across all 3 brands).
* **Plot-Read Observations (`read_file` on PDF p. 6, `c.drawio.pdf`, `m.drawio.pdf`, `f.pdf`):**
  * All three panels share an identical smooth black curve spanning `Timesteps` `0` to `~1095`.
  * **4(a) (`c.drawio.pdf`):** `Brand A` (`[0, ~365]`) and `Brand C` (`[~730, ~1095]`) shaded pale green (`Conditional Signal`); `Brand B` (`[~365, ~730]`) shaded dark maroon (`Signal to generate`).
  * **4(b) (`m.drawio.pdf`):** Three narrow brick-red bands near timesteps `0–31`, `365–396`, and `730–761`, annotated by magenta brackets/arrows as `January Brand A`, `January Brand B`, and `January Brand C`.
  * **4(c) (`f.pdf`):** 36 thin vertical red hairlines spaced ~30 timesteps apart across the entire `0..1095` timeline (`Day = 15` of every month for all 3 brands).
  * **Minor visual anomalies observed:**
    1. **Legend order inversion & shade mismatch:** In 4(a), `Signal to generate` is listed *above* `Conditional Signal` and rendered in dark maroon, whereas in 4(b) and 4(c), `Conditional Signal` is listed *above* `Signal to generate` and rendered in lighter brick red.
    2. **Raster/vector mixing:** Subfigures 4(a)–4(b) are DrawIO-annotated (`c.drawio.pdf`, `m.drawio.pdf`) with tiny embedded axis text compared to 4(c) (`f.pdf`), making `Timesteps` / `Signal Value` slightly misaligned in visual size across panels on PDF p. 6.

---

## Figure 5: Metadata-Conditioned Denoiser Training (`training.drawio.pdf`)

* **PDF Location:** Section 3.3, p. 9 (`sections/method_1.tex` L26–30, `\label{fig:training}`).
* **Axes / Plotted Datasets / Plotted Models:** Architecture / training schematic (no datasets, no numeric axes).
* **Text & Caption Claims:**
  * Caption (p. 9): *Metadata-conditioned denoiser training.*
  * Main text (p. 8): Extracts stride-1 windows $\mathbf{x}^{(i:i+w-1)}$ and metadata $\mathbf{a}^{(i:i+w-1)}$, forward noises to random $t$, predicts noise via $f_\theta(\mathbf{a}^{(i:i+w-1)}, \mathbf{x}_t^{(i:i+w-1)}, t)$, and updates $f_\theta$ with MSE noise loss (Algorithm 1).
* **Plot-Read Observations (`read_file` on PDF p. 9 & `training.drawio.pdf`):**
  * Shows four signal boxes top-left to top-right: $\mathbf{x}_0^{(i:i+w-1)}$ (clean sine wave), $\mathbf{x}_{t-1}^{(i:i+w-1)}$, $\mathbf{x}_t^{(i:i+w-1)}$, $\mathbf{x}_T^{(i:i+w-1)}$ (noisy).
  * Top left-to-right arrows show forward noising; bottom right-to-left arrows pass $\mathbf{x}_t^{(i:i+w-1)}$ through a pink box labeled `Denoiser f_\theta` to produce $\mathbf{x}_{t-1}^{(i:i+w-1)}$.
  * A blue box at bottom-left feeds $\mathbf{a}^{(i:i+w-1)}$ via double-line connectors into `Denoiser f_\theta` (as well as dotted reverse transitions at $t-1 \to 0$ and $T \to t$).
  * **Paper-internal terminology anomaly:** The blue box is still labeled **`Auxiliary features`**, even though the compiled text (and `revision_letter.tex` R2.O1) explicitly replaced *"auxiliary features"* with **"metadata"** throughout the paper.

---

## Figure 6: Parallel Inference Conditioning with Stitching and Self-Guidance Loss (`syntha1.drawio.png`)

* **PDF Location:** Section 4, p. 12 (`sections/method_2.tex` L3–9, `\label{fig:stitch}`).
* **Axes / Plotted Datasets / Plotted Models:** Inference pipeline schematic showing three overlapping consecutive windows $j$, $j+1$, $j+2$ at diffusion step $t \to t-1$.
* **Text & Caption Claims:**
  * Caption (p. 12): *Parallel Inference Conditioning with Stitching and Self-Guidance Loss. The denoising process flows from left to right. At each step $t$, the model receives denoised windows from step $t+1$. It then refines these using two types of gradient corrections: the self-guidance loss (in blue), computed using observed signals, and the stitching loss (in orange) on the overlaps. These corrections update the metadata-conditioned estimate before passing it to the next denoising step $t-1$.*
  * Main text (Section 3.4.3 pp. 10–11, Eqs. 4–9; Section 4 p. 12): Eq. (4) computes dirty estimate $\hat{\mathbf{x}}_{w,0}^{(j)}$ using $f_\theta$; Eq. (6) computes $\mathcal{L}_{\text{self}}^{(j)}$ on $\hat{\mathbf{x}}_{w,0}^{(j)}$ vs observed $\mathbf{x}_w^{(j)}$; Eq. (7) computes one-step unconditional estimate $\hat{\mathbf{x}}'^{(j)}_{w,t-1}$ via $f_\theta$; Eq. (8) computes $\mathcal{L}_{\text{stitch}}^{(j)}$ on the overlaps of $\hat{\mathbf{x}}'^{(j)}_{w,t-1}$ and $\hat{\mathbf{x}}'^{(j-1)}_{w,t-1}$; Eq. (9) subtracts $\eta \nabla_{\hat{\mathbf{x}}_{w,t}^{(j)}} \mathcal{L}_{\text{cond}}^{(j)}$ from $\hat{\mathbf{x}}'^{(j)}_{w,t-1}$.
* **Plot-Read Observations (`read_file` on PDF p. 12 & `syntha1.drawio.png`):**
  * Three horizontally offset rows represent overlapping windows $j$, $j+1$, and $j+2$, with pale-orange vertical shading connecting the overlapping tail of window $j$ to the head of window $j+1$ (and similarly $j+1$ to $j+2$, plus window $j-1$ above $j$).
  * Left side of each row shows a `Conditional signal` box (green curve with solid black masked bars indicating missing regions) next to the noisy current window $\hat{\mathbf{x}}_{w,t}^{(j)}$.
  * Blue dashed double-headed arrows link `Conditional signal` and $\hat{\mathbf{x}}_{w,t}^{(j)}$ to a blue box $-\nabla \mathcal{L}_{\text{self}}^{(j)}$, which routes into a circle `+` node located *after* `Denoiser f_\theta` (fed by $\mathbf{a}_w^{(j)}$ and $\hat{\mathbf{x}}_{w,t}^{(j)}$).
  * Orange dashed double-headed arrows link adjacent orange-shaded overlap regions of $\hat{\mathbf{x}}_{w,t}^{(j)}$ and $\hat{\mathbf{x}}_{w,t}^{(j+1)}$ to an orange box $-\nabla \mathcal{L}_{\text{stitch}}^{(j+1)}$, which also routes into the `+` node after `Denoiser f_\theta` to produce `Corrected signal` $\hat{\mathbf{x}}_{w,t-1}^{(j)}$, with dotted vertical arrows on the right highlighting `Stitched overlaps`.
  * **Diagram-vs-Equation Discrepancy:** In `syntha1.drawio.png`, both $-\nabla \mathcal{L}_{\text{self}}$ and $-\nabla \mathcal{L}_{\text{stitch}}$ originate directly from the **pre-denoiser noisy states** $\hat{\mathbf{x}}_{w,t}^{(j)}$ (matching the older uncompiled draft `sections/method.tex` L145, which defined $\mathcal{L}_{\text{stitch}}$ on $\hat{\mathbf{x}}_{w,t}$!), whereas compiled Section 3.4.3 Eq. (6) computes $\mathcal{L}_{\text{self}}$ from the post-denoiser Tweedie estimate $\hat{\mathbf{x}}_{w,0}^{(j)}$ (Eq. 4) and Eq. (8) computes $\mathcal{L}_{\text{stitch}}$ from the **post-denoiser unconditional step** $\hat{\mathbf{x}}'^{(j)}_{w,t-1}$ (Eq. 7).
  * **Minor visual detail:** The guidance strength $\eta$ does not appear on the gradient arrows entering `+`.

---

## Figure 7 (Subfigures 7a & 7b): Empirical Visual Assessment on BeijingAirQuality (`BQ`)

* **PDF Location:** Section 6, p. 22 (`sections/relatedwork.tex` L9–26, `\label{fig:quality}`; referenced from Section 5.8, p. 21).
* **Source Files:**
  * **Figure 7(a):** `images/acfplotBeijingAirQuality_wavestitch_grad_simplecoeff.pdf` (`\label{fig:acfbeijing}`).
  * **Figure 7(b):** `images/crosscorrplotBeijingAirQuality_wavestitch_grad_simplecoeff.pdf` (`\label{fig:crosscorrbeijing}`).
* **Plotted Dataset & Models:**
  * Dataset: **BeijingAirQuality (`BQ`)** — 11 channels (test sequence length `8496`, year `2017`).
  * Rows (tasks): **`R`** `(2017, *, *, *, *)`, **`I`** `(2017, *, 2, *, *)`, **`B`** `(2017, *, *, *, 11)`.
  * Columns (4 models/references): **`Real`**, **`WaveStitch`**, **`TSDiff`**, **`TimeWeaver`**. *(Omits `SSSD`, `TimeAutoDiff`, and `TimeGAN` despite all three appearing in Tables 3–5!)*
* **Axes & Missing Plot Elements:**
  * **7(a) (3×4 grid of line plots):** X-axis = lag (`0` to `100`, only ticks `0` and `100` labeled on bottom row; no axis title); Y-axis = autocorrelation (`0` and `1` labeled on left column, visual range approximately `[-0.55, 1.05]`; no axis title); 11 colored curves corresponding to the 11 BQ channels (**no channel legend**).
  * **7(b) (3×4 grid of 11×11 heatmaps):** Pairwise channel Pearson correlation matrix (diverging blue–white–red colormap, red diagonal = `+1.0`; **no channel labels on axes and no colorbar/numeric scale**).
* **Text & Caption Claims (Section 5.8, p. 21 & Caption, p. 22):**
  * Caption (p. 22): *Autocorrelation (up to 100 lags), and Cross-feature Correlations for BQ for R, I, and B tasks.*
  * Main text (Section 5.8, p. 21): States that methods conditioning on observed signals (`TSDiff` and `WaveStitch`) better resemble ground-truth signals under finer-grained tasks (`B`), whereas `TimeWeaver` performs significantly worse on bottom-level tasks because it ignores observed signals; cross-feature correlations (Fig. 7b) further highlight `WaveStitch` and `TSDiff` preserving inter-feature dependencies on fine-grained tasks.
  * *(Note: Fig. 7 caption is the ONLY place in the compiled PDF stating the lag count **"up to 100 lags"** for ACF — Section 5.1 Eq. 10 leaves $G$ unspecified for Table 4.)*
* **Plot-Read Observations (`read_file` on high-res PDFs `acfplotBeijingAirQuality_wavestitch_grad_simplecoeff.pdf` & `crosscorrplotBeijingAirQuality_wavestitch_grad_simplecoeff.pdf`):**
  1. **Figure 7(b) — CRITICAL NaN / Constant-Channel Anomaly on `WaveStitch` Row `I` AND All Models Row `B`:**
     * Every heatmap in Fig. 7(b) is an **11×11** grid (matching BQ's 11 channels).
     * In **Row `B`**, **channel 10** (10th row and 10th column, 1-indexed — second-to-last row/column, leaving only the red diagonal cell `(10,10)` visible!) is rendered as a **completely blank white stripe (NaN Pearson correlation due to zero variance, almost certainly the `RAIN` channel)** in **ALL 4 panels** (`Real`, `WaveStitch`, `TSDiff`, `TimeWeaver`).
     * Crucially, in **Row `I` (`Month = 2`, February 2017)**, **`Real`**, **`TSDiff`**, and **`TimeWeaver`** ALL have populated colored correlation cells in row 10 / column 10 — **ONLY `WaveStitch (I)` has an all-white (NaN) stripe across row 10 and column 10** (with only the `(10,10)` diagonal red square)! This reveals that on BQ task `I`, `WaveStitch` collapsed channel 10 to a constant (zero-variance) output while `Real`, `TSDiff`, and `TimeWeaver` retained non-zero variance. The paper never mentions this NaN channel or how NaN entries are handled when averaging pairwise correlation differences for `x-Corr` in Table 5! *(Notably, the unused legacy asset `crosscorrplotBeijingAirQuality.pdf` does **not** exhibit this white stripe on `WaveStitch (I)`.)*
  2. **Figure 7(a) — Row `R` (`Real` vs. `WaveStitch` vs. `TSDiff` vs. `TimeWeaver`):**
     * `Real (R)` shows slow decay across most channels from `1.0` toward `0.0–0.4` with one prominent pink/magenta diurnal oscillating channel (period ~24 lags, peaks ~0.70, 0.58, 0.48, 0.43) and one cyan channel dropping immediately to `~0.0` (consistent with sparse `RAIN`).
     * `WaveStitch (R)` and `TimeWeaver (R)` exhibit **strikingly similar, overly regular 24-hour sinusoidal oscillations** across multiple channels (peaks near lags 24, 48, 72, 96; brown/pink troughs reaching `~-0.4` vs `Real`'s shallower troughs), with `WaveStitch (R)` having slightly higher initial-lag persistence (`lags 1–30`) matching its slightly lower Table 4 ACD (`0.127` vs `TimeWeaver` `0.154`).
     * `TSDiff (R)` displays severe spurious **~30–35-lag / half-cycle oscillations** across nearly all channels plunging down to `~-0.55`, matching its much worse Table 4 ACD (`0.284`).
  3. **Figure 7(a) — Row `I` (`Month = 2`):**
     * `Real (I)` shows strong pink diurnal oscillation (`~-0.50` to `+0.70`) while most other channels decay smoothly toward `0.0–0.3` with a broad secondary hump around lag `75–85`.
     * `WaveStitch (I)` and `TimeWeaver (I)` again appear visually very close to their respective `R` panels (regular 24-lag oscillations on multiple channels; Table 4 ACD: `TimeWeaver = 0.104` beats `WaveStitch = 0.116`, corroborating that `WaveStitch` does not beat `TimeWeaver` on `BQ (I)` ACD).
     * `TSDiff (I)` shows damped, phase-distorted oscillations around `0.0` (Table 4 ACD `0.171`).
  4. **Figure 7(a) — Row `B` (`Hour = 11`):**
     * `Real (B)` exhibits rapid short-period fluctuations around `0.0` (`±0.4`) punctuated by a **massive sharp spike near `ACF ≈ 0.95–1.00` at lag `~59`**. Because BQ 2017 runs Jan 1–Feb 28 (`31 + 28 = 59` days per station) and rows are grouped as `Year, Station, Month, Day, Hour`, extracting `Hour = 11` yields 59 timesteps per station concatenated across 6 stations — so lag `59` correlates the exact same day across adjacent Beijing stations!
     * Both `WaveStitch (B)` and `TSDiff (B)` closely reproduce both the short-lag oscillations and the sharp lag-59 inter-station spike (`ACF ≈ 0.95–1.00` for WaveStitch, `~0.90–0.95` for TSDiff; Table 4 ACD: `0.020` vs `0.025`).
     * `TimeWeaver (B)` completely fails to capture the high-frequency structure and lag-59 spike, instead producing smooth monotonic decay from `1.0` to `~0.0` over lags `0–40` (Table 4 ACD `0.265`), visually validating the text claim on `B` tasks.
  5. **Figure 7(b) — Heatmap Visual Comparison vs. Table 5:**
     * Row `R`: `Real`, `WaveStitch`, and `TimeWeaver` preserve the top-left 4×4 red positive-correlation block and mid-diagonal negative blue blocks (`Table 5 x-Corr`: `TimeWeaver = 0.156`, `WaveStitch = 0.156`, tied best), whereas `TSDiff` washes out the top-left block (`0.178`).
     * Row `I`: `WaveStitch` preserves the top-left red block better than `TSDiff` (aside from its anomalous blank NaN channel-10 stripe!), while `Table 5` reports a tie (`TSDiff = 0.187`, `WaveStitch = 0.187`, `TimeWeaver = 0.191`).
     * Row `B`: `Real`, `WaveStitch`, and `TSDiff` are visually nearly indistinguishable (`Table 5`: `WaveStitch = 0.038`, `TSDiff = 0.047`; note omitted `SSSD` is actually best at `0.019`), whereas `TimeWeaver (B)` strongly underestimates the top-left block and flips off-diagonal correlations (`0.285`).

---

## Uncompiled Appendix Figures & Unused Image Assets (Not in `2503.06231v3.pdf`)

All 13 remaining files in `tex_src/images/` were directly inspected via `read_file`:

1. **`repainting.drawio.pdf`** *(Uncompiled Appendix A, `sections/appendix.tex` L12–16, `\label{fig:repaintingrp}`)*:
   * Four-step cyclic diagram of RePaint-based WaveStitch: `(1) Forward noise conditional parts t steps` (yellow-shaded observed regions in $\hat{\mathbf{x}}_t^{(i:i+w-1)}$) → `(2) Denoiser f_\theta` fed by `Auxiliary features` → `(3) Re-introduce conditional parts` → `(4) To next denoising step` producing $\hat{\mathbf{x}}_{t-1}^{(i:i+w-1)}$.
2. **`stitch.drawio.pdf`** *(Uncompiled Appendix A, `sections/appendix.tex` L17–21, `\label{fig:stitchrp}`)*:
   * Three stacked overlapping windows showing RePaint-based **hard overwrite stitching** (blue/red dashed curved arrows directly copying the tail of window $j-1$ over the head of window $j$ during `Denoising step t`), progressing right to `Stitched windows` and `Fully denoised windows` annotated with `Stride` and `Window size: w`.
3. **`acfplotBeijingAirQuality.pdf` & `crosscorrplotBeijingAirQuality.pdf`** *(Unused empirical BQ plots — earlier pre-gradient/RePaint WaveStitch version)*:
   * Identical layout to Figure 7(a)–(b) (`Real`, `WaveStitch`, `TSDiff`, `TimeWeaver` across `R`/`I`/`B`). Notably, in `crosscorrplotBeijingAirQuality.pdf`, **`WaveStitch (I)` does NOT have the blank NaN white stripe on channel 10**, showing that the constant-channel-10 collapse on `BQ (I)` was introduced specifically in the final gradient-guidance `wavestitch_grad_simplecoeff` version compiled as Figure 7(b).
4. **`acfplotPanamaEnergy.pdf` & `crosscorrplotPanamaEnergy.pdf`** *(Unused empirical PanamaEnergy `PE` plots — never compiled)*:
   * 3×4 ACF grid (lags 0–100) and 3×4 4×4 cross-correlation heatmap grid for `PE` (`Real`, `WaveStitch`, `TSDiff`, `TimeWeaver` across `R`/`I`/`B`). Visually shows 4 distinct channels (blue, orange, green, red) with strong diurnal periodicity on `B` (`City = San`, ~24-lag cycle cleanly matched by `WaveStitch`, partially degraded by `TSDiff`, and badly collapsed on red/orange/green channels by `TimeWeaver`), while `Real (R)` and `Real (I)` show rapid high-frequency oscillations across concatenated cities (`~3`-step city interleaving) that `WaveStitch` captures better than `TSDiff` and `TimeWeaver`.
5. **`syntha1.drawio.pdf`** *(Unused PDF version of Figure 6)*:
   * Earlier draft of Figure 6 lacking `-∇` signs and `+` combiner nodes, placing `Denoiser f_\theta` on the *left* of the noisy windows, and containing a label typo (`\mathcal{L}_{\text{self}}^{(j+1)}` repeated on row $j+2$).
6. **`problemsc.drawio.pdf`, `problemsc1.drawio.pdf`, `problemscen.drawio.pdf`, `c.pdf`, `m.pdf`, `Figure_1.png`** *(Unused legacy drafts)*:
   * Earlier design iterations of Figure 1 (`problemsc.drawio.pdf` with explicit table columns `District, Brand, Date, Quarter, Revenue`; `problemsc1.drawio.pdf` vertical layout; `problemscen.drawio.pdf` showing an explicit hierarchy tree for `District A`), unannotated base plots of Figure 4 (`c.pdf`, `m.pdf`), and a rough 4-panel shaded time-series sketch (`Figure_1.png`).
