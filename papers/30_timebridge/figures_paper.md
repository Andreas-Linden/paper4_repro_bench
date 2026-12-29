# Figures Inventory — Paper #30: TimeBridge (`arXiv:2408.06672v3`)

**Source:** Local arXiv `2408.06672.pdf` (12 pages, v3 dated `2025-12-24`) and `tex/figures/` (19 image files total: 13 PDFs + 6 PNGs).  
**Epistemic boundary:** All captions, text claims, visual inspections, and vector-calibrated plot-read values are extracted strictly from local paper files (`2408.06672.pdf`, `tex/main.tex`, and `tex/figures/*`). Zero external repositories or web resources were consulted during Stage 1.

---

## Summary Table of All 6 Compiled Figures (Covering 19 / 19 Disk Assets; 0 Unused, 0 Missing)

| Compiled Figure | Source File(s) (`tex/figures/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `figure1_final.pdf` (1 file) | p. 1 | `fig:method` | Conceptual framework & prior-selection schematic | Compiled |
| **Figure 2** | `plot_acc_time.pdf` (1 file) | p. 2 | `fig:acc_time` | **Empirical 4-axis grouped bar chart** (Uncond C-FID, Trend C-FID, Imputation MSE, Sampling Time) | Compiled |
| **Figure 3** | `toy_{uncond,trend_linear,trend_poly,fixed,masking}.pdf` (5 files) | p. 4 | `fig:situation22` (`fig:toy_*`) | Conceptual time-series generation scenarios (5 panels) | Compiled |
| **Figure 4** | `{sines,mujoco,etth,stock,energy,fmri}_tsne.png` (6 files) | p. 7 | `fig:visualization-tsne` (`fig:sub-*`) | Empirical 2D t-SNE scatter grid (all 6 datasets) | Compiled |
| **Figure 5** | `path_{linear,trend-poly,impt,impt_1}.pdf` (4 files) | p. 9 | `fig:path` (`fig:path_a`, `fig:path_b`) | Qualitative reverse-bridge sampling trajectories on ETTh (prior $x_T \to$ sample $x_0$) | Compiled |
| **Figure 6** | `{etth,energy}_imputation.pdf` (2 files) | p. 9 | `fig:visualization` (`fig:etth_imputation`, `fig:energy_imputation`) | Qualitative imputation trajectories on ETTh & Energy (TimeBridge vs Diffusion-TS) | Compiled |

*Asset completeness check:* All 19 image files present in `tex/figures/` are actively included via `\includegraphics` in `tex/main.tex` with exact case-sensitive filename matches (`0` unused files, `0` commented-out figures, `0` missing files).

---

## Figure 1: TimeBridge Framework Overview (`figure1_final.pdf`)

* **PDF Location:** Section 1 (Introduction), p. 1 (`main.tex` L202–208, `\label{fig:method}`).
* **Axes / Plotted Datasets / Plotted Models:** Conceptual schematic (no numeric axes or named dataset).
* **Caption & Text Claims:**
  * Caption (p. 1): *"Illustration of the proposed time series diffusion bridge framework enabling various prior selections."*
  * Section 1 (p. 2): Illustrates TimeBridge connecting flexible data-driven priors to data distributions across unconditional, trend-conditioned, and missing-value imputation scenarios.
* **Plot-Read Observations (`read_file` on `pages/page-01.png` & `tex/figures/figure1_final.pdf`):**
  * Left column shows 3 blue-bordered prior boxes (`Uncond`: noisy trajectory; `Trend`: smooth decreasing-to-rising spline; `Interpolation`: piecewise-linear interpolated segments across two shaded missing regions) feeding via arrows into a blue vertical block labeled `"Data-Driven Bridge Prior Selection"` → `"Prior X_T"`.
  * Center depicts stochastic bridge sample paths flowing rightward from a multimodal blue density at `Prior X_T` to an orange bimodal density at `Data X_0`, with an embedded miniature 8-frame strip below reproducing the linear-trend evolution from `path_linear.pdf` (Figure 5a).
  * Right column shows 3 orange-bordered output boxes (`Unconditional`, `Cond (Trend)` with dashed blue trend guide, `Cond (Missing)` with preserved observed points and orange imputed segments inside the two shaded gaps).
* **Scientific Claim:** Visually summarizes TimeBridge's unified bridge paradigm mapping task-tailored priors (empirical/GP, trend, linear interpolation) directly to data trajectories.

---

## Figure 2: Multi-Task Accuracy & Sampling Time Comparison (`plot_acc_time.pdf`)

* **PDF Location:** Section 1 (Introduction), p. 2 (`main.tex` L255–261, `\label{fig:acc_time}`).
* **Layout & Axes:** Single grouped bar chart with **3 model groups** on X-axis (`SSSD (DiffTime)`, `Diffusion-TS`, `TimeBridge`) and **4 independent Y-axes** (3 stacked on the left, 1 on the right):
  1. Far-left dark green (`Uncond`): `Unconditional, Context-FID` (`0.00` to `0.30`).
  2. Mid-left teal (`Trend`): `Trend conditional, Context-FID score` (`0.000` to `0.030`).
  3. Inner-left light blue (`Imputation`): `Imputation, Mean Squared Error (MSE)` (`0.0` to `1.4`; top axis frame reaches `1.50`).
  4. Right hatched magenta (`Time`): `Sampling time (ms / example)` (`0` to `30`).
* **Caption & Text Claims:**
  * Caption (p. 2): *"Performance measures (lower is better) on different tasks and sampling time (lower is better) of time series diffusion models. The proposed TimeBridge achieves both generalization in various tasks and sampling efficiency."*
  * Section 1 (p. 2): Claims TimeBridge achieves higher accuracy in both unconditional and conditional tasks across various datasets and faster sampling than standard diffusion baselines.
* **Plot-Read Observations (`read_file` on `pages/page-02.png` & `tex/figures/plot_acc_time.pdf` + Exact Vector Calibration of PDF Stream 0):**
  * Extracting exact bar rectangles and tick coordinates from `plot_acc_time.pdf` Stream 0 (`y_bottom = 44.440`, `plot_height = 364.520` for axes 1/2/4; `y = 44.440..384.6587` over ticks `0.0..1.4` → exact axis top `1.5000` for axis 3) yields exact bar values matching paper tables to 4 decimal places:

| Metric / Bar Series | Axis Range | `SSSD (DiffTime)` | `Diffusion-TS` | `TimeBridge` | Exact Paper Table Provenance |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Uncond (Context-FID)** | `0.00 – 0.30` | **`0.2250`** | **`0.0860`** | **`0.0510`** | Table 2 (`tab:main`) 6-dataset Average: `DiffTime†` (`0.225`), `Diffusion-TS` (`0.086`), **`TimeBridge-GP`** (`0.051`, NOT `TimeBridge` `0.059`!) |
| **Trend (Context-FID)** | `0.000 – 0.030` | **`0.0225`** | **`0.0039`** | **`0.0027`** | Table 4 (`tab:main-trend`) 6-setting Average (ETTh+Energy): `SSSD` (`0.0225`), `Diffusion-TS` (`0.0039`), `TimeBridge` (`0.0027`) |
| **Imputation (MSE)** | `0.0 – 1.50` | **`1.1633`** | **`0.5100`** | **`0.3500`** | Table 5 (`tab:main-mujoco`) MuJoCo mean across `70/80/90%` (`× 1e-3`, unit omitted!): `SSSD` (`(0.59+1.00+1.90)/3=1.1633`), `Diffusion-TS` (`0.5100`), `TimeBridge` (`0.3500`) |
| **Time (`ms / example`)** | `0 – 30` | **`25.8000`** | **`5.0080`** | **`1.4260`** | Commented-out `tab:comp` (`main.tex` L1031–1033) ETTh BS=512: `Diffusion-TS` (`NFE=500`, `5.008 ms`), `TimeBridge` (`NFE=119`, `1.426 ms`); `SSSD` (`25.80 ms`) unreported in any table |

  * **Key Discrepancies & Omissions Observed Directly from Plot:**
    1. **Model conflation:** Bar group `"SSSD (DiffTime)"` combines `DiffTime†` (Uncond, copied from Diffusion-TS Table 1) with `SSSD` (Trend & Imputation), while `"TimeBridge"` plots **`TimeBridge-GP`** (`0.051`) for Uncond rather than plain `TimeBridge` (`0.059`).
    2. **Omitted unit & heterogeneous dataset scopes:** The Imputation MSE axis omits its `× 1e-3` scale factor and does not disclose that it averages **MuJoCo** only (Table 5), whereas Uncond averages 6 datasets (Table 2), Trend averages ETTh + Energy (Table 4), and Time measures **ETTh** only (commented-out `tab:comp`, batch size 512).
    3. **Visual scale normalization:** Putting four unrelated axes on identical bar heights makes `SSSD (DiffTime)`'s 4 bars look almost equal in height (~75%–86% of frame), exaggerating visual uniformity across completely different units.
* **Scientific Claim:** Summary hero visual arguing TimeBridge Pareto-dominates `SSSD/DiffTime` and `Diffusion-TS` simultaneously in accuracy and sampling speed (`3.5×` faster than Diffusion-TS, `18.1×` faster than SSSD).

---

## Figure 3: Time Series Generation Scenarios (`toy_{uncond,trend_linear,trend_poly,fixed,masking}.pdf`)

* **PDF Location:** Section 3.1 (Scenarios), p. 4 (`main.tex` L336–367, `\label{fig:situation22}`).
* **Layout & Axes:** 1 × 5 horizontal row of square subplots (`Time` vs `Value`, no numeric axis ticks; dashed gridlines): `(a) Unconditional`, `(b) Linear trend`, `(c) Polynomial trend`, `(d) Fixed point`, `(e) Missing value`.
* **Caption & Text Claims:**
  * Caption (p. 4): *"Illustration of time series generation situations under various conditions."*
  * Section 3.1 (p. 3): Distinguishes unconditional generation, soft trend constraints (linear, polynomial), and hard constraints (fixed points, missing values/imputation).
* **Plot-Read Observations (`read_file` on `pages/page-04.png` & all 5 `tex/figures/toy_*.pdf` files):**
  * Each subplot displays a 24-point discrete trajectory (`t = 0..23`, 24 markers/vertices):
    * `(a) Unconditional`: Blue connected markers (`Data`) with sharp spikes and swings.
    * `(b) Linear trend`: Blue `Data` with one deep negative outlier around `t = 16` overlaid by a gently downward-sloping straight orange `Trend` line.
    * `(c) Polynomial trend`: Blue `Data` declining then turning upward, overlaid by a smooth cubic/polynomial orange `Trend` curve.
    * `(d) Fixed point`: Blue `Data` line with exactly **2 orange circular markers** (`Fixed value`) pinned at the start (`t = 0`) and end (`t = 23`) endpoints. *(Note: No empirical experiment in Section 6 evaluates start/end fixed-point generation!)*
    * `(e) Missing value`: Dashed blue `Data` with two contiguous peach-shaded regions labeled `Masking` (spanning `t = 1..8` and `t = 14..21`, containing orange solid markers — visually inverting the legend intuition slightly since orange shaded regions represent the masked segments).
* **Scientific Claim:** Visually taxonomizes the five generative conditioning modes targeted by TimeBridge's prior design.

---

## Figure 4: Unconditional Generation t-SNE Visualizations (`{sines,mujoco,etth,stock,energy,fmri}_tsne.png`)

* **PDF Location:** Section 6.2 (Unconditional Generation), p. 7 (`main.tex` L756–791, `\label{fig:visualization-tsne}`).
* **Layout & Axes:** 2 × 3 grid of 2D t-SNE scatter plots (Red = original data; Blue = synthetic data): `(a) Sines`, `(b) Mujoco` (spelled lowercase `j`), `(c) ETTh`, `(d) Stocks`, `(e) Energy`, `(f) fMRI`.
* **Caption & Text Claims:**
  * Caption (p. 7): *"Visualization on t-SNE. Red and blue indicate original and synthetic data, respectively."*
  * Section 6.2 (p. 7): Claims red original and blue synthetic points overlap across almost all datasets and closely approximate complex distributions such as `Stocks` and `Energy`. *(Note: Caption and prose do NOT specify whether Figure 4 plots `TimeBridge` or `TimeBridge-GP`, nor window length `W=24` vs `W=64`, nor any baseline comparison!)*
* **Plot-Read Observations (`read_file` on `pages/page-07.png` & all 6 full-resolution `tex/figures/*_tsne.png` files):**
  * **`(a) Sines`** (`x ∈ [-17, 17]`, `y ∈ [-11, 11]`): Circular red/blue intermixed cloud with two small horned cusps at top-left (`(-10, 10)`) and top-right (`(10, 10)`). Notice a concentrated pure-blue streak along the upper edge of the top-right horn (`(10, 10)`).
  * **`(b) Mujoco`** (`x ∈ [-17, 17]`, `y ∈ [-13, 12]`): Uniform oval red/blue intermixing across full support.
  * **`(c) ETTh`** (`x ∈ [-14, 14]`, `y ∈ [-10, 10]`): Dense overlapping oval; minor thin red filament protruding to `(-13, 0)` with a tiny blue tip dot.
  * **`(d) Stocks`** (`x ∈ [-16, 14]`, `y ∈ [-11, 10]`): Intricate winding 1D manifold loops/ribbons. Blue follows the main manifold loops well, though several thin red loops on the right (`x ∈ [3, 12]`, e.g., top-right tip `(10, 8.5)` and inner red rings) show noticeable blue scatter/broadening off the exact red curve, plus a small off-manifold blue clump near `(8.5, -8)`.
  * **`(e) Energy`** (`x ∈ [-14, 15]`, `y ∈ [-3.2, 3.0]`): **Distinct anomaly visible at full resolution!** While the central cloud (`x ∈ [-8, 8], y ∈ [-3, 2.8]`) mixes red and blue well, two ultra-dense pure-blue horizontal tails/wings protrude horizontally along `y ≈ 0` to `x = -13` and `x = +14` (with a blue bump at `x ≈ 10.5, y ≈ 0.2`), visibly thicker in blue than red — consistent with TimeBridge's higher Energy Discriminative score (`0.165–0.167` vs Diffusion-TS `0.126` in Table 2).
  * **`(f) fMRI`** (`x ∈ [-24, 24]`, `y ∈ [-23, 22]`): Broad isotropic circular cloud with uniform red/blue mixing.
* **Scientific Claim:** Qualitative visual support for TimeBridge's unconditional distributional coverage on the 6 benchmark datasets (without side-by-side baseline t-SNE panels).

---

## Figure 5: Reverse-Bridge Sampling Paths on ETTh (`path_{linear,trend-poly,impt,impt_1}.pdf`)

* **PDF Location:** Section 6.3–6.4, p. 9 (`main.tex` L807–829, `\label{fig:path}`).
* **Layout & Axes:** 2 subfigures, each stacking 2 rows × 8 sequential snapshot frames from left (`Prior x_T`) to right (`Sample x_0`), without numeric axis ticks:
  * `(a) Trend-conditioned sampling` (`path_linear.pdf` top row; `path_trend-poly.pdf` bottom row): Two colored features/trajectories (red and blue solid median/mean lines with translucent shaded uncertainty bands).
  * `(b) Point-preserving imputation` (`path_impt.pdf` top row; `path_impt_1.pdf` bottom row): Green ground-truth line, green circular dots = observed points, red solid line + pink shaded band = TimeBridge intermediate and final imputed samples.
* **Caption & Text Claims:**
  * Caption (p. 9): *"Illustration of sampling path from (Left) prior to (Right) data samples on the ETTh. (a) Sampling of TimeBridge by applying the two pair-wise trends (red/blue) as priors. (b) Imputation (red) of TimeBridge with point-preserving sampling using observed values (dots) of truth (green)."*
  * Sections 6.3–6.4 (pp. 7–8): Demonstrates smooth scale-preserving translation from trend or linear-spline prior directly to realistic ETTh trajectories while preserving observed points.
* **Plot-Read Observations (`read_file` on `pages/page-09.png` & all 4 `tex/figures/path_*.pdf` files):**
  * **Panel (a) Top (`path_linear.pdf`):** Leftmost `Prior x_T` shows two crossing straight lines (blue sloping gently upward, red gently downward). Frame 2 injects high-variance bridge noise (wide jagged red/blue bands), then frames 3–8 progressively denoise into two smooth wavy trajectories whose final shapes (`Sample x_0`) stay anchored around the overall linear directions (blue high on right, red dipping deeply in the middle) while still carrying wide shaded inter-sample variance bands.
  * **Panel (a) Bottom (`path_trend-poly.pdf`):** Leftmost `Prior x_T` shows a smooth upward red curve and a U-shaped cubic blue curve. Frames 2–8 expand into stochastic noise and contract toward smooth realizations following the polynomial trajectories, with overlapping shaded bands.
  * **Panel (b) Top (`path_impt.pdf`) & Bottom (`path_impt_1.pdf`):**
    * Frame 1 (`Prior x_T`) clearly shows **piecewise linear interpolation** connecting the observed green circles and **constant horizontal clamping** before the first observation (visible as flat horizontal red line at far left of `path_impt.pdf` and far left/right of `path_impt_1.pdf`), exactly matching Equation (20).
    * **Critical visual verification of point-preserving sampling:** Across frames 2–7, intermediate noise (pink shading and jagged red line) is injected ONLY inside unobserved gaps while remaining **strictly pinned (zero variance)** at every observed green dot! By Frame 8 (`Sample x_0`), the red imputed trajectory tracks the multi-peak green ground-truth ETTh waveforms closely, though it visibly under-predicts the extreme top-left peak before the first observation in `path_impt.pdf` (where no prior anchor exists on the left boundary).
* **Scientific Claim:** Qualitatively verifies bridge transport from scale-aligned trend/spline priors and confirms zero-noise pinning of observed entries during point-preserving reverse sampling.

---

## Figure 6: Qualitative Imputation Comparison on ETTh & Energy (`{etth,energy}_imputation.pdf`)

* **PDF Location:** Section 6.4 (Imputation with Fixed Masks), p. 9 (`main.tex` L831–851, `\label{fig:visualization}`).
* **Layout & Axes:** 2 subfigures, each with 2 side-by-side univariate trajectory panels (`X = 0..47`, i.e., `W = 48` time steps; `Y =` feature values):
  * `(a) ETTh Imputation` (`etth_imputation.pdf`): Left panel `Y ∈ [0.42, 0.64]`, Right panel `Y ∈ [0.38, 0.54]`.
  * `(b) Energy Imputation` (`energy_imputation.pdf`): Left panel `Y ∈ [0.015, 0.070]`, Right panel `Y ∈ [0.02, 0.38]`.
  * Legend (shown only in bottom-right Energy panel): Dashed green = `True` (plus large solid green dots = observed timestamps), gray line + shading = `Diffusion-TS`, red line + pink shading = `TimeBridge`.
* **Caption & Text Claims:**
  * Caption (p. 9): *"Visualization of imputation on (a) ETTh and (b) Energy dataset. The green dotted lines and circles denote true and observed values with their intervals, respectively."* *(Note: Caption states "green dotted lines" though legend draws green dashed lines, and says "observed values with their intervals" though the intervals belong to the red/gray model predictions!)*
  * Section 6.4 (p. 8): Visually supports Table 6 showing TimeBridge tracks ground truth more closely with tighter uncertainty intervals than Diffusion-TS.
* **Plot-Read Observations (`read_file` on `pages/page-09.png` & `tex/figures/{etth,energy}_imputation.pdf`):**
  * **CRITICAL SCALE OBSERVATION vs TABLE 6:** Every single panel of Figure 6 is plotted on **`[0, 1]` normalized coordinates** (`ETTh`: `0.38–0.64`; `Energy`: `0.02–0.38`), **directly contrasting with Table 6**, where `Energy` MSE spans **`12.03–199.38`** and `ETTh` MSE spans **`0.146–0.774`** (unnormalized raw physical scale, impossible on `[0, 1]`!).
  * **Observed point density:** Counting green dots across the 48-step window shows ~14–16 observed points in `(a)` left (~67% missing), ~8 observed points in `(a)` right (~83% missing), ~10 observed points in `(b)` left (~79% missing), and ~11 observed points in `(b)` right (~77% missing) — consistent with geometric block masking near `75%` missingness (though missing ratio is not stated in the caption!).
  * **Visual quality comparison:**
    * On `(a) ETTh`, red `TimeBridge` closely follows both sharp peaks (`t ≈ 7` at `0.60`, `t ≈ 26` at `0.62`) and troughs (`t ≈ 46` at `0.43`), whereas gray `Diffusion-TS` oversmooths the `t ≈ 7` peak (`0.54` vs `0.60`), creates a spurious lag peak at `t ≈ 31`, and misses the trough at `t ≈ 45`.
    * On `(b) Energy`, left panel shows `Diffusion-TS` collapsing nearly flat around `0.035` between `t = 15..45`, whereas `TimeBridge` tracks oscillatory swings between `0.02` and `0.05`. Right panel shows `Diffusion-TS` producing a massive gray uncertainty spike reaching `~0.38` at `t ≈ 12` (true value `~0.14`), whereas `TimeBridge` tracks the peak tightly around `0.13` with minimal variance.
* **Scientific Claim:** Qualitatively illustrates TimeBridge's sharper peak recovery and dramatically tighter predictive uncertainty compared to Diffusion-TS Langevin imputation on `W = 48` ETTh and Energy windows.
