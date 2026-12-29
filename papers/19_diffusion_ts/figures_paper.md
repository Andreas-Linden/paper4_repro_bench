# Figures Inventory — Paper #19: Diffusion-TS (`arXiv:2403.01742v3`)

**Source:** Local arXiv `2403.01742v3.pdf` (30 pages) and `tex_src/Figures/` (187 PDF image files total).  
**Epistemic boundary:** All captions, text claims, visual inspections, and vector-calibrated plot-read values are extracted strictly from local paper files (`2403.01742v3.pdf`, `tex_src/main.tex`, and `tex_src/Figures/**/*.pdf`). No external repository or web resource was consulted.

---

## Summary Table of All 19 Compiled Figures (Covering 146 Unique Image Assets / 148 `\includegraphics` Calls) + Unused Assets

| Compiled Figure | Source PDF File(s) (`tex_src/Figures/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `Diffusion.pdf` (1 file) | p. 3 | `fig_1` | Diffusion process & decomposition schematic | Compiled |
| **Figure 2** | `Model.pdf` (1 file) | p. 5 | `fig1` | Deep decomposition decoder schematic | Compiled |
| **Figure 3** | `{Input,Origin,Reconstruction,Trend,Season}_{Sine,Stock,ETTh}.pdf` (15 files) | p. 6 | `fig_3` | Qualitative reconstruction & trend/season decomposition | Compiled |
| **Figure 4** | `{DTS,TimeGAN}_{ETTh,Energy}_{TSNE,Kernel}.pdf` (8 files) | p. 7 | `fig_4` | Empirical t-SNE scatter & KDE plots (ETTh, Energy) | Compiled |
| **Figure 5** | `{etth,energy}_{imputation,forecasting}_{1,2}.pdf` (8 files) | p. 8 | `fig_5` | Conditional imputation & forecasting trajectories (Diffusion-TS vs CSDI) | Compiled |
| **Figure 6** | `ETTh_{Imputation,Forecasting}_Error.pdf`, `Energy_{Imputation,Forecasting}_Error.pdf` (4 files; case mismatch in LaTeX on Energy) | p. 8 | `fig_7` | **Empirical MSE line plots** (imputation & forecasting, 4 methods, 5 runs) | Compiled |
| **Figure 7** | `{DTS,TimeGAN}_{ETTh,Etth}_TSNE{,_64,_128,_256}.pdf` (8 files; 2 reused from Fig. 4; 2 case mismatches in LaTeX) | p. 16 | `fig:4` | Empirical t-SNE scatter across lengths 24, 64, 128, 256 (ETTh) | Compiled |
| **Figure 8** | `{DTS,TimeGAN}_Etth_PCA{,_64,_128,_256}.pdf` (8 files; 4 case mismatches in LaTeX) | p. 17 | `fig:5` | Empirical PCA scatter across lengths 24, 64, 128, 256 (ETTh) | Compiled |
| **Figure 9** | `solar_predict_{1..4}.pdf` (4 files) | p. 18 | `f` | Qualitative Solar forecasting trajectories (Diffusion-TS) | Compiled |
| **Figure 10** | `stock_{1..5}.pdf` (5 files) | p. 19 | `stock_f` | Qualitative Stock forecasting trajectories (Diffusion-TS) | Compiled |
| **Figure 11** | `cold_start_and_restore.pdf` (1 file) | p. 19 | `fig_8` | **Empirical boxplots** (cold start vs irregular training vs original; 4 datasets) | Compiled |
| **Figure 12** | `Figure_{1..8}.pdf` (8 files) | p. 20 | `i` | Qualitative disentanglement validation on synthetic dataset | Compiled |
| **Figure 13** | `Overview.pdf` (1 file) | p. 23 | `model` | Full Diffusion-TS encoder-decoder overview schematic | Compiled |
| **Figure 14** | `v_f/*_{tsne,TSNE}_*.pdf` (36 files: 6 datasets × 6 methods) | p. 26 | `tsne` | Empirical t-SNE grid (all 6 datasets × 6 models) | Compiled |
| **Figure 15** | `v_f/*_{kernel,Kernel}_*.pdf` (36 files: 6 datasets × 6 methods) | p. 26 | `kernel` | Empirical KDE distribution grid (all 6 datasets × 6 models) | Compiled |
| **Figure 16** | `Energy_0.9_examples.pdf` (1 file) | p. 27 | `1` | All 28 Energy features: 90% missing imputation (Diffusion-TS vs Diffwave) | Compiled |
| **Figure 17** | `Energy_0.5_examples.pdf` (1 file) | p. 28 | *(none)* | All 28 Energy features: 50% missing imputation (caption erroneously says "35 features") | Compiled |
| **Figure 18** | `Energy_36_examples.pdf` (1 file) | p. 29 | *(none)* | All 28 Energy features: 36-step forecasting (Diffusion-TS vs Diffwave) | Compiled |
| **Figure 19** | `Energy_24_examples.pdf` (1 file) | p. 30 | `2` | All 28 Energy features: 24-step forecasting (Diffusion-TS vs Diffwave) | Compiled |
| *(Commented out)* | `v_f/{dts,timegan,timevae,diffwave,cotgan}_pca_{sine,stock,etth,mujoco,energy,fmri}.pdf` (30 files) | — | *(none)* | Commented-out PCA grid (`main.tex` L1067–1286, omits DiffTime) | **Not compiled** |
| *(Unused)* | `Diffusion-TS.pdf`, `Diffusion-TS-new.pdf`, `Diffusion_new.pdf`, `ETTh_{Imputation,Forecasting}.pdf`, `Energy_{Imputation,Forecasting}.pdf`, `Energy_{0.25,0.75}_examples.pdf`, `crd.pdf`, `crp.pdf` (11 files) | — | *(none)* | Draft schematics, single-panel trajectory drafts, 25%/75% Energy examples, single-dataset Energy cold-start drafts | **Not compiled** |

*Note on LaTeX case-sensitivity:* Eight active `\includegraphics` calls in `main.tex` differ in capitalization from the files on disk (`energy_Imputation_Error.pdf` → `Energy_Imputation_Error.pdf`, `energy_Forecasting_Error.pdf` → `Energy_Forecasting_Error.pdf`, `TimeGAN_ETTh_TSNE_{128,256}.pdf` → `TimeGAN_Etth_TSNE_{128,256}.pdf`, `{DTS,TimeGAN}_ETTh_PCA.pdf` → `{DTS,TimeGAN}_Etth_PCA.pdf`, `TimeGAN_ETTh_PCA_{128,256}.pdf` → `TimeGAN_Etth_PCA_{128,256}.pdf`).

---

## Figure 1: Forward and Reverse Diffusion Process (`Diffusion.pdf`)

* **PDF Location:** Section 3, p. 3 (`main.tex` L94–100, `\label{fig_1}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical conceptual diagram (no numeric axes).
* **Caption & Text Claims:**
  * Caption (p. 3): Forward and reverse diffusion on time series data in Diffusion-TS. The denoising network predicts the clean time series $\hat{x}_0$ from $x_t$ via interpretable decomposition; in the reverse pass, the generator gradually injects expert knowledge to move synthetic series toward real ones.
  * Section 3.1 (p. 3): Forward transition $q(x_t \mid x_{t-1})$ corrupts $x_0$ to Gaussian noise $x_T$; reverse transition $p_\theta(x_{t-1} \mid x_t)$ gradually denoises.
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 3 & `Figures/Diffusion.pdf`):**
  * Shows a 2-channel multivariate time series (green and orange traces) transitioning leftward along dashed upper arrow $q(x_t \mid x_{t-1})$ from clean $x_0$ (right) through $x_{t-1}, x_t$ to isotropic noise $x_T$ (left), and rightward along solid arrow labeled $p_\theta(x_{t-1} \mid x_t, \mathbf{y})$ (explicitly showing conditioning variable $\mathbf{y}$ even though Section 3.1 introduces the unconditional process).
  * Bottom rounded box ("Interpretable synthesis") sums a blue dashed box (`Trend`: two smooth curves) and a red dashed box (`Season & Error`: two fluctuating zero-centered curves) via `+` to emit $\hat{x}_0(x_t, t)$, feeding orange dashed arrows ("Reverse Process") to $x_t, x_{t-1}, x_0$.
* **Scientific Claim:** Diffusion-TS parameterizes each denoising step via direct clean-signal prediction $\hat{x}_0(x_t, t)$ decomposed into Trend plus Season & Error.

---

## Figure 2: Deep Decomposition Decoder Architecture (`Model.pdf`)

* **PDF Location:** Section 3.3, p. 5 (`main.tex` L165–171, `\label{fig1}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical architecture schematic.
* **Caption & Text Claims:**
  * Caption (p. 5): Network architecture of the decoder in the proposed $\hat{x}_0$ approximator.
  * Section 3.2 (pp. 3–4): Multi-layer decoder ($i = 1, \dots, D$); each block has a Transformer block, FFN, Trend Synthetic Layer (polynomial basis $\mathbf{C}$), and Fourier Synthetic Layer (Top-$K$ DFT + inverse DFT). Residual $R$ from the final block is added to the summed trend and seasonal components (Eq. 7).
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 5 & `Figures/Model.pdf`):**
  * Legend across top defines `@` Tensor Multiplication, `-` Element-wise Subtraction (printed with typo `"Element-wise Substraction"`), `+` Element-wise Addition, sinusoidal Positional Encoding icon, block-connection and input connectors.
  * Left side expands two sub-modules:
    * `Trend Synthetic Layer`: input $w_{tr}^{i,t} \to \text{Dense Layer} \to \text{Reshape} \to @\mathbf{C}$.
    * `Fourier Synthetic Layer`: input $w_{seas}^{i,t} \to \text{Fourier Transform} \to \text{Top K Selecting} \to \text{Inverse Fourier Transform}$.
  * Center shows stacked `Decoder Block 1 ... Decoder Block D`: input $x_t$ + positional encoding enters `Transformer Block` (which also receives diffusion step $t$ and `Encoder Output`). Its output splits into:
    1. Residual path: `Feed Forward` + skip `+`, then mean extraction (`Mean`, which is subtracted via `-` from the residual stream before forwarding to the next block, while `Mean` adds to the block's `Trend Synthetic Layer` output).
    2. Decomposition branch: `Conv 1×1` feeding both `Trend Synthetic Layer` and `Fourier Synthetic Layer`.
  * All $D$ blocks' trend outputs sum into the `Trend` stream (blue); all $D$ blocks' Fourier outputs sum with the final block's demeaned residual stream (gray dashed arrow from Block $D$) into the `Seasonality & Error` stream (printed with typo `"Seaonality & Error"` in red); both sum at `+` to produce $\hat{x}_0$.
* **Scientific Claim:** Illustrates progressive residual decomposition across $D$ decoder blocks combining mean-centering, polynomial trend regression, and Top-$K$ Fourier synthesis.

---

## Figure 3: Reconstruction & Interpretability Demos (`{Input,Origin,Reconstruction,Trend,Season}_{Sine,Stock,ETTh}.pdf`)

* **PDF Location:** Section 4.3, p. 6 (`main.tex` L230–275, `\label{fig_3}`).
* **Layout & Axes:** 3 rows (top-to-bottom: `Sines`, `Stocks`, `ETTh`) × 5 columns (`(a) Input`, `(b) Origin`, `(c) Output`, `(d) Trend`, `(e) Season & Error`), comprising 15 sub-plots.
* **Caption & Text Claims:**
  * Caption (p. 6): Reconstruction performance of Diffusion-TS with interpretable configurations on one example per dataset (`Sines`, `Stocks`, `ETTh`).
  * Section 4.3 (p. 6): Model receives corrupted samples (a) with **50 steps of noise** added, outputs (c) reconstructing ground truth (b) via Trend (d) and Season & Error (e); Trend follows overall shape while Season & Error oscillates around zero, achieving close agreement with ground truth.
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 6 & zoomed `Origin_Sine.pdf`, `Origin_Stock.pdf`, `Trend_Stock.pdf`, `Origin_ETTh.pdf`):**
  * **Sequence length not stated in text:** Every panel X-axis has ticks `0, 50, 100` extending to ~`127` (i.e., **128 time steps**), NOT 24.
  * **Value normalization (`[-1, 1]` range):**
    * `Sines` (5 colored curves): Origin and Output span `[-1.0, 1.0]`; Input spans `[-1.0, 1.5]`; Trend spans `[-0.25, 0.75]` (smooth polynomial curves capturing low-frequency halves of sine waves, including the slow green curve); Season & Error spans `[-1.0, 1.0]`.
    * `Stocks` (6 colored curves — 5 tightly clustered price curves + 1 spiky orange Volume-like curve): Origin and Output span `[-0.9, -0.5]` (negative values consistent with `[-1, 1]` scaling rather than `[0, 1]`!); Trend spans `[-0.85, -0.70]` (smoothly rising for 5 features, smoothly falling for orange); Season & Error spans `[-0.1, 0.3]` (capturing sharp orange spikes).
    * `ETTh` (7 colored curves): Origin and Output span `[-1.0, 0.7]`; Trend curves are nearly flat/horizontal lines across `[-0.6, 0.4]`; Season & Error spans `[-1.0, 0.7]` capturing diurnal dips and step shifts (notably the green curve's abrupt jump near $t=100$).
  * Visually, Output (c) closely tracks Origin (b) across all 3 datasets, with mild high-frequency smoothing relative to ground truth.
* **Scientific Claim:** Single-step $\hat{x}_0$ denoising from $t=50$ recovers multivariate trajectories while cleanly separating slow-varying trend from oscillatory/idiosyncratic components.

---

## Figure 4: Unconditional Generation Visualizations on ETTh & Energy (`{DTS,TimeGAN}_{ETTh,Energy}_{TSNE,Kernel}.pdf`)

* **PDF Location:** Section 4.4, p. 7 (`main.tex` L339–368, `\label{fig_4}`).
* **Layout & Axes:** 2 dataset blocks (`(a) ETTh`, `(b) Energy`), each 2 rows × 2 columns: Top row = 2D t-SNE (`Original` red dots vs synthetic blue dots); Bottom row = 1D KDE (`Data Value` vs `Data Density Estimate`, solid blue `Original` vs dashed orange synthetic). Left column in each pair = `Diffusion-TS`; Right column = `TimeGAN`.
* **Caption & Text Claims:**
  * Caption (p. 7): Visualizations of time series synthesized by Diffusion-TS and TimeGAN.
  * Section 4.4 (p. 8): Diffusion-TS overlaps original data areas markedly better than TimeGAN in t-SNE, and its KDE distributions are closer to original data.
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 7 & zoomed `DTS_ETTh_Kernel.pdf`, `DTS_Energy_Kernel.pdf`):**
  * **Data Value range is `[0, 1]`** (unlike Figure 3's `[-1, 1]`): ETTh KDE spans `Data Value ∈ [0.2, 0.85]` with peak density ~`5.0–5.5` around `0.48–0.50`; Energy KDE spans `Data Value ∈ [0.2, 0.75]` with peak density ~`5.5` around `0.42–0.44` (Diffusion-TS closely overlaps Original; TimeGAN peaks higher at ~`7.5` on Energy and misses the right shoulder on ETTh).
  * In t-SNE: `Diffusion-TS` blue points cover almost the entire red point cloud on both ETTh (`[-12, 12] × [-12, 12]`) and Energy (curved manifold); `TimeGAN` leaves large uncovered red regions on ETTh and exhibits distinct mode collapse / off-manifold blue clusters on Energy.
* **Scientific Claim:** Qualitative visual evidence corroborating Table 1 that Diffusion-TS matches original marginal densities and global manifold coverage far better than TimeGAN.

---

## Figure 5: Conditional Imputation & Forecasting Examples (`{etth,energy}_{imputation,forecasting}_{1,2}.pdf`)

* **PDF Location:** Section 4.5, p. 8 (`main.tex` L376–406, `\label{fig_5}`).
* **Layout & Axes:** 2 dataset blocks (`(a) ETTh`, `(b) Energy`), each 2×2: Top row = Imputation (`Time` `0–47`, `Value`); Bottom row = Forecasting (`Time` `0–47`, `Value`). Green solid line/shade = `Diffusion-TS` median & 5%–95% quantiles; Gray dashed line/shade = `CSDI`; Red crosses = observed values; Blue circles = ground-truth targets.
* **Caption & Text Claims:**
  * Caption (p. 8): Examples of time series imputation (1st row) and forecasting (2nd row) for ETTh and Energy datasets.
  * Section 4.5 (p. 8): Sequence length is **48** time steps; geometric masking for imputation; given first $w$ points, forecast remaining $48-w$. Diffusion-TS yields more reasonable imputations and predictions with higher confidence than CSDI.
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 8 & zoomed `etth_imputation_1.pdf`, `etth_forecasting_1.pdf`):**
  * **Value range is `[0, 1]`** across all 8 panels.
  * **ETTh Imputation (top left, `etth_imputation_1.pdf`):** Only ~8 red crosses observed across 48 steps (~83% missing); Diffusion-TS green median tracks blue circles tightly around `0.70–0.80` with narrow green band, whereas CSDI gray 5%–95% band drops down to `0.20` at multiple steps.
  * **ETTh Forecasting (bottom left, `etth_forecasting_1.pdf`):** First `24` steps (`t = 0..23`) observed (red crosses), remaining `24` steps (`t = 24..47`) forecasted (blue circles). Diffusion-TS tracks the rise to `~0.83` (`t = 35..41`) and subsequent decline, though it undershoots at the end (`t = 45..47`, dropping to `~0.20` vs true `~0.52`). CSDI stays flat around `0.60–0.70` with wide uncertainty.
  * **Energy Imputation & Forecasting (b):** Top panels show smooth/monotonic trends where Diffusion-TS hugs ground truth with tight bands while CSDI exhibits huge downward/upward gray shading spanning `0.05–0.75`. Bottom panels (`w = 24` forecasting) show one high-frequency oscillatory feature (bottom-left) and one flat-with-spikes feature (bottom-right) where CSDI's uncertainty band spans nearly the entire `[0, 1]` vertical range.
* **Scientific Claim:** Unconditionally trained Diffusion-TS with reconstruction guidance generates tighter, more accurate conditional trajectories than task-specific CSDI.

---

## Figure 6: Empirical Conditional Imputation & Forecasting MSE (`{ETTh,Energy}_{Imputation,Forecasting}_Error.pdf`)

* **PDF Location:** Section 4.5, p. 8 (`main.tex` L413–438, `\label{fig_7}`).
* **Layout & Axes:** 4 line-chart panels with error bars comparing 4 methods (`Diffusion-TS-G` blue, `Diffusion-TS-R` orange, `CSDI` green, `Diffwave` red):
  * `(a) ETTh`: Imputation (`Missing ratio`: `10%, 25%, 50%, 75%, 90%`; Y-axis `Mean Squared Error`: `0.02–0.10`) and Forecasting (`Forecasting Window`: `6, 12, 24, 36`; Y-axis `Mean Squared Error`: `0.06–0.12`).
  * `(b) Energy`: Imputation (`Missing ratio`: `10%, 25%, 50%, 75%, 90%`; Y-axis `Mean Squared Error`: `0.025–0.100`) and Forecasting (`Forecasting Window`: `6, 12, 24, 36`; Y-axis `Mean Squared Error`: `0.05–0.10+`).
* **Caption & Text Claims:**
  * Caption (p. 8): Performance of diffusion methods for time-series imputation and forecasting. Mean and confidence intervals obtained by running each method **5 times**.
  * Section 4.5 (p. 8): `Diffusion-TS-G` (Langevin / reconstruction-guided sampler) outperforms all baselines even at high missing ratios. `Diffusion-TS-R` (replace-based) is close at low missingness, but at `75%` and `90%` missingness reconstruction guidance provides clear improvement.
* **Plot-Read Observations (Direct `read_file` Inspection + Vector-Calibrated Coordinates from Compiled Matplotlib PDFs — NOT Tabulated Anywhere in Paper):**
  * *Calibration check:* Linear mapping from Y-tick coordinates in each matplotlib PDF content stream has max tick residual `≤ 2.3e-7` MSE units. Values below are `Mean ± Error-Bar Half-Width` extracted directly from the plotted markers and error-bar segments:

### Panel 6(a) Left: ETTh Imputation MSE (`ETTh_Imputation_Error.pdf`)

| Method | 10% Missing | 25% Missing | 50% Missing | 75% Missing | 90% Missing |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Diffusion-TS-G` | `0.0198 ± 0.0012` | `0.0217 ± 0.0018` | `0.0257 ± 0.0009` | `0.0310 ± 0.0012` | `0.0311 ± 0.0011` |
| `Diffusion-TS-R` | `0.0229 ± 0.0023` | `0.0282 ± 0.0023` | `0.0434 ± 0.0000` | `0.0761 ± 0.0009` | `0.0765 ± 0.0014` |
| `CSDI` | `0.0493 ± 0.0022` | `0.0515 ± 0.0031` | `0.0566 ± 0.0011` | `0.0696 ± 0.0035` | `0.0697 ± 0.0040` |
| `Diffwave` | `0.0572 ± 0.0035` | `0.0606 ± 0.0078` | `0.0704 ± 0.0017` | `0.0896 ± 0.0075` | `0.0899 ± 0.0024` |

### Panel 6(a) Right: ETTh Forecasting MSE (`ETTh_Forecasting_Error.pdf`)

| Method | Window 6 | Window 12 | Window 24 | Window 36 |
| :--- | :---: | :---: | :---: | :---: |
| `Diffusion-TS-G` | `0.0515 ± 0.0037` | `0.0552 ± 0.0019` | `0.0605 ± 0.0003` | `0.0697 ± 0.0026` |
| `Diffusion-TS-R` | `0.0583 ± 0.0065` | `0.0691 ± 0.0094` | `0.0877 ± 0.0139` | `0.1161 ± 0.0022` |
| `CSDI` | `0.0663 ± 0.0058` | `0.0723 ± 0.0057` | `0.0786 ± 0.0056` | `0.1006 ± 0.0065` |
| `Diffwave` | `0.0748 ± 0.0040` | `0.0824 ± 0.0054` | `0.0910 ± 0.0023` | `0.1141 ± 0.0109` |

### Panel 6(b) Left: Energy Imputation MSE (`Energy_Imputation_Error.pdf`)

| Method | 10% Missing | 25% Missing | 50% Missing | 75% Missing | 90% Missing |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Diffusion-TS-G` | `0.0105 ± 0.0014` | `0.0135 ± 0.0000` | `0.0189 ± 0.0012` | `0.0250 ± 0.0004` | `0.0251 ± 0.0005` |
| `Diffusion-TS-R` | `0.0124 ± 0.0007` | `0.0159 ± 0.0007` | `0.0232 ± 0.0015` | `0.1001 ± 0.0070` | `0.1008 ± 0.0069` |
| `CSDI` | `0.0426 ± 0.0010` | `0.0436 ± 0.0015` | `0.0471 ± 0.0010` | `0.0618 ± 0.0048` | `0.0620 ± 0.0019` |
| `Diffwave` | `0.0517 ± 0.0016` | `0.0551 ± 0.0011` | `0.0667 ± 0.0010` | `0.0970 ± 0.0009` | `0.0972 ± 0.0010` |

### Panel 6(b) Right: Energy Forecasting MSE (`Energy_Forecasting_Error.pdf`)

| Method | Window 6 | Window 12 | Window 24 | Window 36 |
| :--- | :---: | :---: | :---: | :---: |
| `Diffusion-TS-G` | `0.0334 ± 0.0041` | `0.0335 ± 0.0019` | `0.0342 ± 0.0021` | `0.0370 ± 0.0034` |
| `Diffusion-TS-R` | `0.0350 ± 0.0015` | `0.0378 ± 0.0048` | `0.0567 ± 0.0071` | `0.1255 ± 0.0134` |
| `CSDI` | `0.0571 ± 0.0009` | `0.0705 ± 0.0013` | `0.0914 ± 0.0027` | `0.1138 ± 0.0033` |
| `Diffwave` | `0.0696 ± 0.0024` | `0.0875 ± 0.0016` | `0.1150 ± 0.0044` | `0.1399 ± 0.0040` |

  * **Key Plot-Read Anomaly (Flat 75% → 90% Plateau):** Across **all 4 methods on both ETTh and Energy imputation**, MSE increases sharply from 50% to 75% missingness and then becomes **nearly flat from 75% to 90%** (`ΔMSE = 0.0001–0.0007`), unlike MuJoCo Table 4 where MSE rises steeply from 70% → 80% → 90%.
  * **Key Plot-Read Observation (`Diffusion-TS-R` Degradation):** Without gradient guidance, `Diffusion-TS-R` degrades severely under high missingness/long horizons, performing **worse than CSDI** at 75%–90% imputation on ETTh (`0.0761` vs `0.0696`), **worse than both CSDI and Diffwave** at 75%–90% imputation on Energy (`0.1001` vs `0.0618` and `0.0970`) and at Window 36 forecasting on ETTh (`0.1161` vs `0.1006` and `0.1141`), and worse than CSDI at Window 36 forecasting on Energy (`0.1255` vs `0.1138`).
  * **Exact confidence-interval definition** (e.g., ±1 SD vs ±1.96 SE vs 95% t-interval over 5 runs) is not specified in the caption or text.
* **Scientific Claim:** Reconstruction-guided sampling (`Diffusion-TS-G`) is critical for maintaining low MSE at high missing ratios and long forecasting horizons, outperforming `CSDI`, `Diffwave`, and replace-only `Diffusion-TS-R`.

---

## Figure 7: Long-Term ETTh t-SNE Projections (`{DTS,TimeGAN}_{ETTh,Etth}_TSNE{,_64,_128,_256}.pdf`)

* **PDF Location:** Appendix C.1, p. 16 (`main.tex` L605–639, `\label{fig:4}`).
* **Layout & Axes:** 2 rows (Top: `Diffusion-TS`; Bottom: `TimeGAN`) × 4 columns (`(a) ETTh-24`, `(b) ETTh-64`, `(c) ETTh-128`, `(d) ETTh-256`). Red = `Original`, blue = synthetic.
* **Caption & Text Claims:**
  * Caption (p. 16): t-SNE plots of ETTh time series of lengths 24, 64, 128, and 256 synthesized by Diffusion-TS and TimeGAN.
  * Appendix C.2 (p. 17): Synthetic samples from Diffusion-TS have significantly more overlap with original data than TimeGAN.
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 16):**
  * Column `(a) ETTh-24` reuses the exact two PDF assets from Figure 4(a) (`DTS_ETTh_TSNE.pdf`, `TimeGAN_ETTh_TSNE.pdf`).
  * Across `64`, `128`, and `256`, `Diffusion-TS` blue points remain well-intermixed with the red manifold across the full plot support, whereas `TimeGAN` progressively collapses into thin blue filaments/loops leaving large bare red lobes—most starkly at `ETTh-256` (matching TimeGAN's Discriminative score jump from `0.114` at W=24 to `0.442` at W=256 in Table 3).
* **Scientific Claim:** Visually supports Table 3's finding that Diffusion-TS preserves manifold coverage at long horizons (`W = 64, 128, 256`) where TimeGAN collapses.

---

## Figure 8: Long-Term ETTh PCA Projections (`{DTS,TimeGAN}_Etth_PCA{,_64,_128,_256}.pdf`)

* **PDF Location:** Appendix C.2, p. 17 (`main.tex` L641–675, `\label{fig:5}`).
* **Layout & Axes:** 2 rows (Top: `Diffusion-TS`; Bottom: `TimeGAN`) × 4 columns (`(a) ETTh-24`, `(b) ETTh-64`, `(c) ETTh-128`, `(d) ETTh-256`). Red = `Original`, blue = synthetic.
* **Caption & Text Claims:**
  * Caption (p. 17): PCA plots of ETTh time series of lengths 24, 64, 128, and 256 synthesized by Diffusion-TS and TimeGAN.
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 17):**
  * Principal component coordinate scales grow with sequence length (`[-1, 1] × [-0.5, 0.5]` at W=24 up to `[-1.5, 2.5] × [-1.2, 1.2]` at W=256).
  * `Diffusion-TS` covers the full red PCA ellipse across all 4 lengths, while `TimeGAN` shrinks into dense, skewed blue sub-clusters (most visibly an asymmetric V-shaped streak at `ETTh-256`).
* **Scientific Claim:** Complements Figure 7 via linear PCA projection, confirming superior long-horizon coverage for Diffusion-TS.

---

## Figure 9: Solar Dataset Forecasting Examples (`solar_predict_{1..4}.pdf`)

* **PDF Location:** Appendix C.3, p. 18 (`main.tex` L726–740, `\label{f}`).
* **Layout & Axes:** 4 vertically stacked univariate trajectory panels (wrapped inside a single empty `\subfigure[]` producing a stray `(a)` below the 4th panel). Legend: cyan = `History`, green = `Ground Truth`, red = `Prediction`. X-axis `0–200`; Y-axes span `0–270`, `0–155`, `0–155`, `0–125` (raw unnormalized solar irradiance/output units).
* **Caption & Text Claims:**
  * Caption (p. 18): Visualizations of time series forecasting on Solar dataset by the proposed Diffusion-TS.
  * Appendix C.3 text (p. 17): *"where the conditional values and forecast horizon are **168 and 24 time steps** respectively."*
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 18 & zoomed `solar_predict_1.pdf`):**
  * **CRITICAL TEXT-VS-PLOT DISCREPANCY:** Although Appendix C.3 states the Solar forecasting task uses **168 history + 24 forecast steps**, all 4 plotted panels in Figure 9 display **`120` history steps (`t = 0..119`, 5 diurnal cycles)** followed by **`72` forecasted steps (`t = 120..191`, 3 diurnal cycles; total length 192)**!
  * Visually, the red prediction closely reproduces both the 24-hour diurnal periodicity (zero-flat nights and daytime peaks) and approximate peak amplitudes across all 3 forecasted days, with slight phase lag/smoothing on bimodal intraday dips (e.g., panel 3 around `t = 155`).
  * No uncertainty band is plotted (point prediction / single trajectory only).
* **Scientific Claim:** Qualitative evidence of Diffusion-TS capturing strong multi-day periodicity on Solar forecasting (Table 5).

---

## Figure 10: Stock Dataset Forecasting Examples (`stock_{1..5}.pdf`)

* **PDF Location:** Appendix C.3, p. 19 (`main.tex` L742–757, `\label{stock_f}`).
* **Layout & Axes:** 5 vertically stacked panels (stray `(a)` below panel 5). Legend: cyan = `History`, green = `Ground Truth`, red = `Prediction`. X-axis `0–47` (`36` history steps `t = 0..35` + `12` forecast steps `t = 36..47`).
* **Caption & Text Claims:**
  * Caption (p. 19): Visualizations of time series forecasting on Stock dataset by the proposed Diffusion-TS.
  * Appendix C.3 (p. 18): States Figures 9 and 10 show high-quality predictions close to ground truth. *(Note: No quantitative Stock forecasting table appears anywhere in the paper.)*
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 19 & zoomed `stock_1.pdf`):**
  * **Plotted Y-scales:** Panels 1, 2, 4 have raw price ranges ~`2200–2520` and ~`2450–2850`; Panels 3 and 5 both have raw scale `1e6–4.5e6` (trading Volume scale).
  * **Data-period observation:** Section 4.1 defines `Stocks` as *"Google stock price data from 2004 to 2019"*, yet Google (`GOOG`) prices in the `2200–2850` range correspond to post-2020 (2021–2022) market levels rather than 2004–2019; also 5 panels are plotted for a 6-feature dataset, with two volume-scale panels (suggesting different samples/features mixed across panels).
  * Visually, red predictions follow the general upward/flat direction of the 12-step future horizon, though Panel 1 & 2 predictions overshoot ground truth by ~`80–100` points (`~2500` vs `~2410–2430`) and Panel 3 misses the sharp volume spike near `t = 44`.
* **Scientific Claim:** Qualitative illustration of Stock forecasting (no quantitative baseline comparison provided).

---

## Figure 11: Cold Start and Irregular Training Boxplots (`cold_start_and_restore.pdf`)

* **PDF Location:** Appendix C.4, p. 19 (`main.tex` L761–766, `\label{fig_8}`).
* **Layout & Axes:** 2 rows (Top: `Discriminative score`; Bottom: `Predictive score`) × 4 columns (`Energy`, `fMRI`, `ETTh`, `Stocks`). X-axis: `Regular Ratio` (`0.1`, `0.25`, `0.5`, `0.75`) plus an unlabeled 5th rightmost position for `Original` (100% clean data). Box colors: pink = `Cold start`, light blue = `Irregular training`, green = `Original`.
* **Caption & Text Claims:**
  * Caption (p. 19) & Section 4.5 (p. 9): Uses only `10/25/50/75%` of data as clean regular training data, removes `10%–20%` of values in the remaining data; `Cold start` trains only on the clean subset, whereas `Irregular training` uses the cold-start model to impute the irregular remainder and continues training on the combined dataset. Claims Diffusion-TS at 10% still beats Table 1 baselines, improves both scores in all cases after restoration, and matches full clean data.
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 19 & zoomed `cold_start_and_restore.pdf`):**
  * **Approximate Boxplot Medians (Visual Plot Reads — NOT Tabulated Anywhere in Paper):**
    * **Energy Discriminative:** Cold start drops from `~0.220` (`0.1`) → `~0.181` (`0.25`) → `~0.149` (`0.5`) → `~0.133` (`0.75`); Irregular training stays near `~0.123, ~0.121, ~0.115, ~0.126` vs Original `~0.125`.
    * **Energy Predictive:** Cold start `~0.2535 → ~0.2520 → ~0.2512 → ~0.2510`; Irregular training `~0.2505–0.2507` vs Original `~0.2507`.
    * **fMRI Discriminative:** Cold start `~0.388` (`0.1`), `~0.303` (`0.25`), `~0.276` (`0.5`), then jumps *up* to `~0.322` (`0.75` — non-monotonic!); Irregular training `~0.224, ~0.232, ~0.232, ~0.219` vs Original `~0.192`.
    * **fMRI Predictive:** Cold start `~0.1041 → ~0.1016 → ~0.1015 → ~0.1018`; Irregular training `~0.1016, ~0.1012, ~0.1009, ~0.1006` vs Original `~0.1000`.
    * **ETTh Discriminative:** Cold start `~0.117 → ~0.101 → ~0.091 → ~0.079`; Irregular training `~0.070, ~0.068, ~0.067, ~0.062` vs Original `~0.061`.
    * **ETTh Predictive:** All boxes overlap heavily around `~0.120–0.124` (wide whiskers `0.114–0.129` and outliers down to `0.110`), with Irregular training median slightly *below* Cold start at `0.1, 0.25, 0.5, 0.75`, though `0.5` Irregular training has a higher upper quartile than Cold start.
    * **Stocks Discriminative:** Cold start `~0.303` (`0.1`), `~0.216` (`0.25`), `~0.186` (`0.5`), `~0.096` (`0.75`); Irregular training `~0.127, ~0.155, ~0.084, ~0.093` vs Original `~0.069`.
    * **Stocks Predictive:** Cold start `~0.0410 → ~0.0395 → ~0.0387 → ~0.0378`; Irregular training `~0.0385, ~0.0378, ~0.0375, ~0.0374` vs Original `~0.0370`.
  * **Paper-Internal Contradictions with Main Text & Table 1:**
    1. Text claims *"even at the 10% training threshold, Diffusion-TS still has superior results ... compared to baselines in Table 1"*, yet on **Stocks** at `0.1` Cold Start, Discriminative median is **`~0.303`** (worse than ALL 5 baselines in Table 1: `0.097–0.232`!), and on **fMRI** at `0.1` Cold Start, Discriminative median is **`~0.388`** (worse than DiffTime `0.245`), and on **ETTh** at `0.1` Cold Start, Discriminative median is **`~0.117`** (worse than DiffTime `0.100` and TimeGAN `0.114`)! Only *after* irregular training (`Irregular training` blue boxes) do those scores approach/beat Table 1 baselines (and even then Stocks `~0.127` at 0.1 still trails DiffTime `0.097` and TimeGAN `0.102`).
    2. Text claims *"Diffusion-TS shows better discriminative and predictive scores in all cases after restoration"*, yet on **Stocks at 0.75**, the `Irregular training` median (`~0.093`) and upper quartile (`~0.120`) overlap/exceed `Cold start` (`~0.096`, IQR `~0.065–0.108`), and on **fMRI**, `Irregular training` (`~0.22–0.23`) remains noticeably worse than `Original` (`~0.192`).
    3. The green `Original` boxes do not exactly match Table 1 means (`Stocks` Predictive `~0.0370` vs Table 1 `0.036±.000`; `fMRI` Discriminative `~0.192` vs Table 1 `0.167±.023`; `Energy` Predictive `~0.2507` vs Table 1 `0.250±.000`).
    4. Number of trials per boxplot is never stated.
* **Scientific Claim:** Self-imputation ("irregular training") recovers most of the generative quality lost under cold-start regular-data deficits.

---

## Figure 12: Disentanglement Validation on Synthetic Dataset (`Figure_{1..8}.pdf`)

* **PDF Location:** Appendix C.5, p. 20 (`main.tex` L771–789, `\label{i}`).
* **Layout & Axes:** 8 vertically stacked 2-channel (orange and green) trajectory subplots across `t = 0..159` (`160` steps; stray `(a)` below): `Dirty Input` (`[-2, 2]`), `Original Trend`, `Learnt Trend`, `Original Season`, `Learnt Season`, `Learnt Residual`, `Original Data`, `Reconstruction` (all `[-1.0, 1.0]`).
* **Caption & Text Claims:**
  * Caption (p. 20): Disentanglement validation on synthetic dataset.
  * Appendix C.5 (p. 18): 2,000 synthetic time series of length 160 composed of seasonal and trend-cyclical parts; learned trend and seasonality closely match ground truth while learned residual stays near zero. *(Note: Text cites "Equation 2", a broken `\label{eq__1}` reference intending Equation 1.)*
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 20 & zoomed `Figure_1.pdf`):**
  * `Original Trend` shows two exact straight lines (orange rising from `0.0` to `+0.4`, green falling from `0.0` to `-0.4`), and `Learnt Trend` reproduces them almost indistinguishably.
  * `Original Season` shows two periodic multi-harmonic waveforms oscillating in `[-0.3, +0.4]` (orange higher-frequency, green slower); `Learnt Season` closely matches both phases and amplitudes with very slight distortion near the right boundary (`t = 150..160`).
  * `Learnt Residual` is visually flat at `0.0` across all 160 steps, and `Reconstruction` closely overlays `Original Data`.
  * *Omission:* Exact synthetic data-generation formula, noise level of `Dirty Input`, and quantitative reconstruction/disentanglement error are not reported.
* **Scientific Claim:** Validates that Diffusion-TS accurately recovers known additive linear-trend and seasonal components without leaking signal into the residual term.

---

## Figure 13: Full Diffusion-TS Architecture Overview (`Overview.pdf`)

* **PDF Location:** Appendix E, p. 23 (`main.tex` L935–940, `\label{model}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical architecture schematic.
* **Caption & Text Claims:**
  * Caption (p. 23): Overview figure of Diffusion-TS using a Transformer-inspired (spelled `"Transfomer"`) architecture with decomposition design.
  * Appendix E (p. 23): Sequence encoder (each block: full self-attention + FFN) + interpretable decoder (each block: full self-attention + cross-attention combining encoder output). Diffusion step $t$ uses sinusoidal positional embedding injected via Adaptive Layer Normalization $a_t \mathrm{Laynorm}(w) + b_t$.
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 23 & `Figures/Overview.pdf`):**
  * **Top half (`Diffusion-TS`):** $x_t$ passes through a shared `Conv 1×1` input projection, then branches with separate sinusoidal `Positional Encoding` additions into the $M$-block `Encoder` (`Block 1 ... Block M`) and `Deep Decomposition Decoder`.
  * **Encoder Block detail (top right):** `Diffusion Embedding (t) -> LayerNorm -> Multihead Attention (K,V,Q) -> + -> Feed Forward -> +`.
  * **Decoder Transformer Block detail (bottom left):** `Diffusion Embedding (t) -> LayerNorm -> Multihead Attention (K,V,Q) -> LayerNorm -> + -> Multihead Cross-Attention (K,V from Encoding Information, Q from decoder) -> +`. *(Note: Diagram visually places the second `LayerNorm` before the first residual `+` rather than after it.)*
  * **Decoder right side:** Matches Figure 2 (`Model.pdf`), with the typo `"Seaonality"` fixed to `"Seasonality & Error"`, though `"Element-wise Substraction"` remains.
* **Scientific Claim:** Documents the complete encoder-decoder Transformer + AdaLN + deep decomposition topology of Diffusion-TS.

---

## Figure 14: Full t-SNE Comparison Grid (`v_f/*_{tsne,TSNE}_*.pdf`)

* **PDF Location:** Appendix H, p. 26 (`main.tex` L1290–1545, `\label{tsne}`).
* **Layout & Axes:** 6 rows (`Sines`, `Stocks`, `ETTh`, `MuJoCo`, `Energy`, `fMRI`) × 6 columns (`(a) Ours`, `(b) TimeGAN`, `(c) TimeVAE`, `(d) Diffwave`, `(e) DiffTime`, `(f) Cot-GAN`) = 36 scatter subplots without numeric tick labels. Red = original data; blue = synthetic data.
* **Caption & Text Claims:**
  * Caption (p. 26): t-SNE visualizations of all methods on multivariate datasets. Red is original, blue is synthetic.
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 26):**
  * `(a) Ours` shows uniform red/blue intermixing across all 6 datasets, including the 50D `fMRI` ball and 28D `Energy` ribbon.
  * `(e) DiffTime` is visually second closest on Sines, Stocks, ETTh, MuJoCo, and fMRI, though showing clear gaps on Energy (matching its `0.445` Discriminative score on Energy).
  * `(c) TimeVAE` shows severe collapse on `fMRI` (blue compressed into a narrow arc inside a separate red crescent) and poor overlap on `Sines` and `Stocks`.
  * `(f) Cot-GAN` shows substantial red/blue separation on nearly every dataset (`Sines`, `Stocks`, `MuJoCo`, `Energy`, `fMRI`).
* **Scientific Claim:** Visual support across all 6 benchmark datasets and all 6 models for Table 1's Discriminative and Context-FID rankings.

---

## Figure 15: Full KDE Distribution Comparison Grid (`v_f/*_{kernel,Kernel}_*.pdf`)

* **PDF Location:** Appendix H, p. 26 (`main.tex` L1549–1805, `\label{kernel}`).
* **Layout & Axes:** 6 rows (`Sines`, `Stocks`, `ETTh`, `MuJoCo`, `Energy`, `fMRI`) × 6 columns (`(a) Ours`, `(b) TimeGAN`, `(c) TimeVAE`, `(d) Diffwave`, `(e) DiffTime`, `(f) Cot-GAN`) = 36 1D kernel density plots.
* **Caption & Text Claims:**
  * Caption (p. 26): Distributions of all methods on multivariate datasets. *"blue solid line is for original data, and yellow dotted line for synthetic data."*
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` p. 26):**
  * Line style is solid blue (original) and **dashed orange/yellow** (synthetic).
  * **Value range across all 6 datasets is `[0, 1]`** (e.g., Sines `~0.5–1.0`, Stocks `0.0–0.85`, ETTh `0.2–0.85`, MuJoCo `0.35–0.65`, Energy `0.2–0.75`, fMRI `0.45–0.65`).
  * **Extreme collapse visible on `TimeVAE` `fMRI` (row 6, col c):** The Y-axis rescales to **`0–100`** (vs `0–15` for all other methods!) because TimeVAE's synthetic density forms a needle-thin spike near `0.55`, directly matching its extreme `14.449±.969` Context-FID in Table 1.
  * `(a) Ours` and `(e) DiffTime` closely trace the blue original KDE curves across all 6 datasets; `(b) TimeGAN`, `(c) TimeVAE`, `(d) Diffwave`, and `(f) Cot-GAN` show visible mode shifts or amplitude mismatches (especially on Stocks bimodal peak, Energy, and fMRI).
* **Scientific Claim:** Demonstrates that Diffusion-TS matches empirical marginal distributions across all 6 datasets better than GAN, VAE, and competing diffusion baselines.

---

## Figures 16–19: Full 28-Feature Energy Imputation & Forecasting Grids (`Energy_{0.9,0.5,36,24}_examples.pdf`)

* **PDF Locations:** Appendix I, pp. 27–30 (`main.tex` L1814–1844):
  * **Figure 16** (p. 27, `\label{1}`, `Energy_0.9_examples.pdf`): Imputation, 90% missing.
  * **Figure 17** (p. 28, no label, `Energy_0.5_examples.pdf`): Imputation, 50% missing.
  * **Figure 18** (p. 29, no label, `Energy_36_examples.pdf`): Forecasting, 36-step window (12 history + 36 forecast).
  * **Figure 19** (p. 30, `\label{2}`, `Energy_24_examples.pdf`): Forecasting, 24-step window (24 history + 24 forecast).
* **Layout & Axes:** Each figure is a **7 × 4 grid = 28 subplots** (one per Energy feature), X-axis `0–47` (`48` time steps), Y-axis `value` (all in `[0, 1]`). Red crosses = observed; blue circles = ground-truth targets; green line/band = `Diffusion-TS` median & 5%–95% quantiles; gray dashed line/band = **`Diffwave`** (NOT CSDI as in Fig. 5!).
* **Caption & Text Claims:**
  * Captions claim comparison of Diffusion-TS vs Diffwave on all 28 features of an Energy sample (except Figure 17's caption typo).
* **Plot-Read Observations (`read_file` on `2403.01742v3.pdf` pp. 27–30):**
  * **Figure 17 Caption Error:** Caption states *"with all **35 features**"*, whereas the Energy dataset has 28 features and Figure 17 literally displays a **7 × 4 = 28-panel** grid (likely copy-pasted from CSDI's 35-feature PhysioNet appendix).
  * **Figures 18 & 19 Caption Copy-Paste Error:** Both forecasting captions still refer to *"ground-truth **imputation** targets"* and *"median values of **imputations**"*.
  * **Last two features (bottom-right two panels of every figure, features 27 & 28):** Appear as i.i.d. uniform random noise spanning `[0, 1]` (consistent with UCI Appliances Energy's two synthetic random variables `rv1`, `rv2`), where neither Diffusion-TS nor Diffwave can predict exact realizations and both produce wide oscillating estimates.
  * On smooth/correlated physical features (rows 1–6 and row 7 cols 1–2), Diffusion-TS tracks blue ground-truth curves with tight green bands across 50% and 90% missingness and across 24- and 36-step horizons, whereas Diffwave's gray 5%–95% bands flare widely and often drift toward a flat mean (especially visible in Figure 18 & 19 forecasting).
  * Note that in Figure 16 (90% missing) and Figure 18 (36-step forecasting), feature 2 (row 1, col 2 — sparse discrete spikes near `0.0`) exhibits spurious green spikes from Diffusion-TS even when ground truth stays near zero.
* **Scientific Claim:** Demonstrates multivariate conditional coherence across all 28 channels of Energy against Diffwave under extreme missingness (50%, 90%) and long forecast windows (24, 36).

---

## Commented-Out & Unused Image Assets in `tex_src/Figures/`

1. **Commented-Out PCA Grid (30 files in `Figures/v_f/*_pca_*.pdf`, `main.tex` L1067–1286):** Complete 6-dataset × 5-model PCA grid (`dts`, `timegan`, `timevae`, `diffwave`, `cotgan` — created prior to adding `DiffTime`), commented out of Appendix H.
2. **Strictly Unused PDFs (11 files, unreferenced in `main.tex`):**
   * `Diffusion-TS.pdf`, `Diffusion-TS-new.pdf`, `Diffusion_new.pdf`: Earlier draft architecture schematics (`Diffusion-TS-new.pdf`, verified via `read_file`, shows an earlier encoder/decoder diagram with `Decomp`, `Chunk`, and `Is Last Block (?)` decision node).
   * `ETTh_Imputation.pdf`, `ETTh_Forecasting.pdf`, `Energy_Imputation.pdf`, `Energy_Forecasting.pdf`: Single-panel titled versions of Figure 5 trajectories (`ETTh_Imputation.pdf`, verified via `read_file`, has title `"Time Series Imputation (ETTh)"` and identical data to `etth_imputation_1.pdf`).
   * `Energy_0.25_examples.pdf`, `Energy_0.75_examples.pdf`: Additional 28-feature Energy imputation examples at 25% and 75% missingness omitted from Appendix I.
   * `crd.pdf`, `crp.pdf`: Standalone Energy-only cold-start Discriminative (`crd.pdf`) and Predictive (`crp.pdf`) boxplots (verified via `read_file` — identical Energy data to Figure 11's first column, with legend labels `"cold starts"`, `"after restoration"`, `"all available"` instead of Figure 11's `"Cold start"`, `"Irregular training"`, `"Original"`).
