# Figures Inventory — Paper #25: TSDiff (`arXiv:2307.11494v3`)

**Source:** Local arXiv `2307.11494v3.pdf` (24 pages) and `tex_src/neurips/graphs/` (25 graphic files total: 24 compiled PDFs + 1 unused PNG).  
**Epistemic boundary:** All captions, text claims, visual inspections (`read_file`), and vector-stream coordinate reads are extracted strictly from the local paper files (`2307.11494v3.pdf`, `tex_src/**/*.tex`, and `tex_src/neurips/graphs/*`). No external repository or web resource was accessed.

---

## Summary Table of All 25 Graphic Files (17 Compiled Figures + 1 Unused Asset)

| Compiled Figure | Graphic File(s) (`tex_src/neurips/graphs/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `whole_compressed_bluesr.pdf` | p. 2 | `fig:overview` | Conceptual 3-panel workflow schematic (Predict, Refine, Synthesize) | Compiled |
| **Figure 2** | `guidance_camereaready.pdf` | p. 4 | `fig:guidance_overview` | Inference & backbone architecture schematic (Observation Self-Guidance + TSDiff) | Compiled |
| **Figure 3** | `forecasts.pdf` | p. 7 | `fig:example_forecasts` | Empirical forecast examples (`Electricity`, `KDDCup`, `Exchange`) | Compiled |
| **Figure 4** | `Unnorm.pdf` | p. 15 | `fig:laplace` | Analytical heatmaps: Asymmetric Laplace PDF & NLL ($m=0, b=1$) | Compiled |
| **Figure 5** | `forecasts-context.pdf` | p. 18 | `fig:forecasts-with-context` | Empirical diffused full-window predictions (`Electricity`, `KDDCup`, `Exchange`) | Compiled |
| **Figure 6** | `missing_values.pdf` | p. 19 | `fig:missing_value_setup` | Schematic of 3 missing-value masking scenarios (`RM`, `BM-B`, `BM-E`) | Compiled |
| **Figure 7 (a–h)** | `{Solar,Electricity,Traffic,Exchange,M4,KDDCup,UberTLC,Wikipedia}-repstep.pdf` (8 files) | p. 20 | `fig:representative-step` | Empirical bar charts: per-step diffusion loss, mean loss, and representative step $\tau$ | Compiled |
| **Figure 8** | `ref-vs-iter.pdf` | p. 20 | `fig:refinement-vs-iter` | Empirical line plot: Relative CRPS vs. refinement iterations on `Solar` | Compiled |
| **Figure 9** | `conditional.pdf` | p. 21 | `fig:conditional_model` | Architecture schematic of conditional baseline `TSDiff-Cond` | Compiled |
| **Figure 10** | `solar-samples.pdf` | p. 22 | `fig:generated-samples-Solar` | Qualitative synthetic samples grid (`Solar`: Real, TSDiff, TimeGAN, TimeVAE) | Compiled |
| **Figure 11** | `electricity-samples.pdf` | p. 23 | `fig:generated-samples-Electricity` | Qualitative synthetic samples grid (`Electricity`) | Compiled |
| **Figure 12** | `traffic-samples.pdf` | p. 23 | `fig:generated-samples-Traffic` | Qualitative synthetic samples grid (`Traffic`) | Compiled |
| **Figure 13** | `exchange-samples.pdf` | p. 23 | `fig:generated-samples-Exchange` | Qualitative synthetic samples grid (`Exchange`) | Compiled |
| **Figure 14** | `m4-samples.pdf` | p. 23 | `fig:generated-samples-M4` | Qualitative synthetic samples grid (`M4`) | Compiled |
| **Figure 15** | `uber-samples.pdf` | p. 24 | `fig:generated-samples-UberTLC` | Qualitative synthetic samples grid (`UberTLC`) | Compiled |
| **Figure 16** | `kdd-samples.pdf` | p. 24 | `fig:generated-samples-KDDCup` | Qualitative synthetic samples grid (`KDDCup`) | Compiled |
| **Figure 17** | `wiki2000-samples.pdf` | p. 24 | `fig:generated-samples-Wikipedia` | Qualitative synthetic samples grid (`Wikipedia`) | Compiled |
| *(Unused)* | `CRPS.png` | — | *(none)* | Empirical 5×6 heatmap: CRPS vs. `Number of Samples` and `Gradient Scale` | **Not included** in `main.tex` / PDF |

---

## Figure 1: Overview of TSDiff's Use Cases (`whole_compressed_bluesr.pdf`)

* **PDF Location:** Section 1, p. 2 (`neurips/includes/overview.tex` L1–8, `\label{fig:overview}`).
* **Axes / Plotted Datasets / Plotted Models:** Conceptual 3-panel schematic (no empirical datasets or numeric axes).
* **Text / Caption Claims:**
  * Caption (p. 2): Summarizes three use cases of an unconditionally trained TSDiff: **Predict** (conditioning via observation self-guidance, Sec. 3.1), **Refine** (improving base forecaster predictions via the implicit probability density of TSDiff, Sec. 3.2), and **Synthesize** (generating synthetic samples to train downstream forecasters evaluated on real test data, Sec. 4.3).
* **Plot-Read Visual Observations (`read_file`):**
  * **Left (`Predict`):** Shows $\mathbf{y}_{\mathrm{ta}} \sim p_\theta(\mathbf{y}_{\mathrm{ta}}|\mathbf{y}_{\mathrm{obs}})$ with a blue observed segment $\mathbf{y}_{\mathrm{obs}}$ and red forecasted trajectory + uncertainty band $\mathbf{y}_{\mathrm{ta}}$ past a dashed vertical split line. Below is a reverse-step transition $\mathbf{x}^t \to \mathbf{x}^{t-1}$ annotated with $\mathcal{N}(\mathbf{x}^{t-1}; \mu_\theta(\mathbf{x}^t, t), \sigma_t^2 \mathbf{I}) + s\sigma_t^2 \nabla_{\mathbf{x}^t} \log p_\theta(\mathbf{y}_{\mathrm{obs}}|\mathbf{x}^t)$ (consistent with Eq. 10, contrasting with the missing $\sigma_t^2$ covariance in Alg. 1).
  * **Center (`Refine`):** Blue contour map of the energy landscape $E_\theta(\mathbf{y}; \tilde{\mathbf{y}})$ with a white trajectory moving inward from $\mathbf{y}_{(0)}$ through $\mathbf{y}_{(1)}$ to $\mathbf{y}_{(K)}$ (note diagram uses $K$ for total refinement steps, whereas Alg. 2 uses $N$). Small inset plots show an initial point forecast at $\mathbf{y}_{(0)}$ evolving into a forecast with an uncertainty band by $\mathbf{y}_{(K)}$.
  * **Right (`Synthesize`):** Box of 8 red synthetic series drawn from $\mathbf{y} \sim p_\theta(\mathbf{y})$ feeding arrow `Train` → `Downstream model` → arrow `Predict` → real blue context + probabilistic red forecast.

---

## Figure 2: Observation Self-Guidance & TSDiff Architecture (`guidance_camereaready.pdf`)

* **PDF Location:** Section 3, p. 4 (`neurips/includes/model_overview.tex` L1–8, `\label{fig:guidance_overview}`).
* **Axes / Plotted Datasets / Plotted Models:** Conceptual workflow + neural architecture schematic (no numeric axes).
* **Text / Caption Claims:**
  * Caption (p. 4): Predicted noise $\bm{\epsilon}_\theta(\mathbf{x}^t, t)$ first denoises $\mathbf{x}^t$ unconditionally to $\hat{\mathbf{x}}^{t-1}$ and approximates $\mathbf{y}$ as $\hat{\mathbf{y}}$; the reverse step guides $\hat{\mathbf{x}}^{t-1}$ using the log-likelihood of $\mathbf{y}_{\mathrm{obs}}$ under a distribution parameterized by $\hat{\mathbf{y}}$.
  * Section 3 (p. 4): Architecture is based on SSSD (DiffWave modified with S4 layers); input is $\mathbf{x}^t \in \mathbb{R}^{L \times C}$ ($C-1$ appended lags); S4 operates on time dimension, `Conv1x1` on channels.
* **Plot-Read Visual Observations (`read_file`):**
  * **Top Panel (`Observation Self-Guidance`):** Chain $\mathbf{x}^T \to \dots \to \mathbf{x}^t \to \text{TSDiff}$ (with diffusion step $t$ input) $\to \epsilon_\theta(\mathbf{x}^t, t)$, which branches to: (i) unconditional mean/sample $\hat{\mathbf{x}}^{t-1}$, and (ii) one-step clean estimate $\hat{\mathbf{y}} \to s\sigma_t^2 \nabla_{\mathbf{x}^t} \log p_\theta(\mathbf{y}_{\mathrm{obs}}|\mathbf{x}^t)$ (fed also by $\mathbf{y}_{\mathrm{obs}}$). The two branches sum at `+` to yield $\mathbf{x}^{t-1} \to \dots \to \mathbf{y}$. Small waveforms above depict progression from pure Gaussian noise at $\mathbf{x}^T$ to clean blue context + red forecast at $\mathbf{y}$.
  * **Bottom Panel (`TSDiff Architecture`):**
    * $\mathbf{x}^t \to \text{Conv1x1} \to \text{ReLU}(R)$ enters $N$ stacked residual blocks (Appendix B.3 sets $N = 3$ residual layers, 64 channels).
    * Diffusion step $t$ embedding passes through $\text{Conv1x1} \to \text{Swish}(S) \to \text{Conv1x1} \to \text{Swish}(S)$ before entering each block via a block-local $\text{Conv1x1}$, added (`+`) to the block input.
    * Inside each residual block: sum $\to \text{S4}$ layer $\to$ gated activation split into $\text{Sigmoid}(\sigma)$ and $\text{tanh}(T)$, combined via element-wise multiplication ($\odot$) $\to$ splits into two parallel $\text{Conv1x1}$ projections: (a) upper residual path added (`+`) back to block input, and (b) lower skip path summed across all $N$ blocks (`+`).
    * Output head: summed skip outputs $\to \text{Conv1x1} \to \text{ReLU}(R) \to \text{Conv1x1} \to \epsilon_\theta(\mathbf{x}^t, t)$.
    * **Visual note:** The optional *"skip connection from input to output for some datasets"* mentioned in Appendix B.3 (p. 17) is **not depicted** in Figure 2.

---

## Figure 3: Example Forecasts Generated by TSDiff-Q (`forecasts.pdf`)

* **PDF Location:** Section 4.1, p. 7 (`neurips/sections/results.tex` L9–16, `\label{fig:example_forecasts}`).
* **Axes / Plotted Datasets / Plotted Models:** 3 stacked time-series panels for `TSDiff-Q` on single test windows from `Electricity` (top), `KDDCup` (middle), and `Exchange` (bottom). Legend: blue line = `Ground Truth`, red line = `Median Forecast`, light gray shaded region = `Forecast Horizon`, pink band = `90% Interval`.
* **Text / Caption Claims:**
  * Caption (p. 7): Example forecasts generated by `TSDiff-Q` for time series in `Electricity`, `KDDCup`, and `Exchange` — three datasets with different frequencies and/or prediction lengths.
* **Plot-Read Visual Observations (`read_file`):**
  * **Electricity (top):** Hourly data; cropped context spans Aug `26`–`01 Sep` (~6 days), forecast horizon spans `01 Sep`–`02 Sep` (24 steps, Y-axis `~80–200`). Median forecast tracks the diurnal trough (`~85`) and double peak (`~170`) closely; the 90% interval encompasses nearly the entire ground-truth curve except the highest afternoon spike (`~195`), which slightly pokes above the 90% upper bound.
  * **KDDCup (middle):** Hourly data; cropped context spans `25 Mar`–late `29 Mar`, forecast horizon spans late `29 Mar`–late `31 Mar` (48 steps, Y-axis `0–200`). Median captures both daily AQI cycles; the 90% band covers both peaks (`~115`, `~130`), though during the trough between `30` and `31` where ground truth flattens at `0`, the median stays around `~30–35` and the 90% band includes slightly positive values while dipping near `0` at the lower edge.
  * **Exchange (bottom):** Daily/weekday data; cropped context spans `Oct` 2012–mid-`Apr` 2013, forecast horizon spans mid-`Apr`–late `May` 2013 (30 steps, Y-axis `~0.97–1.06`). Median stays nearly flat around `1.03–1.04`, tracking the ground truth (`~1.03–1.045`) within a smooth `±0.02` 90% interval.

---

## Figure 4: Unnormalized Asymmetric Laplace PDF and NLL (`Unnorm.pdf`)

* **PDF Location:** Appendix A.1, p. 15 (`neurips/sections/appendix.tex` L8–17, `\label{fig:laplace}`).
* **Axes / Plotted Datasets / Plotted Models:** Two side-by-side 2D analytical heatmaps (no empirical dataset): X-axis $\kappa \in [0.0, 1.0]$ (ticks every `0.2`), shared Y-axis $z \in [-10, 10]$ (ticks `-10, -6, -2, 2, 6, 10`, note Y-axis runs top-to-bottom from `-10` at top to `+10` at bottom).
* **Text / Caption Claims:**
  * Caption (p. 15): Probability density function (PDF) and negative log-likelihood (NLL) of the unnormalized Asymmetric Laplace Distribution for different quantile levels ($\kappa$) with $m = 0$ and $b = 1$.
* **Plot-Read Visual Observations (`read_file`):**
  * **Left `(a) PDF`:** Colorbar `[0, 1.0]` (`inferno`-style colormap). Peaks at `1.0` along the horizontal line $z = 0$ for all $\kappa$; as $\kappa \to 0$, high density extends downward toward positive $z$ (decay rate $\kappa$); as $\kappa \to 1$, high density extends upward toward negative $z$ (decay rate $1 - \kappa$); symmetric around $z = 0$ at $\kappa = 0.5$.
  * **Right `(b) NLL`:** Colorbar `[0, 10]`. Zero (black) along $z = 0$; rises linearly to `10` in the top-left corner ($z = -10, \kappa = 0$, where $(\kappa - 1)z = 10$) and bottom-right corner ($z = +10, \kappa = 1$, where $\kappa z = 10$), visually confirming the pinball loss $\max\{\kappa z, (\kappa - 1)z\} \ge 0$.

---

## Figure 5: Full-Window Diffused Predictions by TSDiff-Q (`forecasts-context.pdf`)

* **PDF Location:** Appendix B.3, p. 18 (`neurips/sections/appendix.tex` L129–134, `\label{fig:forecasts-with-context}`).
* **Axes / Plotted Datasets / Plotted Models:** Same 3 test examples as Figure 3 (`Electricity`, `KDDCup`, `Exchange`), now displaying the **entire context window** plus forecast horizon with TSDiff-Q's diffused output overlaid across *both* observed context and target horizon. Legend: `Ground Truth` (blue), `Median Prediction` (red), `Forecast Horizon` (gray), `90% Interval` (pink).
* **Text / Caption Claims:**
  * Main text (Sec. 4.1, p. 7) & Appendix B.3 (p. 18): Self-guidance imposes a soft constraint on observed timesteps, so diffused values are not guaranteed to match observations, *"In practice we observed that the diffused values were close to the observations for our selected values of $s$, as shown in Fig. 5"* / *"Fig. 5 shows that diffused time series from TSDiff-Q align closely with the observations."*
* **Plot-Read Visual Observations (`read_file`):**
  * **Electricity (top, `18 Aug`–`02 Sep`, 336+24 = 360 h):** Diffused median closely tracks all 14 daily context cycles; the 90% interval on the observed context is narrow (`~±10–20`) compared to the forecast horizon, though sharp peaks occasionally exceed the diffused median slightly.
  * **KDDCup (middle, `17 Mar`–`31 Mar`, 312+48 = 360 h):** Extremely tight alignment across the entire observed context (`17–29 Mar`); the red median virtually overlaps the blue ground truth with almost invisible 90% band width on the observed context, abruptly widening at the dashed forecast boundary (`29 Mar`).
  * **Exchange (bottom, late `Nov 2011`–`May 2013`, 360+30 = 390 steps):** **Visual discrepancy with prose claim of "close alignment":** Even across the *observed* context window (despite `Exchange` using the maximum quantile guidance scale $s = 8$, Table 7), the diffused `Median Prediction` noticeably **oversmooths** local fluctuations (e.g., failing to follow sharp dips below `0.97` in Feb/Apr 2012 and peaks above `1.07` in Mar 2012), and the `90% Interval` remains **wide (`~±0.03–0.05`) throughout the entire observed context**, nearly as wide as in the forecast horizon!
  * **Calendar-frequency clue from Exchange X-axis:** The 360-step observed context spans ~16.5 calendar months (late Nov 2011 to mid-Apr 2013), corresponding to **~360 weekday/business days** (`~21.7` weekdays/month), indicating GluonTS `exchange_rate_nips` uses business-day (`B`) frequency despite Table 5 listing `Freq. = D`.

---

## Figure 6: Missing-Value Masking Scenarios (`missing_values.pdf`)

* **PDF Location:** Appendix B.3, p. 19 (`neurips/sections/appendix.tex` L155–160, `\label{fig:missing_value_setup}`).
* **Axes / Plotted Datasets / Plotted Models:** 3 stacked panels (`RM`, `BM-B`, `BM-E`) on an illustrative 390-step daily-length sequence (`0` to `390`, ticks every `30`; dashed forecast split at `t = 360`, forecast horizon `360–390`). Legend: blue = `Context`, red = `Ground Truth` (in horizon), light gray = `Forecast Horizon`, dark gray = `Missing Values`.
* **Text / Caption Claims:**
  * Caption (p. 19) & Appendix B.3 (p. 18): Illustrates the 3 missing-value scenarios where 50% of context timesteps are masked during inference: Random Missing (`RM`), Blackout Missing at Beginning (`BM-B`), and Blackout Missing at End (`BM-E`).
* **Plot-Read Visual Observations (`read_file`):**
  * **Top (`RM`):** Vertical dark-gray missing-value strips scattered irregularly across `[0, 360)` covering ~50% of steps (some adjacent strips form short clusters of 2–5 missing steps).
  * **Middle (`BM-B`):** Solid contiguous dark-gray missing block covering exactly the first half of context `[0, 180)`, leaving `[180, 360)` fully observed before the forecast horizon `[360, 390)`.
  * **Bottom (`BM-E`):** Leaves `[0, 180)` observed and masks exactly the second half of context `[180, 360)` contiguously right up to the forecast boundary `t = 360` (creating an effective 210-step gap across `[180, 390)`).

---

## Figure 7 (Subfigures a–h): Per-Step Diffusion Loss & Representative Step $\tau$ (`*-repstep.pdf`)

* **PDF Location:** Appendix B.3, p. 20 (`neurips/sections/appendix.tex` L187–199, `\label{fig:representative-step}`).
* **Graphic Files (8 PDFs):** `Solar-repstep.pdf`, `Electricity-repstep.pdf`, `Traffic-repstep.pdf`, `Exchange-repstep.pdf`, `M4-repstep.pdf`, `KDDCup-repstep.pdf`, `UberTLC-repstep.pdf`, `Wikipedia-repstep.pdf`.
* **Axes / Plotted Datasets / Plotted Models:** 8 separate bar charts (3+3+2 grid), one per GluonTS dataset for unconditional `TSDiff`. X-axis: `Diffusion Step (t)` spanning `0` to `100` (100 bars at `t = 0, 1, ..., 99`). Y-axis: `Loss` (dataset-specific scale, `0` up to `0.13–1.0`). Legend: red dashed horizontal line = `Average Loss`, blue bars = `Loss Per Diffusion Step`, single green bar = `Representative Step`.
* **Text / Caption Claims:**
  * Caption (p. 20) & Appendix B.3 (p. 19): Shows the loss per diffusion step $t$, average loss across steps, and representative diffusion step $\tau$ (closest to average loss, Eq. 19), computed on a randomly sampled batch of `1024` training datapoints (`≈13 s` per dataset on a single Tesla T4 GPU). Exact integer values of $\tau$ are **not tabulated** anywhere in the paper text.
* **Plot-Read Visual & Exact Vector-Extracted Observations (`read_file` + PDF vector coordinates):**
  * Across all 8 datasets, denoising MSE loss is sharply monotonically decreasing from $t = 0$ (highest loss, lowest noise level $\beta_1 = 0.0001$) toward near-zero at $t = 99$ ($\beta_{100} = 0.1$).
  * **Indexing note:** Each plot contains **100 bars** plotted at 0-based indices `t = 0, 1, ..., 99` (whereas Sec. 2.1 and Table 6 use 1-based notation $t \in \{1, \dots, 100\}$ with $\beta_1, \beta_{100}$). Below are the exact values read directly from the embedded matplotlib vector paths (verified: `mean(100 blue bars) == red dashed line` to 4 decimal places on all 8 datasets):

| Subfigure | Dataset | Bars Plotted ($t$) | Representative Step $\tau$ (0-indexed plot $t$) | 1-indexed Step ($\tau + 1$) | Loss at $t = 0$ | Mean Loss (Red Dashed Line) | Loss at $t = \tau$ (Green Bar) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **(a)** | `Solar` | `0..99` (100) | **31** | 32 | `0.4694` | `0.0515` | `0.0511` |
| **(b)** | `Electricity` | `0..99` (100) | **22** | 23 | `0.5639` | `0.0373` | `0.0382` |
| **(c)** | `Traffic` | `0..99` (100) | **25** | 26 | `0.7570` | `0.0560` | `0.0569` |
| **(d)** | `Exchange` | `0..99` (100) | **15** | 16 | `0.1318` | `0.0041` | `0.0041` |
| **(e)** | `M4` | `0..99` (100) | **22** | 23 | `0.5627` | `0.0451` | `0.0452` |
| **(f)** | `KDDCup` | `0..99` (100) | **30** | 31 | `0.8563` | `0.0884` | `0.0882` |
| **(g)** | `UberTLC` | `0..99` (100) | **37** | 38 | `0.8183` | `0.1177` | `0.1178` |
| **(h)** | `Wikipedia` | `0..99` (100) | **27** | 28 | `0.9573` | `0.0958` | `0.0953` |

---

## Figure 8: Relative CRPS vs. Refinement Iterations on Solar (`ref-vs-iter.pdf`)

* **PDF Location:** Appendix B.3, p. 20 (`neurips/sections/appendix.tex` L203–208, `\label{fig:refinement-vs-iter}`).
* **Axes / Plotted Datasets / Plotted Models:** Single dataset (`Solar`), 4 base forecasters (`Seasonal Naive` blue, `DeepAR` green, `Linear` orange, `Transformer` salmon/red) with vertical error bars across 8 iteration counts (`0, 1, 5, 10, 15, 20, 25, 30`). X-axis: `Refinement Iterations` (`0` to `30`). Y-axis: `Refined CRPS / Baseline CRPS` (`0.91` to `1.01`).
* **Text / Caption Claims:**
  * Caption (p. 20) & Appendix B.3 (p. 19): Immediate improvement is observed after 1 iteration for point forecasters (`Seasonal Naive`, `Linear`), whereas `DeepAR` and `Transformer` exhibit gradual enhancements. Analysis conducted solely on `Solar` led authors to fix `20` refinement iterations for all datasets and base forecasters.
  * **Omission:** Neither the caption nor Appendix B.3 specifies **which of the four refinement variants** (`LMC-MS`, `LMC-Q`, `ML-MS`, `ML-Q`) is plotted here.
* **Plot-Read Visual & Exact Vector-Extracted Observations (`read_file` + PDF vector coordinates):**
  * **Subtle non-monotonicity at `iter = 1`:** Contrary to a purely "gradual enhancement" narrative, **both probabilistic base models worsen above `1.00` at iteration 1** (`DeepAR = 1.0048 ± 0.0012`, `Transformer = 1.0029 ± 0.0024`) before dropping below `1.00` by iteration 5!
  * **Variant identification check:** Comparing `iter = 20` ratios against Table 3 `Solar` scores (`Base`: `0.512`, `0.569`, `0.389`, `0.419`) yields `0.9374 × 0.512 = 0.4800` (Table 3 `ML-Q = 0.480`), `0.9163 × 0.569 = 0.5214` (Table 3 `ML-Q = 0.523`), `0.9926 × 0.389 = 0.3861` (Table 3 `ML-Q = 0.386`), and `0.9876 × 0.419 = 0.4138` (Table 3 `ML-Q = 0.413`), matching **`ML-Q`** (not `LMC-MS` or `ML-MS`, under which DeepAR degrades to `0.398` / `0.402`, i.e., `>1.02`!).
  * **Exact vector-read table (`Refined CRPS / Baseline CRPS ± error bar half-width`):**

| Iterations | `Seasonal Naive` (blue) | `Linear` (orange) | `DeepAR` (green) | `Transformer` (red) |
| :---: | :---: | :---: | :---: | :---: |
| **0** | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` |
| **1** | `0.9856 ± 0.0027` | `0.9428 ± 0.0012` | `1.0048 ± 0.0012` | `1.0029 ± 0.0024` |
| **5** | `0.9668 ± 0.0066` | `0.9270 ± 0.0035` | `0.9987 ± 0.0022` | `0.9958 ± 0.0035` |
| **10** | `0.9524 ± 0.0096` | `0.9210 ± 0.0050` | `0.9943 ± 0.0024` | `0.9907 ± 0.0040` |
| **15** | `0.9441 ± 0.0116` | `0.9179 ± 0.0056` | `0.9939 ± 0.0025` | `0.9892 ± 0.0046` |
| **20** | `0.9374 ± 0.0133` | `0.9163 ± 0.0061` | `0.9926 ± 0.0025` | `0.9876 ± 0.0047` |
| **25** | `0.9325 ± 0.0145` | `0.9150 ± 0.0065` | `0.9921 ± 0.0027` | `0.9869 ± 0.0050` |
| **30** | `0.9285 ± 0.0154` | `0.9140 ± 0.0069` | `0.9917 ± 0.0028` | `0.9864 ± 0.0050` |

  * Notice `Seasonal Naive` is still steadily declining between 20 (`0.9374`) and 30 (`0.9285`) iterations with growing error bars (`±0.0133 → ±0.0154`), whereas `Linear`, `DeepAR`, and `Transformer` largely plateau after ~15–20 iterations.

---

## Figure 9: Conditional Baseline Architecture — TSDiff-Cond (`conditional.pdf`)

* **PDF Location:** Appendix B.4, p. 21 (`neurips/sections/appendix.tex` L211–216, `\label{fig:conditional_model}`).
* **Axes / Plotted Datasets / Plotted Models:** Neural architecture schematic for `TSDiff-Cond` (no numeric axes).
* **Text / Caption Claims:**
  * Caption (p. 21) & Appendix B.4 (pp. 21–22): Incorporates conditioning input $\mathbf{c}$ (observed context concatenated with an observation mask) via a `Conv1x1` layer added **after** the `S4` layer (before gated `sigmoid/tanh`) inside each of the $N$ residual blocks (differing from SSSD which places S4 both before and after conditioning addition).
* **Plot-Read Visual Observations (`read_file`):**
  * Identical backbone to Figure 2 (`TSDiff Architecture`), adding an input rail $\mathbf{c}$ at the top that feeds a `Conv1x1` block inside each of the $N$ residual blocks and adds (`+`) into the main stream directly between the `S4` layer and the `σ / T` gated activation split.
  * **Diagram Notation Error:** The output arrow on the right is labeled **`\epsilon_\theta(\mathbf{x}^t, t)`** — omitting the conditioning argument $\mathbf{c}$ (should be $\epsilon_\theta(\mathbf{x}^t, t, \mathbf{c})$), evidently copied unmodified from Figure 2.

---

## Figures 10–17: Qualitative Comparison of Synthetic Time Series (`*-samples.pdf`)

* **PDF Locations:** Appendix C, pp. 22–24 (`neurips/sections/appendix.tex` L247–294, `\label{fig:generated-samples-*}`).
* **Common Layout & Axes:** Each figure is a **5 × 4 grid** (5 independent univariate sample curves per column; columns left-to-right: `Real` in blue, `TSDiff` in red, `TimeGAN` in red, `TimeVAE` in red). X-axis shows timesteps `0` to `360` (ticks `0, 100, 200, 300`) for the 6 hourly datasets (`Solar`, `Electricity`, `Traffic`, `M4`, `UberTLC`, `KDDCup`) and `0` to `390` (ticks `0, 100, 200, 300, 400`) for the 2 daily datasets (`Exchange`, `Wikipedia`). **Y-axis ticks and scale units are completely omitted** in all 8 figures (each subplot appears individually auto-scaled vertically, so absolute amplitude fidelity cannot be read from these plots).
* **Text / Caption Claims (Appendix C, p. 22):**
  * Generated samples from `TSDiff` closely resemble real samples across all datasets and surpass baselines.
  * On `Solar` (Fig. 10), `TSDiff` captures nighttime zero-production flats and diverse peak heights, whereas `TimeVAE` and `TimeGAN` are more homogeneous and fail to capture zeros precisely.
  * `TimeGAN` suffers mode collapse on `Electricity`, `M4`, and `UberTLC`, whereas `TSDiff` consistently generates diverse, realistic samples.
* **Per-Figure Plot-Read Visual Observations (`read_file`):**
  * **Figure 10 — `Solar` (`solar-samples.pdf`, p. 22, $L=360$):** `Real` shows 15 daily bell-shaped daytime peaks separated by flat nighttime zeros with large cloud-induced peak-height variation. `TSDiff` reproduces flat nighttime zero baselines and substantial day-to-day peak variability (including partially cloudy ragged shapes, e.g., row 4). `TimeGAN` captures approximate diurnal periodicity and near-flat nights but produces overly uniform, sharp-edged/clipped peaks with occasional minor glitches at zero. `TimeVAE` produces overly smooth, nearly identical sinusoidal-like arches with slight nonzero ripples at nighttime troughs.
  * **Figure 11 — `Electricity` (`electricity-samples.pdf`, p. 23, $L=360$):** `Real` displays crisp 24-hour multi-modal daily load profiles (double-peaked/square-wave plateaus with weekend dips). `TSDiff` preserves diverse daily profile shapes (both sharp peaks and flat-topped plateaus) and multi-day modulation. `TimeGAN` generates noisy, repetitive square-like oscillations with degraded shape diversity across the 5 rows (consistent with text claim of partial mode collapse). `TimeVAE` shows mixed outputs: some rows show blocky cycles (row 1), one row drifts smoothly without clear 24-hour cycles (row 2), and row 5 collapses to a near-pure sine wave.
  * **Figure 12 — `Traffic` (`traffic-samples.pdf`, p. 23, $L=360$):** `Real` exhibits bimodal daily rush-hour peaks (`M`-shaped daily waves) plus occasional sharp outlier spikes and lower weekend humps. `TSDiff` captures realistic bimodal cycles, sporadic spikes, and diverse wave profiles across the 5 rows. `TimeGAN` captures spiky periodic behavior but with noisier/more irregular valley structures. `TimeVAE` generates cleaner periodic double-peaks, though with visibly smoother, more repetitive envelopes than `Real`.
  * **Figure 13 — `Exchange` (`exchange-samples.pdf`, p. 23, $L=390$):** `Real` exhibits classic non-stationary financial random-walk trajectories with fine-grained high-frequency jitter. `TSDiff` closely matches both macroscopic non-stationary drifts and local high-frequency roughness. `TimeGAN` produces erratic step-like artifacts, flat saturation plateaus, and abrupt vertical cliff drops near the right boundary (rows 2 and 5). `TimeVAE` generates visibly oversmoothed low-frequency curves lacking high-frequency daily volatility. *(Note: despite visually superior random-walk realism in Fig. 13, `TSDiff` underperforms both `TimeGAN` and `TimeVAE` on `Exchange` in Table 4 TSTR for DeepAR and Transformer!)*
  * **Figure 14 — `M4` (`m4-samples.pdf`, p. 23, $L=360$):** `Real` mixes clean high-amplitude diurnal sine-like curves (rows 2, 4, 5) with more irregular multi-modal curves (rows 1, 3). `TSDiff` generates both clean periodic waves (rows 2, 3, 5) and irregular non-stationary variations (rows 1, 4). **`TimeGAN` exhibits severe, complete mode collapse**: all 5 samples jump sharply from a brief oscillation near $t=0$ onto a near-flat, slightly upward-sloping line across $t \in [15, 360]$! `TimeVAE` captures strong periodic oscillations across all 5 rows, though with less diversity in non-periodic shapes than `Real`.
  * **Figure 15 — `UberTLC` (`uber-samples.pdf`, p. 24, $L=360$):** `Real` contains highly diverse discrete count series — including very sparse integer-valued series (0, 1, 2 spikes in rows 1 and 5) alongside dense diurnal pickup series (rows 2–4). `TSDiff` reproduces bursty, skewed spikes and moderate diurnal patterns, **but fails to reproduce the exact sparse discrete zero/integer plateaus seen in `Real` rows 1 and 5** (all 5 `TSDiff` rows look continuously noisy/dense). `TimeGAN` collapses to extremely dense, high-frequency vertical comb-like spikes repeated nearly identically across all 5 rows. `TimeVAE` oversmooths into sinusoidal waves (rows 1–3, 5) or continuous Gaussian-like noise (row 4), missing sparse count structure entirely.
  * **Figure 16 — `KDDCup` (`kdd-samples.pdf`, p. 24, $L=360$):** `Real` shows irregular multi-day AQI episodes, flat low-pollution plateaus, and intermittent sharp peaks. `TSDiff` reproduces multi-scale irregular bursts and varying volatility realistically. `TimeGAN` shows long flat zero-stuck regimes punctuated by choppy bursts (rows 1, 2, 5). `TimeVAE` produces overly smooth, broad low-frequency hills missing sharp AQI transients.
  * **Figure 17 — `Wikipedia` (`wiki2000-samples.pdf`, p. 24, $L=390$):** `Real` exhibits sparse viral page-view spikes atop low weekly-oscillating baselines (rows 1, 3, 5) or steady noisy levels (rows 2, 4). `TSDiff` closely reproduces both isolated viral spikes on calm baselines (rows 1, 3, 4) and clear 7-day periodic ripples (rows 2, 5). `TimeGAN` produces repetitive artificial oscillations with isolated narrow needles and near-flat stretches. `TimeVAE` fails completely to generate sharp viral spikes, producing either slow trends/waves (rows 4, 5) or uniform dense noise (rows 1–3).

---

## Unused Image Asset: `CRPS.png`

* **Location:** `tex_src/neurips/graphs/CRPS.png` (`49,204` bytes). **Not referenced** in `main.tex`, `neurips/sections/*.tex`, or `neurips/includes/*.tex`, and **absent from `2307.11494v3.pdf`**.
* **Visual Inspection Details (`read_file`):**
  * Seaborn blue heatmap (5 rows × 6 columns) with colorbar spanning `~0.35` to `~0.88`.
  * **Y-axis:** `Number of Samples` (`4, 8, 16, 32, 64`).
  * **X-axis:** `Gradient Scale` (`1/32, 2/32, 3/32, 4/32, 5/32, 6/32`) — note `{2/32, 3/32, 4/32, 5/32}` matches the exact Mean Square self-guidance tuning grid reported in Appendix B.3 (p. 18)!
  * **Dataset / Model:** Unlabeled in the PNG; CRPS range (`0.3305–0.4234` for well-behaved cells, exploding at `6/32` with small sample counts) matches the magnitude of `Solar` or `KDDCup`.
  * **Exact Printed Cell Values:**

| Number of Samples \ Gradient Scale | `1/32` | `2/32` | `3/32` | `4/32` | `5/32` | `6/32` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4** | `0.4234` | `0.4173` | `0.4164` | `0.415` | `0.414` | `0.8809` |
| **8** | `0.3899` | `0.373` | `0.3796` | `0.3757` | `0.3734` | `0.4546` |
| **16** | `0.3636` | `0.3541` | `0.3477` | `0.3569` | `0.3527` | `0.3733` |
| **32** | `0.3522` | `0.3435` | `0.34` | `0.3407` | `0.3428` | `0.3557` |
| **64** | `0.3487` | `0.3425` | `0.3387` | `0.3379` | `0.3394` | `0.3305` |

  * Shows CRPS steadily improving as sample count rises from `4 → 64`, while large MS gradient scale (`6/32`) becomes unstable at small sample counts (`0.8809` at 4 samples, `0.4546` at 8 samples) — likely motivating why Appendix B.3 restricted the reported MS grid to `{2/32, 3/32, 4/32, 5/32}` and selected `4/32`.
