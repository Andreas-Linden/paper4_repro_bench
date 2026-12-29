# Figures Inventory — Paper #32: Nonparametric SBTS (`JMLR 27(58):1–23`, 2026)

**Authoritative Source:** Published JMLR PDF `23-1162.pdf` (23 pages; Submitted 9/23, Revised 7/25, Published 1/26), visually inspected page-by-page via 180 DPI (`pdftoppm`) and 300 DPI zoomed renders (`Figures 5, 11, 14`). Preprint cross-check: `arXiv:2304.05093v1` (21 pages, 2023-04-11).  
**Epistemic boundary:** All captions, text claims, and direct plot-read observations in this file were extracted strictly from local JMLR and arXiv PDFs during Stage 1. Zero GitHub repositories or external code files were accessed.

---

## Summary Table of All 14 Compiled JMLR Figures (+ 3 Removed Preprint-Only Figures)

| Compiled Figure | PDF Page | Section | Type | Status in JMLR 2026 PDF |
| :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | p. 10 | §4.1 | Neural network architecture schematic (LSTM + FFNN drift approximator) | Compiled |
| **Figure 2** | p. 13 | §5.2 | Toy 3-step AR model: 3 pairwise joint KDE contour + marginal density plots | Compiled |
| **Figure 3** | p. 15 | §5.4 | GARCH (actually ARCH(2)): 4 reference vs 4 SBTS sample paths (`N = 60`) | Compiled |
| **Figure 4** | p. 15 | §5.4 | GARCH (ARCH(2)): joint scatter plot of `(X_{t_1}, X_{t_N})` (SBTS vs Data) | Compiled |
| **Figure 5** | p. 16 | §5.4 | GARCH (ARCH(2)): marginal KS p-values (left) & correlation-diff mean±std (right) | Compiled |
| **Figure 6** | p. 16 | §5.5 | Fractional Brownian Motion (`H = 0.1`): 4 reference vs 4 SBTS sample paths (`N = 60`) | Compiled |
| **Figure 7** | p. 17 | §5.5 | FBM (`H = 0.1`): 60×60 covariance matrix heatmaps (FBM vs SBTS) | Compiled |
| **Figure 8** | p. 17 | §5.5 | FBM (`H = 0.1`): empirical quadratic variation histogram & KDE (`SBTS` vs `fBm`) | Compiled |
| **Figure 9** | p. 18 | §5.6 | Conceptual workflow diagram of deep hedging backtest (`80/10/10` split) | Compiled |
| **Figure 10** | p. 19 | §5.6 | Apple (`AAPL`): 4 real vs 4 SBTS normalized price paths (`N = 60`) | Compiled |
| **Figure 11** | p. 19 | §5.6 | Apple (`AAPL`): log-log return tail distribution `P(|R| ≥ x)` (`Data`, `SBTS`, `Gaussian`) | Compiled |
| **Figure 12** | p. 19 | §5.6 | Apple (`AAPL`): quadratic variation histogram & KDE (`Data` vs `SBTS`) | Compiled |
| **Figure 13** | p. 20 | §5.6 | Apple (`AAPL`): 60×60 empirical covariance matrix heatmaps (`Real` vs `SBTS`) | Compiled |
| **Figure 14** | p. 21 | §5.6 | Deep hedging PnL KDE backtests on Validation set (left) and Test set (right) | Compiled |
| *(Preprint Figs. 15–17)* | *(arXiv v1 p. 19)* | *(arXiv v1 §6)* | Static MNIST (`28×28`) and sequential MNIST (`14×14`, `t_1..t_6`) qualitative panels | **Removed in JMLR 2026** |

---

## Figure 1: Architecture of the Neural Network

* **PDF Location:** Section 4.1, p. 10.
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical architecture schematic (no numeric axes).
* **Caption & Text Claims:**
  * Caption (p. 10): *"Architecture of the neural network"*.
  * Section 4.1 (pp. 10–11): Proposes an alternative neural approximator for the numerator and denominator conditional expectations in Eq. (3.6) for high-dimensional `(d, N)` settings: an LSTM $\psi_{\theta_r}$ maps past trajectory $\mathbf{x}_i \in (\mathbb{R}^d)^i$ to a $k$-dimensional hidden vector $p_{t_i} = \psi_{\theta_r}(\mathbf{x}_i)$, which is concatenated with $(x, t)$ and fed into a feed-forward neural network $\Psi_{\theta_f} \in \mathrm{NN}_{d+k+1, d}$.
* **Plot-Read Observations (`read_file` on `page-10.png`):**
  * Horizontal flow diagram with pink circular inputs (`x_i` on left, `x, t` below), blue rectangular blocks (`LSTM`, `FFNN`), and green circular `Concat` node.
  * Arrow from `LSTM` to `Concat` is labeled `p_i` (whereas text on p. 10 writes $p_{t_i}$).
  * Output arrow from `FFNN` is labeled $\Psi_{\theta_f}(t, \psi_{\theta_r}(\mathbf{x}_i), x)$.
  * **Empirical status:** This architecture is **never evaluated in any experiment in Section 5**.
* **Scientific Claim:** Shows how path-dependent drift estimation can be parameterized via LSTM+FFNN when kernel regression suffers from the curse of dimensionality.

---

## Figure 2: Toy AR(3) Pairwise Joint & Marginal Distributions

* **PDF Location:** Section 5.2, p. 13.
* **Axes / Plotted Datasets / Plotted Models:** 3 side-by-side bivariate joint-density contour panels with marginal KDE strips on top and right edges (`Data` dark navy blue vs `SBTS` terracotta/orange-brown):
  * Left: `(X_{t_1}, X_{t_2})` (`X_{t_1} ∈ [0.3, 1.1]`, `X_{t_2} ∈ [-1.1, -0.2]`).
  * Middle: `(X_{t_1}, X_{t_3})` (`X_{t_1} ∈ [0.3, 1.1]`, `X_{t_3} ∈ [1.0, 2.3]`).
  * Right: `(X_{t_2}, X_{t_3})` (`X_{t_2} ∈ [-1.1, -0.2]`, `X_{t_3} ∈ [1.0, 2.3]`).
* **Caption & Text Claims:**
  * Caption (p. 13): *"Comparison between the true and generated distribution for each couple $(X_{t_i}, X_{t_j})$ with $i, j \in \llbracket 1, 3 \rrbracket$ with $i \neq j$"*.
  * Section 5.2 (p. 13): Toy nonlinear 3-step AR model ($b=0.7, \sigma_1=0.1, \sigma_2=\sigma_3=0.05, \beta_1=\beta_2=-1$), $M = 1,000$ training samples, quartic kernel $h = 0.05$, $N_\pi = 100$, generating `500` SBTS paths in `8` seconds; claims SBTS accurately recovers true marginals and pairwise correlations.
* **Plot-Read Observations (`read_file` on `page-13.png`):**
  * Left `(X_{t_1}, X_{t_2})`: Strong negative elliptical correlation centered near `(0.7, -0.7)`; orange SBTS contours sit almost directly on top of navy Data contours.
  * Middle `(X_{t_1}, X_{t_3})`: Strong positive elongated correlation centered near `(0.7, 1.54)` (consistent with $\mathbb{E}[X_{t_3}] = -(-0.7) + \sqrt{0.7} \approx 1.537$); SBTS contours slightly smoother/narrower at extreme tails.
  * Right `(X_{t_2}, X_{t_3})`: Strong negative correlation centered near `(-0.7, 1.54)`; top and right marginal KDEs for `Data` and `SBTS` overlap tightly with minor peak height differences on `X_{t_3}` (consistent with Table 1 KS p-values `0.98, 0.74, 0.90`).
* **Scientific Claim:** Visual evidence that nonparametric kernel SBTS recovers nonlinear 3-step joint and marginal distributions on a low-dimensional synthetic process.

---

## Figure 3: GARCH (ARCH(2)) Reference vs SBTS Sample Paths

* **PDF Location:** Section 5.4, p. 15.
* **Axes / Plotted Datasets / Plotted Models:** 2 side-by-side trajectory panels (`time` `0–60`, Y-axis `-0.8` to `0.8` labeled `Garch` left and `SBTS` right), each plotting 4 colored sample paths (blue, orange, green, red) plus dashed black zero line.
* **Caption & Text Claims:**
  * Caption (p. 15): *"Samples path of reference GARCH (left) and generator SBTS (right)"*.
  * Section 5.4 (pp. 14–15): Model $X_{t_{i+1}} = \sigma_{t_{i+1}}\varepsilon_{t_{i+1}}$, $\sigma_{t_{i+1}}^2 = \alpha_0 + \alpha_1 X_{t_i}^2 + \alpha_2 X_{t_{i-1}}^2$ with $\alpha_0=5, \alpha_1=0.4, \alpha_2=0.1$, $\varepsilon_{t_i} \sim \mathcal{N}(0, 0.1)$, $N=60$, $M=1,000$, $N_\pi=100$, $h=0.2$, runtime `120s` for `1,000` paths.
* **Plot-Read Observations (`read_file` on `page-15.png`):**
  * **CRITICAL SCALE ANOMALY:** All 4 `Garch` reference paths oscillate within `[-0.62, +0.62]` (empirical SD `~0.22`), and `SBTS` paths oscillate within `[-0.55, +0.76]`. Under the paper's written variance $\text{Var}(\varepsilon) = 0.1$, stationary $\text{Var}(X) = 5(0.1)/(1 - 0.05) \approx 0.526 \Rightarrow \text{SD}(X) \approx 0.725$ (which would routinely exceed `±1.5`, well outside the `[-0.8, 0.8]` y-axis!). By contrast, if `0.1` was passed as **standard deviation** (`np.random.normal(0, 0.1)`, $\text{Var}(\varepsilon)=0.01$), stationary $\text{SD}(X) = \sqrt{0.05/0.995} \approx 0.224$ — matching Figure 3's `[-0.6, +0.6]` range exactly!
  * Visually, both panels show similar zero-mean rapid sign-flipping oscillations with occasional spikes up to `~0.6–0.75`. Note also that x-axis ticks start at `0` and end at `60` (`61` points or `1..60` with `0` origin).
* **Scientific Claim:** Qualitative visual comparison showing SBTS generates volatility-like noisy paths matching reference amplitude and oscillation character.

---

## Figure 4: GARCH (ARCH(2)) Joint Scatter Plot `(X_{t_1}, X_{t_N})`

* **PDF Location:** Section 5.4, p. 15.
* **Axes / Plotted Datasets / Plotted Models:** Single 2D scatter plot (`X_{t_1} ∈ [-0.85, 0.75]`, `X_{t_N} ∈ [-0.85, 0.85]`); red stars = `SBTS`, black circles = `Data`.
* **Caption & Text Claims:**
  * Caption (p. 15): *"Samples plot of the joint distribution $(X_{t_1}, X_{t_N})$"*.
  * Section 5.4 (p. 15): Displays joint distribution between initial observation $X_{t_1}$ and terminal observation $X_{t_N}$ ($N=60$).
* **Plot-Read Observations (`read_file` on `page-15.png`):**
  * Both `Data` and `SBTS` form an isotropic zero-centered cloud concentrated in `[-0.4, +0.4] × [-0.4, +0.4]` with outer points reaching `±0.75–0.80` (again confirming $\text{SD}(X) \approx 0.22$, i.e., `std = 0.1` for $\varepsilon$ rather than `var = 0.1`).
  * A few red `SBTS` stars reach `X_{t_N} ≈ +0.8` and `-0.7` slightly beyond the outermost black `Data` points vertically, while black `Data` points extend slightly further horizontally to `+0.70` and `-0.82`.
* **Scientific Claim:** Supports recovery of joint start-to-end marginal dispersion over horizon `N = 60`.

---

## Figure 5: GARCH (ARCH(2)) Marginal KS p-values & Correlation Differences

* **PDF Location:** Section 5.4, p. 16 (`fig5_zoom.png` inspected at 300 DPI).
* **Axes / Plotted Datasets / Plotted Models:** 2 side-by-side panels over `Marginal index` `1..60`:
  * Left: `p-value` (`0%–100%`, ticks at `10%, 50%, 100%`, dashed red horizontal line at **`10%`**), black stars for each $i = 1, \dots, 60$.
  * Right: `Correlation` (`-10%` to `+10%`, ticks `-10%, -5%, 0%, 5%, 10%`), black solid curve = `Average`, red shaded band = `Std` (`Average ± Std`).
* **Caption & Text Claims:**
  * Caption (p. 16): *"Left: p-value for the marginals $X_{t_i}$. Right: Difference between the term-by-term empirical correlation from generated samples and reference samples."*
  * Section 5.4 prose (p. 15): Claims the right panel computes the difference between $\rho_i$ and $\hat{\rho}_i$ where $\rho_i$ is *"the sum over $j$ of the empirical correlation between $X_i$ and $X_{t_j}$"* and plots its mean and standard deviation.
* **Plot-Read Observations (`read_file` on `fig5_zoom.png`):**
  * **Left (KS p-values):** All 60 black stars lie **above the red dashed `10%` line** (the two lowest stars sit near `~11–12%` at index `10` and `~14%` at index `33`; next lowest near `~20%` at index `19`, `~35%` at indices `17, 23`, `~42%` at index `38`; the vast majority cluster between `50%` and `100%`). Note that under a true null hypothesis $H_0$, 60 independent KS p-values should be roughly $\text{Uniform}(0, 1)$ (median `50%`, ~6 values below `10%`), whereas here the median is visibly around **`~80%`** and **0/60** fall below `10%` — a hallmark of evaluating generated samples against the **same `M = 1,000` training paths** (in-sample kernel shrinkage toward the training sample rather than an independent out-of-sample test draw!). Also note the dashed red line is at **`10%`**, whereas Section 5.1 cites $\alpha = 5\%$.
  * **Right (Correlation error):** Black `Average` line fluctuates tightly within **`[-0.8%, +0.8%]`** around `0%` across all 60 indices; red shaded `±Std` band stays roughly uniform at **`±2.5%` to `±3.8%`** (`±0.025–0.038`) across indices `1..60`. Visually proves the plotted quantity is the **mean and std over $j$ of entrywise correlation differences** $\hat{C}_{ij} - C_{ij}$, contradicting the prose phrase *"sum over $j$"*.
* **Scientific Claim:** Quantitative evidence that SBTS preserves all 60 time marginals and pairwise temporal correlations of the 60-step ARCH(2) process.

---

## Figure 6: Fractional Brownian Motion (`H = 0.1`) Sample Paths

* **PDF Location:** Section 5.5, p. 16.
* **Axes / Plotted Datasets / Plotted Models:** 2 side-by-side panels (`time` `0–60`, Y-axis `-3` to `+3`, labeled `fBm` left and `SBTS` right), each showing 4 colored rough paths + dashed black zero line.
* **Caption & Text Claims:**
  * Caption (p. 16): *"Samples path of reference FBM (left) and generator SBTS (right)"*.
  * Section 5.5 (p. 16): FBM with Hurst index `H = 0.1`, `N = 60`, `M = 1,000`, `N_π = 100`, `h = 0.05`, runtime `100s` for `1,000` paths.
* **Plot-Read Observations (`read_file` on `page-16.png`):**
  * Both panels display jagged, anti-persistent rough trajectories starting at `0` at `t = 0` and fluctuating mainly in `[-1.5, +2.3]` (consistent with $\text{Var}(B^H_t) = t^{0.2} \in [0, 1]$ on $t \in [0, 1]$, $\text{SD} \le 1$).
  * Visually, `SBTS` paths reproduce the high-frequency jagged increments and anti-persistent mean-reversion of $H = 0.1$ FBM, though the 4 plotted SBTS trajectories appear slightly more bunched together near `t = 35..60` (all four hovering near `[0, +1.5]` around `t = 40..60`, vs wider spread `[-1.5, +2.0]` in reference `fBm`).
* **Scientific Claim:** Qualitative demonstration that SBTS synthesizes non-Markovian rough paths (`H = 0.1`).

---

## Figure 7: Fractional Brownian Motion (`H = 0.1`) Covariance Matrix Heatmaps

* **PDF Location:** Section 5.5, p. 17.
* **Axes / Plotted Datasets / Plotted Models:** 2 side-by-side `60 × 60` heatmaps (`1..60` on both axes; shared magma-like colorbar `0.0` dark purple-black to `1.0` pale cream): left `FBM`, right `SBTS`.
* **Caption & Text Claims:**
  * Caption (p. 17): *"Covariance matrix for reference FBM and SBTS"*.
  * Section 5.5 (p. 16): Claims close similarity demonstrating recovery of time-dependent covariance structure.
* **Plot-Read Observations (`read_file` on `page-17.png`):**
  * **FBM (left):** Smooth, crisp diagonal increasing from `~0.44` at `(1,1)` (`(1/60)^{0.2} = 0.441`) to `1.0` at `(60,60)`, with smooth off-diagonal gradient from `~0.15` (top-right / bottom-left) to `~0.45` (near bottom-right off-diagonal). Confirms $T = 1, \Delta t = 1/60$.
  * **SBTS (right):** Reproduces the bright diagonal up to `1.0` and overall gradient, **but exhibits visible excess off-diagonal covariance and mottled block noise in the lower-right quadrant (`i, j ∈ [30, 60]`)**, where off-diagonal values brighten to `~0.50–0.60` (orange-pink patches vs uniform magenta `~0.40` in FBM) and dark vertical/horizontal streaks appear near `i, j ∈ [5, 15]`. No quantitative matrix norm error (`||Σ̂ - Σ||_F` or max abs error) is reported in the paper!
* **Scientific Claim:** Visual support for capturing long-range non-Markovian covariance in rough FBM (with noticeable finite-sample off-diagonal distortion at later indices left unquantified).

---

## Figure 8: Fractional Brownian Motion (`H = 0.1`) Quadratic Variation Distribution

* **PDF Location:** Section 5.5, p. 17.
* **Axes / Plotted Datasets / Plotted Models:** Overlaid histograms + KDE curves (`Q` from `~5` to `~55`, `Density` `0.00` to `0.085`): gray bars / black line = `SBTS`; salmon-red bars / red line = `fBm`.
* **Caption & Text Claims:**
  * Caption (p. 17): *"Quadratic variation distribution"*.
  * Section 5.5 (pp. 16–17): Empirical distribution of $Q = \sum_{i=0}^{N-1} |X_{t_{i+1}} - X_{t_i}|^2$ for $N = 60$; p. 17 reports $\hat{H} = 0.102, \text{Std} = 0.003$. *(Note: `arXiv:2304.05093v1` Figure 8 had two panels `N = 30` and `N = 60` for `H = 0.2` and explicitly stated `T = t_N = 1`.)*
* **Plot-Read Observations (`read_file` on `page-17.png`):**
  * Both `fBm` and `SBTS` distributions are unimodal, slightly right-skewed, centered near **`Q ≈ 26–27`** (matching theoretical $\mathbb{E}[Q] = 60^{1 - 2(0.1)} = 60^{0.8} = 26.44$ for $T = 1$), spanning `Q ∈ [10, 50]`.
  * `SBTS` KDE peaks slightly higher (`~0.075` at `Q ≈ 25.5`) than `fBm` (`~0.068` at `Q ≈ 26.0`) with slightly lighter right shoulder around `Q ∈ [29, 36]`, closely tracking the reference shape overall.
* **Scientific Claim:** Quantitative/distributional evidence that SBTS reproduces the rough-path quadratic variation and Hurst exponent `H = 0.1`.

---

## Figure 9: Procedure of Backtest for Deep Hedging

* **PDF Location:** Section 5.6, p. 18.
* **Axes / Plotted Datasets / Plotted Models:** Conceptual flowchart (no numeric axes).
* **Caption & Text Claims:**
  * Caption (p. 18): *"Procedure of backtest for deep hedging"*.
  * Section 5.6 (pp. 18, 20): Historical AAPL data split chronologically into `Training`, `Validation`, `Test`; SBTS generates synthetic `Dataset SB` from `Training`; two Deep Hedging policies ($\Delta^{\text{Data}}$ trained on real `Training`, $\Delta^{\text{SB}}$ trained on `Dataset SB`) are backtested on `Validation` and `Test` to yield $\text{PnL}^{\text{SB}}_{\text{val}}, \text{PnL}^{\text{Data}}_{\text{val}}, \text{PnL}^{\text{SB}}_{\text{test}}, \text{PnL}^{\text{Data}}_{\text{test}}$.
* **Plot-Read Observations (`read_file` on `page-18.png`):**
  * Explicitly labels split proportions **`80%` Training / `10%` Validation / `10%` Test** (contradicting Section 5.6 p. 20's chronological dates `2007–2017 / 2018 / 2019–2020`, which are `~84% / 7.7% / 8.3%`, AND p. 18's `2010–2020` date range!).
  * Note that `Validation` feeds straight into `Backtest` (alongside `Test`) with **no feedback arrow** to `Deep Hedging`, leaving unclear whether `Validation` was used for early stopping/model selection or simply as a second out-of-sample evaluation period.
* **Scientific Claim:** Documents the synthetic-vs-historical TSTR/backtest evaluation pipeline for deep hedging of ATM call options.

---

## Figure 10: Apple (`AAPL`) Real vs SBTS Sample Paths

* **PDF Location:** Section 5.6, p. 19.
* **Axes / Plotted Datasets / Plotted Models:** 2 side-by-side trajectory panels (`time` `0–60`, Y-axis `0.8` to `1.4`, labeled `AAPL` left and `SBTS` right), each showing 4 colored paths initialized at `1.0` plus dashed black reference line at `1.0`.
* **Caption & Text Claims:**
  * Caption (p. 19): *"Four paths generated by Schrodinger bridge(Right) vs real ones (Left)"* (missing space before `(Right)` and missing umlaut in `Schrodinger`).
  * Section 5.6 (p. 18): `AAPL` from Jan 1, 2010 to Jan 30, 2020, `M = 2,500` sliding windows of `N = 60` days, `N_π = 100`, `h = 0.05`. Remark 5.1 claims modeling log-returns instead of prices.
* **Plot-Read Observations (`read_file` on `page-19.png`):**
  * All 4 `AAPL` paths and all 4 `SBTS` paths start at **`1.0`** at `t = 0` and evolve as cumulative normalized prices $S_t / S_0 \in [0.91, 1.27]$ over `60` trading days (with upward drift bias typical of 2010–2020 AAPL).
  * Visually, `SBTS` paths exhibit plausible daily jaggedness and 60-day drift/spread (`0.94–1.27` vs AAPL `0.91–1.17`).
* **Scientific Claim:** Qualitative realism of SBTS-generated 60-day equity price trajectories.

---

## Figure 11: Apple (`AAPL`) Return Tail Distribution (Log-Log Plot)

* **PDF Location:** Section 5.6, p. 19 (`fig11_zoom.png` inspected at 300 DPI).
* **Axes / Plotted Datasets / Plotted Models:** Log-log survival plot: X-axis `x` (`~0.06` to `~5.0`, ticks at `10^{-1}`, `10^0`); Y-axis `P(|R| ≥ x)` (`~1.5×10^{-3}` to `10^0`, ticks `10^{-2}, 10^{-1}, 10^0`). Curves: olive = `Data`, red = `SBTS`, purple = `Gaussian`.
* **Caption & Text Claims:**
  * Caption (p. 19): *"Plot of tail distribution for the return: $x$ in log-scale $\mapsto \mathbb{P}[|R| \ge x]$. Excess of kurtosis for real-data = 1.96, for generated SBTS = 2.34"*.
  * Section 5.6 prose (p. 18): Defines $R_{t_i} = \frac{S_{t_{i+1}}}{S_{t_i}} - 1$ (1-day simple return).
* **Plot-Read Observations (`read_file` on `fig11_zoom.png`):**
  * **CRITICAL SCALE ANOMALY vs PROSE FORMULA:** On the log-log plot, $\mathbb{P}(|R| \ge 0.1) \approx 0.55\text{–}0.65$, $\mathbb{P}(|R| \ge 0.3) \approx 0.07\text{–}0.08$, and the `Gaussian` curve drops vertically to `0` near `x ≈ 0.33` (crossing `10^{-2}` at `x ≈ 0.32`, implying $\sigma \approx 0.32 / 2.58 \approx 0.124$). Daily 1-day AAPL returns have $\sigma \approx 0.016$ (never `|R| ≥ 10%` 60% of the time!), whereas **60-day cumulative returns** $(S_{t_{60}} - S_{t_0})/S_{t_0}$ have $\sigma \approx 0.016\sqrt{60} \approx 0.124$! Furthermore, the lowest discrete empirical step of `Gaussian` is `10^{-2}` (`1/100` samples) while `Data` and `SBTS` step down to `~2×10^{-3}` (`1/500` samples), reaching max `|R| ≈ 0.57` (`Data`) and `~0.72` (`SBTS`).
  * Both `Data` and `SBTS` clearly exhibit heavier tails than `Gaussian` beyond `x ≈ 0.2`, closely matching each other across two orders of magnitude in survival probability.
* **Scientific Claim:** Shows SBTS captures fat tails and positive excess kurtosis (`2.34` vs `1.96`) of real financial equity returns, unlike a Gaussian benchmark.

---

## Figure 12: Apple (`AAPL`) Quadratic Variation Distribution

* **PDF Location:** Section 5.6, p. 19.
* **Axes / Plotted Datasets / Plotted Models:** Overlaid histograms + KDEs (`0.00` to `0.06` unlabeled X-axis; `Density` `0` to `95` Y-axis): salmon/red = `Data`, gray/black = `SBTS`.
* **Caption & Text Claims:**
  * Caption (p. 19): *"Comparison of quadratic variation distribution"*.
  * **Prose-vs-Caption Contradiction (p. 19):** Main text describes Figure 12 as *"the empirical distribution of the Apple time series data vs SBTS"*, whereas the caption and plotted support (`0.00–0.06`) confirm it is the **quadratic variation distribution** $\sum_{i=0}^{59} (S_{t_{i+1}}/S_0 - S_{t_i}/S_0)^2$.
* **Plot-Read Observations (`read_file` on `page-19.png`):**
  * `Data` (red) peaks around `QV ≈ 0.011` (`Density ≈ 67`) with a pronounced **right-tail high-volatility regime bump** around `QV ∈ [0.025, 0.036]` (`Density ≈ 11`, extending to `0.04`).
  * `SBTS` (black/gray) is **noticeably narrower and more peaked** (`Density ≈ 88` at `QV ≈ 0.013`, bar peak `~93`) and **under-represents the high-volatility right shoulder** at `QV ∈ [0.025, 0.038]` (`Density ~2–4` vs `~11` in `Data`), showing clear variance/tail smoothing of realized volatility regimes.
* **Scientific Claim:** Claims SBTS approximates the realized quadratic variation of AAPL trajectories (though direct plot inspection reveals clear under-dispersion in the high-volatility right tail).

---

## Figure 13: Apple (`AAPL`) Covariance Matrix Heatmaps

* **PDF Location:** Section 5.6, p. 20.
* **Axes / Plotted Datasets / Plotted Models:** 2 side-by-side `60 × 60` heatmaps (`1..60` on both axes; shared magma colorbar `0.0000` to `0.0175+`): left `Empirical Covariance Matrix`, right `SBTS`.
* **Caption & Text Claims:**
  * Caption (p. 20): *"Covariance matrix for real-data and generative SBTS"*.
* **Plot-Read Observations (`read_file` on `page-20.png`):**
  * Both heatmaps show the classic Brownian-like wedge $\text{Cov}(S_s/S_0, S_t/S_0) \propto \min(s, t)$, growing smoothly from `0.0000` at `(1, 1)` to `~0.0175` at `(60, 60)` — confirming the covariance is computed on **cumulative normalized price paths** $S_t/S_0$ (consistent with `QV ≈ 0.015–0.017` in Fig. 12), NOT daily log-returns.
  * `SBTS` (right) visually matches `Empirical Covariance Matrix` (left) very closely in both scale (`0.0000` to `0.0175`) and smooth monotonic wedge structure, with slightly darker/lower covariance along the top-right edge `(1..10, 50..60)`. No matrix-norm error is reported.
* **Scientific Claim:** Visual evidence that SBTS preserves the 60-day cumulative price covariance structure of AAPL.

---

## Figure 14: Deep Hedging PnL Distributions (Validation & Test Sets)

* **PDF Location:** Section 5.6, p. 21 (`fig14_zoom.png` inspected at 300 DPI).
* **Axes / Plotted Datasets / Plotted Models:** 2 side-by-side filled KDE panels (`PnL` vs `Density`; blue = `Data`, orange = `SBTS`, gray = overlap; each panel also has an empty unused legend box `[]` in the upper-right corner inside the axes):
  * Left (`Validation set`): `PnL ∈ [-0.09, +0.05]`, `Density ∈ [0, 13]`.
  * Right (`Test set`): `PnL ∈ [-0.07, +0.03]`, `Density ∈ [0, 18.5]`.
* **Caption & Text Claims:**
  * Caption (p. 21): *"Deep hedging PnL distribution with backtest from validation set (left) and test set (right)."*
  * Section 5.6 (p. 20): Claims SBTS PnL has smaller variance (replication error) and fewer extreme values outside zero than real-data deep hedging (corroborating Table 4).
* **Plot-Read Observations (`read_file` on `fig14_zoom.png`):**
  * **Left (Validation set):** Both densities peak at `Density ≈ 12.6`, with `SBTS` peak (`+0.006`) shifted slightly right of `Data` (`+0.003`, consistent with SBTS charging a `+0.0018` higher premium in Table 4). `Data` has heavier mass in `PnL ∈ [-0.055, -0.025]`, **but `SBTS` actually exhibits a secondary extreme-loss left bump centered at `PnL ≈ -0.065` extending down to `-0.085`** (farther left than `Data`'s bump at `-0.055`), partially contradicting the prose claim of strictly fewer extreme values on validation!
  * **Right (Test set):** `SBTS` is visibly taller and more concentrated around `PnL ≈ -0.004` (`Density ≈ 17.8` vs `Data` `≈ 13.3`) with visibly reduced density in the loss region `[-0.05, -0.025]`, consistent with Table 4's Test Std reduction (`0.013` vs `0.015`, `-13.3%`). Note both Test densities are shifted negative (Test Means `-0.012` and `-0.015`), indicating systematic under-hedging / call-seller losses during AAPL's strong 2019 bull rally (`+86%` in 2019).
* **Scientific Claim:** Operational financial evidence that augmenting/replacing historical training windows with SBTS synthetic paths yields slightly lower out-of-sample replication error (with higher initial premium) in deep hedging.
