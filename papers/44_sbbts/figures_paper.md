# Figures Inventory — Paper #44: SBBTS (`arXiv:2604.07159v1`)

**Source:** Local arXiv `2604.07159.pdf` (26 pages) and `tex_src/figures_sbbts/` (16 PNG files total: 13 compiled across 7 numbered figures + 3 unused assets).  
**Epistemic boundary:** All captions, text claims, and direct `read_file` visual inspections are extracted strictly from local arXiv files (`2604.07159.pdf`, `tex_src/sbbts_paper.tex`, `tex_src/figures_sbbts/*.png`, and rendered `pages/*.png`). No GitHub repository or external web resource was accessed.

---

## Summary Table of All 7 Compiled Figures (13 PNG Assets) + 3 Unused PNG Assets

| Compiled Figure | Source PNG File(s) (`tex_src/figures_sbbts/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `model_s_theta.png` (1 file) | p. 7 | `fig:netw` | Drift network architecture schematic ($s_\theta$) | Compiled |
| **Figure 2** | `xi.png`, `rho.png`, `kappa.png`, `theta.png`, `r.png` (5 files) | p. 10 | `fig:heston_res` | **Empirical KDE plots** of Heston MLE parameters (`Data`, `SBTS`, `SBBTS`) | Compiled |
| **Figure 3** | `cum_ret.png` (1 file, 2 panels) | p. 13 | `fig:cum_returns` | **Empirical cumulative return & excess return curves** (`S&P_500`, `FT_SBBTS`, `FT_REAL`, `Zero_Shot`) | Compiled |
| **Figure 4** | `augmentation_effect.png` (1 file, 2 dual-axis panels) | p. 14 | `fig:test_amount` | **Empirical scaling curves** (Log Loss & Sharpe Ratio vs synthetic multiplier `0..240×`, val & test, 5 seeds) | Compiled |
| **Figure 5** | `correl_c1.png`, `correl_c2.png`, `correl_c3.png` (3 files, 2 panels each) | p. 20 | `fig:clusters_correl` (`fig:nm`, `fig:m8g`, `fig:n8g`) | **Empirical ACF plots** (returns & squared returns for Clusters 1–3, `Real` vs `SBBTS`) | Compiled |
| **Figure 6** | `clusters_bins.png` (1 file, 3 panels) | p. 21 | `fig:clusters_bins` | **Empirical histograms** of cluster factor distributions (`Real` vs `Synth`) | Compiled |
| **Figure 7** | `corr_matrix.png` (1 file, 2 heatmaps) | p. 21 | `fig:corr_mat_sp` | **Empirical `433×433` correlation heatmaps** (`Data` vs `SBBTS`) | Compiled |
| *(Unused)* | `xi_2.png`, `rho_2.png` (2 files) | — | *(none)* | Earlier SBBTS Heston KDE runs (`\xi` and `\rho`) omitted from PDF | **Not compiled** |
| *(Unused)* | `train_ft_tabicl.png` (1 file) | — | *(none)* | Bar chart of TabICL performance evaluated on **TRAIN** (`FINETUNED_ON_REAL`, `FINETUNED_ON_SYNTH`, `ZERO_SHOT`, 5 seeds) | **Not compiled** |

---

## Figure 1: Architecture of the Model $s_\theta$ (`model_s_theta.png`)

* **PDF Location:** Section 4, p. 7 (`sbbts_paper.tex` L621–626, `\label{fig:netw}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical architecture diagram (no numeric axes).
* **Caption & Text Claims:**
  * Caption (p. 7): *"Architecture of the model $s_\theta$"*.
  * Section 4 (p. 7) & Appendix B (p. 18): Maps $t \in \mathbb{R}$ and $Y_t \in \mathbb{R}^d$ independently into $\mathbb{R}^{d_{\text{model}}}$ via separate Feed Forward Networks (`Linear -> LayerNorm -> SiLU -> Linear`), embeds past trajectory $Y_{t_0:t_i} \in (\mathbb{R}^d)^{i+1}$ via linear projection + 1-layer causal encoder-only Transformer $\Phi_\theta$ to $c_i \in \mathbb{R}^{d_{\text{model}}}$, concatenates `(t_emb, Y_{t_emb}, c_i)` (`3 * d_model`), and maps via a final FNN to $s_\theta(t, Y_t, c_i) \in \mathbb{R}^d$.
* **Plot-Read Observations (`read_file` on `figures_sbbts/model_s_theta.png`):**
  * Three parallel left-to-right input branches: `t ∈ R -> FNN_θ -> t_emb ∈ R^{d_model}`; `Y_t ∈ R^d -> FNN_θ -> Y_{t_emb} ∈ R^{d_model}`; `Y_{t_0:t_i} ∈ (R^d)^{i+1} -> Φ_θ -> c_i ∈ R^{d_model}`. All three arrows merge into green oval `Concat`, then `FNN_θ` outputs yellow box `s_θ(t, Y_t, c_i) ∈ R^d`.
  * *Detail:* All three FNN circles share the identical symbol `FNN_θ` even though Appendix B states they are independent networks with different input/output widths (`1 -> d_model`, `d -> d_model`, `3 d_model -> d`).
* **Scientific Claim:** Replaces LightSBB-M's fixed Gaussian-mixture score with a path-conditioned Transformer + MLP drift estimator $s_\theta(t, Y_t, c_i)$ suitable for sequential time series.

---

## Figure 2: Distribution of Estimated Heston Parameters Using MLE (`xi.png`, `rho.png`, `kappa.png`, `theta.png`, `r.png`)

* **PDF Location:** Section 5.1, p. 10 (`sbbts_paper.tex` L778–811, `\label{fig:heston_res}`).
* **Layout & Axes:** 5 KDE panels arranged in 2 rows: top row (`xi`, `rho` large); bottom row (`kappa`, `theta`, `r` smaller). Legend in every panel: blue = `Data`, orange = `SBTS`, green = `SBBTS`. Y-axis = `Density`, X-axis = MLE parameter value. No quantitative divergence metrics (KS / $W_1$) are reported.
* **Caption & Text Claims:**
  * Caption (p. 10): *"Distribution of estimated Heston parameters using MLE. We show in blue, orange and green the density respectively from the data, SBTS, and SBBTS samples."*
  * Section 5.1 (pp. 9–10): `5,000` real and `5,000` synthetic 2D Heston paths of length `252` with uniformly sampled parameters from Table 3 (`κ ∈ [0.5, 4]`, `θ ∈ [0.5, 1.5]`, `ξ ∈ [0.1, 0.9]`, `ρ ∈ [-0.9, 0.9]`, `r ∈ [0.01, 0.1]`). Claims SBBTS captures the full real range across all 5 parameters, whereas SBTS collapses $\xi$ and $\rho$ onto an effective center average because $\mathbb{P} \ll \mathbb{W}$ fixes quadratic variation.
* **Plot-Read Observations (`read_file` on all 5 high-res PNGs):**
  * **`xi.png` (`Distribution of param ξ`, X: `0.0..1.05`, Y: `0..4.8`):**
    * `Data` (blue): broad near-uniform plateau across `[0.15, 0.85]` (density `~1.2–1.65`).
    * `SBTS` (orange): collapses completely into a tall narrow peak centered at **`ξ ≈ 0.525`** (density **`~4.7`**, support `[0.40, 0.78]`).
    * `SBBTS` (green): spans `[0.18, 0.95]` with modest left peak at `~0.31` (density `~1.85`), shallow trough at `~0.50` (`~1.2`), secondary bump at `~0.70` (`~1.35`), and slight overshoot past `0.90` up to `~1.0` (slightly shifted rightward relative to `Data` on the left edge `0.10–0.22`).
  * **`rho.png` (`Distribution of param ρ`, X: `-1.05..1.05`, Y: `0..6.3`):**
    * `Data` (blue): broad plateau across `[-0.85, +0.80]` (density `~0.6–0.85`, slightly lower on right side `+0.5..+0.8`).
    * `SBTS` (orange): collapses completely into a sharp double-tipped spike centered at **`ρ ≈ 0.00`** (density **`~6.1`**, support `[-0.14, +0.14]`).
    * `SBBTS` (green): closely overlays `Data` across the full range `[-0.85, +0.85]` (density `~0.65–0.80`, slight excess at `+0.5..+0.8` and slight dip near `0.0`).
  * **`kappa.png` (`Distribution of κ`, X: `-2.5..15.5`, Y: `0..0.21`):**
    * All three densities peak near `κ ≈ 2.0–3.2` (`Data ~0.205` at `2.1`; `SBBTS ~0.193` at `2.1`; `SBTS ~0.143` shifted right at `3.2`) and exhibit a heavy right tail extending out to **`κ ≈ 14.5`** — **3.6× above Table 3's true upper bound `4.0`** (due to finite-sample MLE noise on 252-day paths, plus KDE smoothing spilling below `0` to `-1.5`).
  * **`theta.png` (`Distribution of θ`, X: `-0.5..6.0`, Y: `0..1.25`):**
    * `Data` (blue) and `SBBTS` (green) are **bimodal**: a sharp spurious spike near **`θ ≈ 0.07`** (below Table 3's `[0.5, 1.5]` lower bound! `Data ~0.76`, `SBBTS ~0.54`) plus the main mode at **`θ ≈ 0.98–1.00`** (`Data ~0.94`, `SBBTS ~1.20` — narrower/taller). `SBTS` (orange) misses the `0.07` spike entirely, peaks at `~0.88` (`~1.07`), and exhibits a long right tail stretching out to **`θ = 5.5`**.
  * **`r.png` (`Distribution of r`, X: `-0.25..1.25`, Y: `0..3.5`):**
    * **Severe MLE boundary-clipping artifact:** Although Table 3 draws true $r \in [0.01, 0.1]$, ALL THREE densities (`Data`, `SBTS`, `SBBTS`) exhibit a primary peak centered at **`r ≈ 0.00–0.02`** (density `~2.7–3.45`), a flat plateau across `[0.25, 0.75]` (`~0.3`), and a **huge secondary boundary pile-up at `r = 1.00`** (`SBTS ~1.00`, `Data ~0.82`, `SBBTS ~0.71`), proving the approximate Euler MLE hits `[0, 1]` optimizer bounds on a large fraction of paths.
* **Scientific Claim:** Visually demonstrates SBBTS's key theoretical advantage over fixed-volatility SBTS: recovering stochastic volatility-of-volatility ($\xi$) and leverage correlation ($\rho$) where SBTS collapses to a constant average.

---

## Figure 3: Cumulative Return and Cumulative Excess Return on Test Period (`cum_ret.png`)

* **PDF Location:** Section 5.2.5, p. 13 (`sbbts_paper.tex` L955–960, `\label{fig:cum_returns}`).
* **Layout & Axes:** 2 side-by-side line plots across `Date` (`2020-07` to `2022-01`, i.e., `2020-07-01` to `2021-12-31`):
  * **Left (`Cumulative Return (%)`, Y: `-20` to `+75`):** `S&P_500` (black dashed), `FT_SBBTS` (thick blue), `FT_REAL` (orange), `Zero_Shot` (green).
  * **Right (`Cumulative Excess Return (%)`, Y: `-70` to `+28`):** `FT_SBBTS` (blue), `FT_REAL` (orange), `Zero_Shot` (green) relative to `S&P_500`.
* **Caption & Text Claims:**
  * Caption (p. 13): *"Cumulative return (left) and cumulative excess return (right) on the test period, with S&P 500 index baseline."*
  * Section 5.2.5 (p. 13): Claims `FT_SBBTS` delivers highest cumulative return and maintains consistently positive excess returns throughout most of the test period, whereas `Zero_Shot` deteriorates persistently and `FT_REAL` achieves moderate, less stable gains.
* **Plot-Read Observations (`read_file` on `figures_sbbts/cum_ret.png`):**
  * **Approximate End-of-Period Values (`2021-12-31`, Visual Plot Reads):**
    * **Cumulative Return (Left):** `FT_SBBTS` ≈ **`+73.5%`** (surges sharply from `~+20%` in Jan 2021 to `~+61%` in May 2021, flattens May–Oct 2021, then climbs to `+73.5%`); `S&P_500` ≈ **`+53.5%`**; `FT_REAL` ≈ **`+40.3%`**; `Zero_Shot` ≈ **`-16.8%`**.
    * **Cumulative Excess Return vs S&P 500 (Right):** `FT_SBBTS` is **negative** from `2020-07` through `2020-12` (dipping to `~-12%` in Sep 2020), turns positive in Jan 2021, peaks at **`~+26.5%`** in May 2021, then drifts down to **`~+19.8%`** by end of 2021 (`73.5% - 53.5% ≈ +20%`, confirming simple arithmetic difference). `FT_REAL` ends at **`~-13.5%`** (underperforms buy-and-hold S&P 500!); `Zero_Shot` ends at **`~-70.5%`**.
  * **Notable Omissions / Anomalies:**
    1. **`Real + Noise` (present in Table 1) is omitted** from Figure 3.
    2. **Single-seed vs 5-seed mean ambiguity:** No uncertainty band is plotted (unclear whether curves depict 5-seed average daily returns or a single selected seed).
    3. **Consistency check against Table 1 `Avg Daily Return (%)`:** For `FT_SBBTS`, Table 1 reports `Avg Daily Return = +0.143%`; over `~377` test days, simple sum = `53.9%` and compounded `(1.00143)^377 - 1 = +71.4%` (closely matching `+73.5%`!). However, for `Zero_Shot`, Table 1 reports **`-0.020%`** (which compounds to only `-7.3%` over 377 days), yet Figure 3 plots `Zero_Shot` ending at **`-16.8%`** (>2× larger loss!).
* **Scientific Claim:** Illustrates that TabICL fine-tuned on SBBTS synthetic paths outperforms zero-shot, real-only fine-tuning, and buy-and-hold S&P 500 in cumulative return over the 18-month bull-market test window (zero transaction costs).

---

## Figure 4: Validation and Test Set Performance vs. Amount of Synthetic Data (`augmentation_effect.png`)

* **PDF Location:** Section 5.2.5, p. 14 (`sbbts_paper.tex` L976–982, `\label{fig:test_amount}`).
* **Layout & Axes:** 2 dual-Y-axis panels (`Validation set` left; `Test set` right). X-axis: `Amount of training data (× baseline)` with discrete ticks **`0, 10, 25, 50, 120, 240`** (log-like spacing after `0`). Left Y-axis (blue circles): `Log Loss`; Right Y-axis (red squares): `Sharpe Ratio`. Shaded bands + vertical error bars = `±1 SD` across 5 seeds.
* **Caption & Text Claims:**
  * Caption (p. 14): *"Validation (left) and test set (right) performance as a function of the amount of synthetic data generated by SBBTS. Results are averaged over 5 seeds; error bars indicate one standard deviation."*
  * Section 5.2.5 (p. 14): Performance improves with synthetic data volume on both validation and test sets up to a moderate regime where gains saturate without overfitting.
* **Plot-Read Observations (`read_file` on `figures_sbbts/augmentation_effect.png` — Visual Plot Reads, NOT Tabulated):**

| Multiplier (`× baseline`) | Val Log Loss (`mean ± SD`) | Val Sharpe Ratio (`mean ± SD`) | Test Log Loss (`mean ± SD`) | Test Sharpe Ratio (`mean ± SD`) |
| :---: | :---: | :---: | :---: | :---: |
| **`0`** (Zero-Shot) | `~0.770 ± 0.000` | `~-0.97 ± 0.00` | `~0.756 ± 0.000` | `~-0.25 ± 0.00` |
| **`10`** | `~0.696 ± 0.012` | `~-1.06 ± 0.05` | `~0.697 ± 0.012` | `~+0.18 ± 0.06` |
| **`25`** | `~0.694 ± 0.005` | `~-0.66 ± 0.06` | `~0.694 ± 0.005` | `~+0.88 ± 0.28` |
| **`50`** | `~0.693 ± 0.003` | `~-0.22 ± 0.02` | `~0.692 ± 0.003` | `~+1.82 ± 0.09` |
| **`120`** | `~0.693 ± 0.002` | `~+0.09 ± 0.12` | `~0.691 ± 0.002` | `~+1.73 ± 0.13` |
| **`240`** | `~0.6925 ± 0.002` | `~+0.39 ± 0.08` | `~0.691 ± 0.002` | `~+2.10 ± 0.20` |

* **Key Paper-Internal Discrepancies Observed Directly in Figure 4:**
  1. **`240×` vs `200×` contradiction:** Section 5.2.5 (p. 12) states Table 1 uses **`200` times** more synthetic paths than the real dataset, yet Figure 4's maximum tick is **`240`** (no `200` tick exists!), and `240`'s Test Log Loss (`~0.691 ± 0.002`) and Test Sharpe (`~2.10 ± 0.20`) match Table 1 (`0.691 (0.002)` and `2.113 (0.20)`).
  2. **Validation Sharpe `~+0.39` vs Table 5 CI `[-0.62, 2.30]`:** At `240×`, Validation Sharpe is only **`~+0.39`** (negative for `0×`, `10×`, `25×`, `50×`!), whereas Table 5's Validation 95% bootstrap CI for SBBTS is `[-0.62, 2.30]` (midpoint **`+0.84`** — more than 2× higher than Figure 4's `+0.39`!).
  3. **Non-saturation on Validation Sharpe & slight dip at `120×` on Test:** Validation Sharpe is still climbing steeply from `50× → 120× → 240×` (`-0.22 → +0.09 → +0.39`, not saturated), while Test Sharpe dips from `~1.82` (`50×`) to `~1.73` (`120×`) before rising to `~2.10` (`240×`).
  4. **Undefined `"baseline"` unit:** Neither caption nor prose defines whether `1× baseline` equals `1` path of 252 days, `~9` non-overlapping years (`2263/252`), or `2,011` sliding windows.
* **Scientific Claim:** Increasing SBBTS synthetic training volume monotonically lowers Log Loss and raises out-of-sample Sharpe Ratio across validation and test periods.

---

## Figure 5: Autocorrelation Functions of Returns and Squared Returns Across Clusters (`correl_c1.png`, `correl_c2.png`, `correl_c3.png`)

* **PDF Location:** Appendix C.2.1, p. 20 (`sbbts_paper.tex` L1258–1282, `\label{fig:clusters_correl}`).
* **Layout & Axes:** 3 vertically stacked subfigures (`(a) Cluster 1`, `(b) Cluster 2`, `(c) Cluster 3`), each with 2 panels: Left = `Autocorrelation of returns`; Right = `Autocorrelation of squared returns`. X-axis = `Time (days)` `0..59` (60 lags, 0-indexed — actually lags `1..60`, since lag-0 ACF = 1.0 is excluded!). Legend: red = `Real`, blue = `SBBTS`.
* **Caption & Text Claims:**
  * Caption (p. 20): *"Autocorrelation functions of returns and squared returns for real and synthetic data across clusters."*
  * Appendix C.2.1 (p. 19): Claims synthetic series successfully reproduce main autocorrelation patterns, appearing smoother due to MSE neural averaging filtering high-frequency noise.
* **Plot-Read Observations (`read_file` on `correl_c1.png`, `correl_c2.png`, `correl_c3.png`):**
  * **Undisclosed Spurious Negative Lag-1 Return ACF Spike in SBBTS:**
    * **Cluster 1 (left):** At `x = 0` (lag 1), `SBBTS` plunges to **`~-0.075`** vs `Real ≈ -0.007` (**10× larger negative autocorrelation**), then rebounds positively to `+0.008` at `x = 1` before flattening to `~-0.003`.
    * **Cluster 2 (left):** At `x = 0` (lag 1), `SBBTS` plunges to **`~-0.045`** whereas `Real` is **`+0.018`** (**opposite sign!**), then rebounds to `+0.007` at `x = 1`.
    * **Cluster 3 (left):** Both `Real` (`~-0.037`) and `SBBTS` (`~-0.052`) start negative at `x = 0` and decay smoothly (`SBBTS` stays near `-0.01` to `-0.003` while `Real` oscillates in `±0.05`).
  * **Squared-Return ACF (Volatility Clustering, Right Panels):**
    * **Cluster 1:** `Real` starts at `~0.064` (`x=0`), decays toward `0` by lag ~20; `SBBTS` starts lower at `~0.043` (`x=0`), drops sharply to `~0.020` (`x=1`), then decays linearly to `-0.006`.
    * **Cluster 2:** `Real` starts at `~0.088` (`x=0`); `SBBTS` starts at `~0.074` (`x=0`), drops sharply to `~0.032` (`x=1`), then decays smoothly to `-0.005`.
    * **Cluster 3:** `Real` peaks at `~0.17` (`x=0`) and `~0.19` (`x=1`), decaying over ~30 lags; `SBBTS` starts lower at `~0.11` (`x=0`), spikes UP to `~0.19` (`x=1`), and matches the exponential decay over lags `2..30` closely.
  * *Visual defect:* In Cluster 2 and Cluster 3 left panels, the legend box overlaps the plotted curves.
* **Scientific Claim:** Demonstrates SBBTS captures volatility clustering (positive decaying ACF of squared returns) across the three PCA factor clusters, though plot inspection reveals an unmentioned lag-1 negative return-ACF artifact on Clusters 1 & 2.

---

## Figure 6: Distribution of Cluster Factors (`clusters_bins.png`)

* **PDF Location:** Appendix C.2.1, p. 21 (`sbbts_paper.tex` L1286–1291, `\label{fig:clusters_bins}`).
* **Layout & Axes:** 3 side-by-side normalized density histograms (`Cluster 1`, `Cluster 2`, `Cluster 3`). X-axis labeled `Log return`, Y-axis `Density`. Pink = `Real`, blue/purple = `Synth`.
* **Caption & Text Claims:**
  * Caption (p. 21): *"Distribution of cluster factors in real and synthetic data."*
  * Appendix C.2.1 (p. 19): Claims synthetic samples closely match empirical distributions of latent factors across clusters.
* **Plot-Read Observations (`read_file` on `clusters_bins.png`):**
  * **X-axis mislabeling:** Values span **`[-4, +3.5]`** (Cluster 1), **`[-3, +2.5]`** (Cluster 2), and **`[-4.2, +4.8]`** (Cluster 3) — these are **standardized / scaled PCA factor units** (standard deviation ~`1`), NOT raw daily log-returns (which are `~±0.02`)!
  * **Distributional fidelity:**
    * Cluster 1 & Cluster 2: `Synth` closely overlaps `Real` bulk (`[-2, +2]`), with slightly heavier synthetic positive right tail (`+2.2..+3.5` on C1; `+2.0..+2.6` on C2) and slightly softer central peak (`~0.45` vs `~0.55` on C1).
    * Cluster 3 (heavier-tailed factor cluster, likely market factor PC1!): `Synth` is **more sharply peaked at `0`** (`~0.77` vs `Real ~0.64`) and visibly **under-represents extreme tails** (`Real` has visible bars out to `+3.5..+4.8` and `-4.2`, whereas `Synth` truncates near `+2.8` and `-3.5`).
* **Scientific Claim:** Qualitative marginal-density validation of SBBTS on the three PCA factor clusters (no KS or $W_1$ distances reported).

---

## Figure 7: Correlation Matrices of Returns (`corr_matrix.png`)

* **PDF Location:** Appendix C.2.1, p. 21 (`sbbts_paper.tex` L1295–1300, `\label{fig:corr_mat_sp}`).
* **Layout & Axes:** 2 side-by-side `433 × 433` heatmaps (`Data` left, `SBBTS` right), tick marks every `17` assets (`0, 17, 34, ..., 425`), colorbar spanning `[0.0, 1.0]` (magma colormap, white diagonal `1.0`).
* **Caption & Text Claims:**
  * Caption (p. 21): *"Correlation matrices of returns for real and synthetic data."*
  * Appendix C.2.1 (p. 21): Claims synthetic data preserve main cross-asset correlation patterns.
* **Plot-Read Observations (`read_file` on `corr_matrix.png`):**
  * Both heatmaps exhibit visually near-identical purple/magenta bulk (`~0.25–0.50`), identical dark low-correlation stripes (e.g., around asset index `278–280`), and bright block hotspots.
  * **Methodological note:** Because synthetic 433-stock returns are reconstructed via $\hat{X} = \hat{F} P_{1:16}^\top + \hat{R}$ using the **exact fixed real PCA loading matrix $P_{1:16}$** (Appendix C.2.4, p. 24), cross-asset correlation structure is largely **hard-wired by $P_{1:16}$** rather than learned natively in 433D by SBBTS! No quantitative matrix error (Frobenius norm / entrywise MAE) is reported.
* **Scientific Claim:** Visual evidence that reconstructed 433-asset synthetic returns preserve S&P 500 cross-sectional correlations.

---

## Unused Image Assets Present in `tex_src/figures_sbbts/` (3 Files — Not Compiled in PDF)

1. **`xi_2.png` & `rho_2.png` (Unused Heston Draft Plots):**
   * Direct `read_file` inspection confirms identical blue `Data` and orange `SBTS` KDEs as compiled Figure 2 (`xi.png`, `rho.png`), paired with an **earlier, worse green `SBBTS` curve**:
     * In `xi_2.png`, `SBBTS` is visibly narrower/more peaked at `ξ ≈ 0.31` (density `~2.1` vs `1.85` in `xi.png`) and drops off early near `0.85` (missing the `[0.75, 0.85]` shoulder).
     * In `rho_2.png`, `SBBTS` is visibly asymmetric, peaking at `ρ ≈ -0.6` (`~0.88`) and dropping off early on the positive side (`+0.5..+0.8`).
   * Indicates multiple SBBTS Heston tuning iterations (likely varying $\beta$ or epochs) were tried before selecting `xi.png`/`rho.png`.
2. **`train_ft_tabicl.png` (Unused TabICL Train-Set Evaluation Bar Chart):**
   * Title: `"Comparative Performance Analysis of Trading Models on TRAIN / FT on SYNTH S&P DATA, EVAL on REAL S&P DATA / Mean ± Standard Deviation (n=5 Random Seeds)"`.
   * Legend: blue = `FINETUNED_ON_REAL`, orange = `FINETUNED_ON_SYNTH`, green = `ZERO_SHOT`.
   * Exact values printed above bars (confirming both purely synthetic fine-tuning `"FT on SYNTH S&P DATA"` AND the **10× `Std Daily Return (%)` unit bug**!):

| Metric (`train_ft_tabicl.png`) | `FINETUNED_ON_REAL` | `FINETUNED_ON_SYNTH` | `ZERO_SHOT` |
| :--- | :---: | :---: | :---: |
| `Log Loss` | `0.694` | `0.693` | `0.769` |
| `Accuracy` | `0.514` | `0.518` | `0.495` |
| `ROC AUC` | `0.500` | `0.503` | `0.489` |
| `Sharpe Ratio` | `0.677` (`± ~0.17`) | `0.894` (`± ~0.16`) | `-0.396` |
| `Std Daily Return (%)` | `0.091` | `0.093` | `0.092` |
| `Avg Daily Return (%)` | `0.038` | `0.052` | `-0.020` |

   * *Note on 10× unit anomaly:* On this unused chart as well, `(0.052 / 0.093) * sqrt(252) = 8.876` = **`10 × 0.894`**, and `(0.038 / 0.091) * sqrt(252) = 6.628` = **`10 × 0.677`** — independently confirming that `Std Daily Return (%)` is reported at 1/10th of its true percentage magnitude (`~0.93%` printed as `0.093%`)!
