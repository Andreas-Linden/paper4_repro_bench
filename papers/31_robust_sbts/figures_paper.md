# Figures Inventory — Paper #31: Robust SBTS (`arXiv:2503.02943v3`)

**Source:** Local arXiv `2503.02943.pdf` (`v3`, 8 pages) and `src/figures/` (13 unique PNG image files total, duplicated identically under `src/SBTS_robustness_ICAIF/figures/`).  
**Epistemic boundary:** All captions, text claims, and direct visual plot-read observations are extracted strictly from local arXiv files (`2503.02943.pdf`, `src/RobustTimeSeriesGeneration.tex`, `src/00README.json`, and `src/figures/*.PNG`). No GitHub repositories or external web resources were consulted in Stage 1.

---

## Summary Table of All 8 Compiled Figures (9 PNGs) + 4 Unused Image Assets

| Compiled Figure | Source File(s) (`src/figures/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `h_selection.PNG` *(called as `.png` in `.tex`)* | p. 3 | `fig:h_selection` | GARCH(2) trajectory comparison (`h=0.02` vs `h=0.2`) | Compiled |
| **Figure 2** | `h_selection_2.PNG` | p. 3 | `fig:demo` | **Empirical `MSE_h` vs bandwidth `h` & Markov order `k`** (GARCH, Apple) | Compiled |
| **Figure 3** | `stock_sbts.PNG`, `ar_sbts.PNG` *(called as `.png` in `.tex`)* | p. 5 | `fig:sbts_comparison` (`fig:stock_sbts`, `fig:ar_sbts`) | Qualitative sample trajectory comparisons (Stock base-one, AR) | Compiled |
| **Figure 4** | `ou_distrib_252.PNG` *(called as `.png` in `.tex`)* | p. 6 | `fig:ou_params` | **Empirical MLE parameter KDEs** — random-parameter OU ($\theta, \mu, \sigma$) | Compiled |
| **Figure 5** | `heston_distrib_100.PNG` *(called as `.png` in `.tex`)* | p. 6 | `fig:heston_params` | **Empirical MLE parameter KDEs** — random-parameter Heston ($\kappa, \theta, \xi, \rho, r$) | Compiled |
| **Figure 6** | `scaling_data.PNG` | p. 6 | `fig:scaled_data` | Low-volatility OU ($\sigma=0.001$) trajectory comparison (Data vs unscaled/scaled SBTS) | Compiled |
| **Figure 7** | `ou_params_fix.PNG` *(called as `.png` in `.tex`)* | p. 8 | `fig:ou_params2` | **Empirical MLE parameter KDEs** — fixed-parameter OU ($\theta, \mu, \sigma$) | Compiled |
| **Figure 8** | `heston_params_fix.PNG` *(called as `.png` in `.tex`)* | p. 8 | `fig:heston_params2` | **Empirical MLE parameter KDEs** — fixed-parameter Heston ($\kappa, \theta, \xi, \rho, r$) | Compiled |
| *(Unused)* | `h_plot.PNG` | — | *(none)* | Earlier 2-curve draft of Fig. 2 (`k ∈ {1, 252}` GARCH; `k ∈ {30, 252}` "Apple close price") | **Not compiled** (`ignore` in `00README.json`) |
| *(Unused)* | `ou_252_plot.PNG` | — | *(none)* | 4 sample paths (`t=0..251`) of OU `Data` vs `SBTS` starting at `1.0` | **Not compiled** (`ignore` in `00README.json`) |
| *(Unused)* | `ou_cov_map_252.PNG` | — | *(none)* | `252 × 252` temporal covariance heatmaps of OU `Data` vs `SBTS` | **Not compiled** (`ignore` in `00README.json`) |
| *(Unused)* | `ou_var_quad_252.PNG` | — | *(none)* | Empirical quadratic-variation histogram + KDE of random-param OU `Data` vs `SBTS` | **Not compiled** (`ignore` in `00README.json`) |

*Note on LaTeX case-sensitivity:* Seven of the nine active `\includegraphics` calls in `RobustTimeSeriesGeneration.tex` use lowercase `.png` (`h_selection.png`, `stock_sbts.png`, `ar_sbts.png`, `ou_distrib_252.png`, `heston_distrib_100.png`, `ou_params_fix.png`, `heston_params_fix.png`), whereas every single file on disk has an uppercase `.PNG` extension (`h_selection_2.PNG` and `scaling_data.PNG` match). On case-sensitive Linux filesystems, `pdflatex` fails unless extensions are harmonized (arXiv's TeX pipeline resolves case mismatches automatically).

---

## Figure 1: GARCH(2) Bandwidth Sensitivity (`h_selection.PNG`)

* **PDF Location:** Section 3, p. 3 (`RobustTimeSeriesGeneration.tex` L318–325, `\label{fig:h_selection}`).
* **Layout & Axes:** 2 side-by-side panels showing 4 univariate trajectories (blue, orange, green, red) over X-axis `time` (`0` to `100`):
  * Left panel (`h=0.02`): Y-axis spans `[-2.0, 5.2]`.
  * Right panel (`h=0.2`): Y-axis spans `[-0.8, 0.7]`.
* **Plotted Datasets / Models:** Synthetic Markovian GARCH(2) (Appendix A); SBTS only (`h=0.02` vs `h=0.2`).
* **Caption & Text Claims:**
  * Caption (p. 3): Generation of a Markovian GARCH model of order 2 with `h=0.02` (left) and `h=0.2` (right); `h=0.02` exhibits undesirable behavior whereas `h=0.2` displays the desired outcome.
  * Section 3 (p. 3): Too-small bandwidth yields rough/high-variance drift estimates (and null kernel weights $\tilde{K}_i^m = 0$).
* **Plot-Read Observations (`read_file` on `src/figures/h_selection.PNG`):**
  * At **`h=0.02`** (left), the 4 trajectories behave like non-stationary random walks drifting away from zero (red drifts steadily up to `+4.9`, green and orange drift down to `-1.7`), consistent with kernel weights vanishing ($\tilde{K}_i^m = 0$) so the drift collapses to zero and the SDE reverts to pure Brownian motion!
  * At **`h=0.2`** (right), all 4 trajectories oscillate rapidly around `0.0` within **`[-0.73, +0.67]`** (roughly zero-mean stationary fluctuations with standard deviation `~0.2–0.25`).
  * **Paper-internal scale anomaly:** Appendix A specifies GARCH(2) with $\alpha_0 = 5, \alpha_1 = 0.4, \alpha_2 = 0.1, \epsilon \sim \mathcal{N}(0, 0.1)$, which implies stationary variance $\mathrm{Var}(X) = \frac{0.1 \times 5}{1 - 0.1(0.5)} = 0.526$ ($\text{SD} \approx 0.725$, so 95% range `±1.45` — much wider than Figure 1 right's `[-0.7, +0.7]` unless scaled by $\sqrt{\Delta t}/\sigma$!). Meanwhile, Figure 2 left's `MSE_h` sits at `4.65–10.4` (consistent with $\mathrm{Var}(X) = 10.0$ when $\epsilon \sim \mathcal{N}(0, 1)$, NOT $\mathcal{N}(0, 0.1)$!). Neither sequence length `100`, Markov order `k`, nor sample count `M` is reported for Figure 1.
* **Scientific Claim:** Visually motivates hyperparameter selection for kernel bandwidth $h$: undersmoothing breaks drift estimation and causes non-stationary Brownian drift.

---

## Figure 2: Empirical Bandwidth & Markov Order Selection (`h_selection_2.PNG`)

* **PDF Location:** Section 3, p. 3 (`RobustTimeSeriesGeneration.tex` L336–343, `\label{fig:demo}`).
* **Layout & Axes:** 2 side-by-side line plots with circular markers across X-axis bandwidth $h \in \{0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0, 1.1\}$ (8 grid points) and Y-axis `MSE_h` (Eq. 5), comparing 5 Markovian orders: `k=1` (blue), `k=2` (orange), `k=30` (green), `k=60` (red), `k=252` (purple):
  * Left panel (`GARCH process with t_N = 252`): Y-axis `[4.4, 10.7]`.
  * Right panel (`Apple close daily return with t_N = 252`): Y-axis `[0.027, 0.068]`.
* **Plotted Datasets / Models:** GARCH(2) (`t_N = 252`) and Apple close daily return (`t_N = 252`, an **unlisted dataset** omitted from Sec. 4.1 and Appendix A); SBTS across `k ∈ {1, 2, 30, 60, 252}`.
* **Caption & Text Claims:**
  * Caption (p. 3): Full history (`k=252`) requires a larger `h` on both datasets; finite Markovianity allows smaller `h` and even improves `MSE_h` on GARCH since GARCH is truly Markovian.
  * Section 3 (p. 3): Eq. (5) computes `MSE_h` over $Q$ test sequences and $L$ realizations per sequence predicting $Y^q_{t_N}$ from $(Y^q_{t_1}, \dots, Y^q_{t_{N-1}})$. Exact $M$, $Q$, $L$, and Apple date range/source are **never stated**.
* **Plot-Read Observations (`read_file` on `src/figures/h_selection_2.PNG` — Approximate Visual Readings, Not Tabulated):**
  * **Left panel (`GARCH process with t_N = 252`):**
    * `k=1` (blue): `~4.83` (`h=0.2`), `~4.81` (`0.3`), **`~4.65` (`0.4`, global minimum)**, `~4.73` (`0.5`), `~4.81` (`0.7`), `~4.92` (`0.9`), `~4.84` (`1.0`), `~4.83` (`1.1`).
    * `k=2` (orange): `~7.48` (`0.2`), `~5.65` (`0.3`), `~4.94` (`0.4`), `~4.73` (`0.5`), **`~4.69` (`0.7`)**, `~4.80` (`0.9`), `~4.80` (`1.0`), `~4.76` (`1.1`).
    * `k=30` (green): plateaus at `~9.82–9.85` (`h=0.2..0.4`), drops to `~7.52` (`0.5`), `~5.38` (`0.7`), `~4.90–4.93` (`0.9..1.1`).
    * `k=60` (red): `~9.84–9.85` (`h=0.2..0.4`), spikes up to **`~10.42` (`0.5`)**, drops to `~6.83` (`0.7`), `~5.14` (`0.9`), `~4.97` (`1.0`), `~4.82` (`1.1`).
    * `k=252` (purple): plateaus at `~9.85–9.90` (`h=0.2..0.5`), declines monotonically to `~8.99` (`0.7`), `~7.26` (`0.9`), `~6.40` (`1.0`), `~5.92` (`1.1`) — still far worse than `k=1, 2` even at `h=1.1`!
    * *Subtle observation:* Although GARCH(2) is order-2 Markovian, `k=1` actually achieves slightly lower `MSE_h` (`~4.65` at `h=0.4`) than `k=2` (`~4.69` at `h=0.7`) and far lower at `h=0.2` (`4.83` vs `7.48`).
  * **Right panel (`Apple close daily return with t_N = 252`):**
    * `k=1, 2, 30, 60`: start at `~0.0358–0.0390` (`h=0.2`), immediately drop to a flat floor of **`~0.0282–0.0293`** across `h ∈ [0.3, 1.1]`.
    * `k=252` (purple): stuck high at `~0.0662` (`0.2`), `~0.0637` (`0.3`), `~0.0635` (`0.4`), then plunges to **`~0.0290`** at `h=0.5` and matches `k=1..60` (`~0.0284–0.0290`) for `h ≥ 0.5`.
    * *Scale observation:* `MSE_h ≈ 0.029` implies RMSE `~0.17` (`17%`), orders of magnitude larger than raw daily AAPL log-returns (`~1.5–2%`), indicating the plot uses either rescaled returns ($\sqrt{\Delta t}/\sigma$ or standardized) or cumulative/base-1 prices (compare unused draft `h_plot.PNG`, whose title literally reads `"Apple close price with t_N = 252"` with the same `0.024–0.060` range!).
* **Scientific Claim:** Truncating the kernel product to Markov order `k ≪ N` prevents kernel degeneracy on length-252 series and lowers predictive `MSE_h` at smaller bandwidths.

---

## Figure 3: Sample Trajectory Comparisons for Stock & AR (`stock_sbts.PNG`, `ar_sbts.PNG`)

* **PDF Location:** Section 4.3, p. 5 (`RobustTimeSeriesGeneration.tex` L493–511, `\label{fig:sbts_comparison}`).
* **Layout & Axes:** Two side-by-side subfigures, each containing a 2-panel (`Data` left vs `SBTS` right) plot of a single multivariate trajectory over X-axis `time` (`0` to `24` — **25 time points**):
  * **(a) Stock (`stock_sbts.PNG`, `\label{fig:stock_sbts}`):** 6 channels on base-one scale (all 6 channels anchored at `1.0` at `t=0`). Brown = Volume (`[0.52, 2.24]` Data; `[0.47, 2.61]` SBTS); 5 colored curves (OHLC + Adj Close) stay tightly bundled around `[0.93, 1.05]` (Data) and `[0.94, 1.07]` (SBTS).
  * **(b) AR (`ar_sbts.PNG`, `\label{fig:ar_sbts}`):** 5 correlated Gaussian AR(1) channels all starting at `0.0` at `t=0`. Data spans `[-2.1, +3.9]`; SBTS spans `[-2.3, +3.6]`.
* **Caption & Text Claims:**
  * Caption (p. 5): Compares a random subset of original (`left`) and SBTS (`right`) trajectories for Stock (base-one scale) and AR.
* **Plot-Read Observations (`read_file` on `stock_sbts.PNG`, `ar_sbts.PNG`):**
  * **Sequence length = 25 points (`t = 0..24`), NOT 24:** Both `stock_sbts.PNG` and `ar_sbts.PNG` clearly plot 25 discrete time indices `0, 1, ..., 24`, anchored at `1.0` (Stock base-1) and `0.0` (AR $x_0=0$), implying 24 increments/returns inverted to 25 level points (or `N=24` plus $X_0$).
  * **Visual quality:** In Stock, SBTS preserves the tight co-movement of the 5 price channels and the high-variance multiplicative jumps of Volume (`brown`), though both panels show only 1 sample each. In AR, SBTS visually captures strong positive cross-channel correlation ($\sigma = 0.8$) and autoregressive smoothness ($\phi = 0.5$).
* **Scientific Claim:** Qualitative visual support that SBTS generates realistic multivariate co-movement on Stock (base-one) and AR(1) trajectories.

---

## Figure 4: MLE Parameter Distributions — Random-Parameter OU (`ou_distrib_252.PNG`)

* **PDF Location:** Section 5.2, p. 6 (`RobustTimeSeriesGeneration.tex` L636–643, `\label{fig:ou_params}`).
* **Layout & Axes:** 3 side-by-side KDE density plots (`Data` blue, `SBTS` orange, `Real` green) for 1,000 length-252 OU paths ($\Delta t = 1/252$, 1st–99th percentile trimmed) with true parameters drawn uniformly from Table 4's `Range` ($\theta \in [0.5, 2.5]$, $\mu \in [0.5, 1.5]$, $\sigma \in [0.1, 0.5]$):
  * Panel 1 (`Distribution of params θ`): X-axis `[0, 45]`, Y-axis `[0, 0.53]`.
  * Panel 2 (`Distribution of params μ`): X-axis `[0, 4]`, Y-axis `[0, 1.5]`.
  * Panel 3 (`Distribution of params σ`): X-axis `[0.0, 0.68]`, Y-axis `[0, 7.4]`.
* **Caption & Text Claims:**
  * Section 5.2 (p. 5): *"For the Ornstein-Uhlenbeck data, our results presented in Figure 4 show that the estimated parameters are **remarkably consistent** between the real and synthetic data, with similar distributions observed for both."*
* **Plot-Read Observations (`read_file` on `src/figures/ou_distrib_252.PNG` — MAJOR TEXT-VS-PLOT CONTRADICTION):**
  * **Panel 1 ($\theta$):** `Real` (green) is a uniform box on `[0.5, 2.5]` (density `~0.50`). Both `Data` (blue, peak `~0.11` around `3–4`, long right tail to `~20–40`) and `SBTS` (orange, peak `~0.13` around `2–3`, right tail to `~20`) exhibit severe finite-sample MLE upward bias (expected on $T=1$ year of OU data) and match each other closely.
  * **Panel 2 ($\mu$):** `Real` (green) is uniform on `[0.5, 1.5]` (density `~1.0`). `Data` (blue, peak `~1.45` at `1.0`) and `SBTS` (orange, peak `~1.40` at `0.95`, with a small right tail extending to `~3.5`) match reasonably well.
  * **Panel 3 ($\sigma$) — DIRECT CONTRADICTION OF SECTION 5.2 PROSE:** `Real` (green) and `Data` (blue) both match the true uniform distribution on **`[0.1, 0.5]`** (density **`~2.4–2.8`**). In stark contrast, **`SBTS` (orange) COMPLETELY COLLAPSES into a narrow bell-shaped peak centered around `σ ≈ 0.27–0.28` with peak density `~7.1` and almost zero mass below `0.18` or above `0.48`!**
  * This directly disproves Section 5.2's claim that OU parameters are "remarkably consistent" — in fact, SBTS suffers the **exact same volatility-averaging collapse on OU $\sigma$** that Section 5.2 attributes only to Heston ($\xi, \rho$)! (Notably, Section 5.2 p. 6 even has a Freudian slip writing *"an averaged value for **$\sigma$**"* inside the Heston paragraph, where $\sigma$ does not exist!)
* **Scientific Claim (Text vs Actual Evidence):** Authors claim OU parameters match between Data and SBTS; actual plot proves SBTS matches $\theta$ and $\mu$ well but **fails to recover heterogeneous volatility $\sigma$** across a mixture of OU processes.

---

## Figure 5: MLE Parameter Distributions — Random-Parameter Heston (`heston_distrib_100.PNG`)

* **PDF Location:** Section 5.2, p. 6 (`RobustTimeSeriesGeneration.tex` L646–653, `\label{fig:heston_params}`).
* **Layout & Axes:** 5 KDE panels (`Data` blue, `SBTS` orange, `Real` green) arranged 2–1–2 for Heston parameters drawn uniformly from Table 4's `Range` ($\kappa \in [0.5, 4]$, $\theta \in [0.5, 1.5]$, $\xi \in [0.01, 0.9]$, $\rho \in [-0.9, 0.9]$, $r \in [0.02, 0.1]$):
  * Top-left (`param κ`): X `[-2, 18]`, Y `[0, 0.31]`.
  * Top-right (`param θ`): X `[-1, 9]`, Y `[0, 1.05]`.
  * Middle (`param ξ`): X `[-0.2, 1.1]`, Y `[0, 5.2]`.
  * Bottom-left (`param ρ`): X `[-1.3, 1.3]`, Y `[0, 6.2]`.
  * Bottom-right (`param r`): X `[-1.6, 1.7]`, Y `[0, 13.0]`.
* **Caption & Text Claims:**
  * Section 5.2 (p. 5–6): Claims `N = 252` for both OU and Heston (contradicted by filename `heston_distrib_100.PNG` and Appendix C stating **`length 100`**!). States $\kappa, \theta, r$ are consistent between real and synthetic data while $\xi$ and $\rho$ collapse into narrow Gaussians centered at the midpoint of the random-sampling range.
* **Plot-Read Observations (`read_file` on `src/figures/heston_distrib_100.PNG`):**
  * **$\kappa$:** `Real` box on `[0.5, 4.0]` (density `~0.28`); `Data` (peak `~0.165` near `2.5`) and `SBTS` (peak `~0.14` near `2.5`, both trailing to `~15`) match well.
  * **$\theta$:** `Real` box on `[0.5, 1.5]` (density `~1.0`); `Data` is bimodal with main peak `~0.94` near `0.9` AND a sharp secondary mode at **`θ ≈ 0.1`** (density `~0.44`, likely boundary/Feller violation artifacts), whereas `SBTS` peaks at `~0.90` near `0.9`, misses the `θ ≈ 0.1` mode, and has a long right tail up to `~8–9`.
  * **$\xi$ (vol-of-vol):** `Real` and `Data` span `[0.01, 0.9]` uniformly (density `~1.1–1.3`), while **`SBTS` collapses sharply to `[0.38, 0.72]` centered at `~0.50` (peak density `~5.0`)**.
  * **$\rho$ (leverage correlation):** `Real` and `Data` span `[-0.9, 0.9]` uniformly (density `~0.55–0.70`), while **`SBTS` collapses dramatically to `[-0.18, +0.18]` centered at `0.0` (peak density `~6.0`)**.
  * **$r$ (drift):** `Real` is a narrow spike on `[0.02, 0.1]` (density `~12.5`), while BOTH `Data` and `SBTS` MLEs are extremely noisy/flat across **`[-1.4, +1.5]`** (density `< 0.7`), matching each other mainly because $r$ is nearly unidentifiable over $100$ daily steps (`T = 100/252 ≈ 0.4` yr).
* **Scientific Claim:** Demonstrates a genuine structural limitation of constant-diffusion KDE SBTS: it averages out cross-trajectory heterogeneity in stochastic-volatility ($\xi$) and correlation ($\rho$) parameters.

---

## Figure 6: Scaling Procedure Demonstration on Low-Volatility OU (`scaling_data.PNG`)

* **PDF Location:** Section 6, p. 6 (`RobustTimeSeriesGeneration.tex` L685–691, `\label{fig:scaled_data}`).
* **Layout & Axes:** 3 side-by-side panels showing 4 sample paths over `time ∈ [0, 251]` (`Δt = 1/252, h = 0.2, k = 1`) for OU with $\sigma = 0.001, \theta = \mu = 1$ (initialized at `1.0`):
  * Left (`Data`): Y-axis **`[0.9990, 1.0012]`** (total span `~0.0022`).
  * Middle (`SBTS` — unscaled): Y-axis **`[0.91, 1.04]`** (total span `~0.13`, **~60× too wide!**).
  * Right (`SBTS` — scaled via $\tilde{R} = R \cdot \sqrt{\Delta t} / \sigma(R)$): Y-axis **`[0.9985, 1.0015]`** (total span `~0.0030`).
* **Caption & Text Claims:**
  * Section 6 (p. 6): Because unit-diffusion SBTS SDE $dX_t = \alpha_t^* dt + dW_t^{\mathbb{P}}$ has inherent step variance $\Delta t$, when true increment variance $\sigma^2 \Delta t \ll \Delta t$, the drift cannot sufficiently damp Brownian fluctuations; rescaling increments by $\sqrt{\Delta t}/\sigma(R)$ fixes the scale.
* **Plot-Read Observations (`read_file` on `src/figures/scaling_data.PNG`):**
  * Both the middle and right panels carry the identical Y-axis label `SBTS` (only the caption distinguishes unscaled vs scaled).
  * Confirms the ~60× volatility explosion without scaling (`[0.91, 1.04]` vs `[0.9990, 1.0012]`; note $\sqrt{\Delta t} = 1/\sqrt{252} \approx 0.063$ vs $\sigma\sqrt{\Delta t} \approx 6.3\times 10^{-5}$).
  * With rescaling (right), SBTS restores the exact `10^-3` fluctuation scale (`[0.9985, 1.0015]`), though slightly wider than the 4 `Data` paths (`[0.9990, 1.0012]`).
* **Scientific Claim:** Validates Section 6's $\sqrt{\Delta t}/\sigma(R)$ variance-matching normalization as essential whenever empirical increment volatility differs significantly from $\sqrt{\Delta t}$.

---

## Figure 7: MLE Parameter Distributions — Fixed-Parameter OU (`ou_params_fix.PNG`)

* **PDF Location:** Appendix C, p. 8 (`RobustTimeSeriesGeneration.tex` L777–784, `\label{fig:ou_params2}`).
* **Layout & Axes:** 3 KDE panels (`Data` blue, `SBTS` orange, `Real` vertical black dashed line) for 1,000 length-252 OU paths with fixed parameters from Table 4 ($\theta = 1.5, \mu = 1.0, \sigma = 0.3$):
  * Left (`params θ`): X `[0, 200]`, Y `[0, 0.027]`.
  * Middle (`params μ`): X `[0.5, 1.5]`, Y `[0, 4.2]`.
  * Right (`params σ`): X `[0.18, 0.47]`, Y `[0, 13.5]`.
* **Caption & Text Claims:**
  * Section 5.2 (p. 6) & Appendix C (p. 8): When parameters are fixed across all samples rather than drawn from a wide range, SBTS matches real data distributions for all parameters including volatility $\sigma$.
* **Plot-Read Observations (`read_file` on `src/figures/ou_params_fix.PNG`):**
  * **$\theta$:** Dashed black `Real` line is at `1.5`, while BOTH `Data` (peak `~0.0225` at `~16`) and `SBTS` (peak `~0.0265` at `~14`) are severely right-skewed up to `150–200`, overlapping tightly.
  * **$\mu$:** Centered right on `1.0` (`Data` peak `~4.1`, `SBTS` slightly wider peak `~3.4` with heavier tails `0.6–1.4`).
  * **$\sigma$:** Centered right on `0.30` (`Data` peak `~13.0`, `SBTS` peak `~10.2` with slightly wider spread `[0.22, 0.42]` vs Data `[0.24, 0.36]`).
* **Scientific Claim:** Confirms SBTS accurately captures fixed-parameter OU dynamics (including volatility $\sigma$) when there is no cross-sample volatility mixture.

---

## Figure 8: MLE Parameter Distributions — Fixed-Parameter Heston (`heston_params_fix.PNG`)

* **PDF Location:** Appendix C, p. 8 (`RobustTimeSeriesGeneration.tex` L786–793, `\label{fig:heston_params2}`).
* **Layout & Axes:** 5 KDE panels (`Data` blue, `SBTS` orange, `Real` vertical black dashed line) for 1,000 length-100 Heston paths with fixed parameters (Table 4 claims $\kappa=3.0, \theta=0.5, \xi=0.7, \rho=0.7, r=0.02$):
  * Top-left (`param κ`): X `[-2, 32]`, Y `[0, 0.125]`.
  * Top-right (`param θ`): X `[-0.25, 1.25]`, Y `[0, 2.6]`.
  * Middle (`param ξ`): X `[0.45, 1.0]`, Y `[0, 6.0]`.
  * Bottom-left (`param ρ`): X `[0.0, 1.0]`, Y `[0, 4.4]`.
  * Bottom-right (`param r`): X `[-4.2, 4.8]`, Y `[0, 0.48]`.
* **Caption & Text Claims:**
  * Section 5.2 (p. 6) & Appendix C (p. 8): Fixed-parameter Heston yields consistent distributions between Data and SBTS for all five parameters, including $\xi$ and $\rho$.
* **Plot-Read Observations (`read_file` on `src/figures/heston_params_fix.PNG` — TABLE 4 CONTRADICTION):**
  * **CRITICAL MISMATCH ON `param θ` (top-right panel):** Table 4 (p. 8) lists Heston Fixed **`θ = 0.5`**, yet in Figure 8's top-right panel (`Distribution of param θ`), the dashed black `Real` vertical line sits unmistakably at **`θ ≈ 0.02`** (just right of `0.0`, NOT `0.5`!), and BOTH `Data` (peak `~2.52`) and `SBTS` (peak `~2.28`) peak right at `0.02` with a broad secondary shoulder over `[0.3, 0.8]`!
  * **$\kappa$ (top-left):** Dashed line at `3.0`; `Data` (peak `~0.123`) and `SBTS` (peak `~0.110`) match closely with right tail to `25`.
  * **$\xi$ (middle):** Dashed line at `0.70`; `Data` peaks sharply at `~5.8` around `0.70`, while `SBTS` is noticeably flatter/wider (peak `~3.75` centered near `0.68`, spreading down to `0.50` and up to `0.93`).
  * **$\rho$ (bottom-left):** Dashed line at `0.70`; `Data` peaks at `~4.25` around `0.72` (small mode near `0.18`), `SBTS` peaks at `~3.8` slightly left-shifted around `0.68` (small mode near `0.22`).
  * **$r$ (bottom-right):** Dashed line at `~0.02`; both `Data` and `SBTS` peak around `~0.44–0.46` near `0` spanning `[-3.5, +3.5]`.
* **Scientific Claim:** Demonstrates fixed-parameter Heston parameter recovery is dramatically better than the random-mixture case (Fig. 5), though SBTS still widens the $\xi$ distribution and Table 4 misreports the fixed $\theta$ value (`0.5` vs plotted `0.02`).

---

## Unused Image Assets in `src/figures/` (Marked `"usage": "ignore"` in `00README.json`)

1. **`h_plot.PNG`:** Earlier 2-curve version of Figure 2 comparing only `k=1` vs `k=252` on `"GARCH data with t_N = 252"` (`MSE_h`: `k=1` flat `~4.85`, `k=252` `~9.2` dropping to `~6.05`) and `k=30` vs `k=252` on **`"Apple close price with t_N = 252"`** (`MSE_h`: `k=30` `~0.0305 → 0.0243`, `k=252` `~0.056–0.059 → 0.0243`). Reveals that the Apple panel originally referred to close **price** (base-1 or normalized) before being relabeled "Apple close daily return" in Figure 2.
2. **`ou_252_plot.PNG`:** 2-panel trajectory comparison (`Data` vs `SBTS`, 4 paths each, `time ∈ [0, 251]`, initialized at `1.0`, spanning `[0.55, 1.35]` Data vs `[0.69, 1.25]` SBTS).
3. **`ou_cov_map_252.PNG`:** 2-panel `252 × 252` covariance matrix heatmaps for OU (`Data` vs `SBTS`). Visually similar upper-left-to-lower-right growth structure, but the colorbar reveals **`SBTS` reaches `~0.095` vs `Data` `~0.072`** (~32% covariance inflation at $t=252$).
4. **`ou_var_quad_252.PNG`:** Histogram + KDE overlay of empirical path quadratic variation for random-parameter OU (`Data` in red vs `SBTS` in gray). `Data` spans `[0.01, 0.25]` with peak near `0.02` (matching $\sigma^2$ for $\sigma \sim \mathcal{U}[0.1, 0.5]$), while **`SBTS` collapses into a narrow peak around `~0.08` (peak density `~13–15`, matching $\sigma \approx 0.28$)** — directly confirming the undisclosed Figure 4 OU $\sigma$-collapse!
