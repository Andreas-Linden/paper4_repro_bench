# Figures Inventory — Paper #34: 3MSBM (`arXiv:2506.10168v2`)

**Source:** Local arXiv `2506.10168v2.pdf` (31 pages) and `src/Images/` (14 PNG files total — 14 compiled, 0 unused).  
**Epistemic boundary:** All captions, text claims, direct `read_file` visual inspections, and pixel-calibrated numeric readings are extracted strictly from local paper files (`2506.10168.pdf`, `src/*.tex`, and `src/Images/*.png`). No GitHub repositories or external web resources were accessed.

---

## Summary Table of All 14 Compiled Figures (14 Unique PNG Assets / 14 `\includegraphics` Calls)

| Compiled Figure | Source Image File (`src/Images/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `Screenshot_2025-05-05.png` | p. 2 | `fig:SBvsmmSB` | 2D synthetic 4-marginal trajectory comparison (`3MSBM` vs `Vanilla SB`) | Compiled |
| **Figure 2** | `dyn_princ.png` | p. 5 | `fig:dyn_princ` | Dynamic programming backward ODE schematic ($P_t, r_t$) | Compiled |
| **Figure 3** | `bridges.png` | p. 5 | `fig:3margbridges` | 2D 3-marginal momentum Brownian bridge realizations | Compiled |
| **Figure 4** | `iter_rec.png` | p. 6 | `fig:iter_rec` | Forward/backward velocity quiver propagation schematic (Alg. 1 lines 4–9) | Compiled |
| **Figure 5** | `LV_comp.png` | p. 7 | `fig:LV_comp` | Empirical 2D trajectories on **Lotka-Volterra (LV)** (4 methods) | Compiled |
| **Figure 6** | `gom_comp.png` *(LaTeX calls `Images/GoM_comp.png` — case mismatch)* | p. 7 | `fig:GoM_comp` | Empirical 2D trajectories on **Gulf of Mexico (GoM)** (4 methods) | Compiled |
| **Figure 7** | `EB_comp.png` | p. 9 | `fig:EB_comp` | Empirical 100D PCA scatter `(PC1–PC2, PC3–PC4)` on **EB-100** (Ground Truth + 4 methods) | Compiled |
| **Figure 8** | `gom_point.png` | p. 9 | `fig:gom-points` | Empirical GoM conditional bridges (`1-point Bridge` vs `4-point Bridge`) | Compiled |
| **Figure 9** | `w2.png` | p. 9 | `fig:ablation` *(duplicate label!)* | **Empirical line plot:** GoM mean left-out $\mathcal{W}_2$ vs number of pinned points (`1..4`) | Compiled |
| **Figure 10** | `lambdaj.png` | p. 9 | `fig:lambdaj` | **Empirical/analytic log-scale plot:** Decay of $|\lambda_j|$ vs future point index `j = 1..9` | Compiled |
| **Figure 11** | `training_time.png` | p. 10 | `fig:time_hours_min` | **Empirical grouped bar chart:** Training time `%` (`3MSBM` vs `DMSB = 100%`) across 4 datasets | Compiled |
| **Figure 12** | `memory.png` | p. 10 | `fig:memory` | **Empirical grouped bar chart:** Allocated GPU memory `%` on EB-100 (`BS = 256, 512`) | Compiled |
| **Figure 13** | `gom_sigma.png` | p. 30 | `fig:gom_sigma` | Empirical GoM trajectories across noise scales $\sigma \in \{0.05, 0.4, 1.0\}$ | Compiled |
| **Figure 14** | `ablation_study.png` | p. 31 | `fig:ablation` *(duplicate label!)* | **Empirical line plots:** Validation & Training `SWD` vs $\sigma \in [0.05, 1.0]$ on `EB` and `GoM` | Compiled |

*Note on LaTeX case-sensitivity & duplicate labels:*
1. `Experiments.tex:24` calls `\includegraphics{Images/GoM_comp.png}` whereas the disk file is lowercase `src/Images/gom_comp.png` (breaks compilation on case-sensitive Linux filesystems without case-folding).
2. Both **Figure 9** (`Experiments.tex:158`) and **Figure 14** (`Appendix.tex:1200`) declare `\label{fig:ablation}`. Because the second definition overwrites the first in `.aux`, Section 4.5 (p. 9, `Experiments.tex:175`) erroneously renders **"Figure 14 demonstrates that incorporating multiple pinned points..."** instead of **Figure 9**.

---

## Figure 1: Trajectory Comparison Between Vanilla SB and 3MSBM (`Screenshot_2025-05-05.png`)

* **PDF Location:** Section 1, p. 2 (`Introduction.tex:11–18`, `\label{fig:SBvsmmSB}`).
* **Layout & Axes:** Two side-by-side 2D scatter/trajectory panels without numeric ticks: Left = `3MSBM (Ours)`, Right = `Vanilla SB`. Legend: blue `q_0`, orange `q_1`, green `q_2`, red `q_3`, black line `Trajectories`, light-gray background dots showing intermediate marginal clouds.
* **Caption & Text Claims:**
  * Caption (p. 2): *"Trajectory comparison between by vanilla SB, and our 3MSBM."* (Contains grammar typo `"between by"`.)
  * Section 1 (p. 2): Lifting dynamics to phase space (incorporating velocity coupled with position) yields smooth trajectories traversing multiple time-indexed marginals in position space without discontinuities.
* **Plot-Read Observations (`read_file` on `src/Images/Screenshot_2025-05-05.png`):**
  * Four Gaussian clusters positioned at the four corners of a square (`q_0` bottom-left, `q_1` top-left, `q_2` top-right, `q_3` bottom-right).
  * `3MSBM (Ours)` displays 4 smooth, rounded C-shaped arcs curving through `q_0 → q_1 → q_2 → q_3` with continuous tangent directions; `Vanilla SB` displays noisy, jittery piecewise paths with sharp ~90° kinks inside `q_1` and `q_2`.
  * *Omission:* Exact synthetic setup (cluster centers, variances, $\sigma$, number of SDE steps) is not documented anywhere in the paper.
* **Scientific Claim:** Illustrates conceptually why second-order phase-space multi-marginal bridges avoid sharp directional kinks present in piecewise first-order Schrödinger bridges.

---

## Figure 2: Visualization of the Dynamic Principle (`dyn_princ.png`)

* **PDF Location:** Section 3.1, p. 5 (`Methodology.tex:122–129`, `\label{fig:dyn_princ}`).
* **Layout & Axes:** Non-empirical conceptual schematic along a timeline with 4 pinned states $\bar{m}_0, \bar{m}_1, \bar{m}_2, \bar{m}_3$ and 3 nested segment boxes (`0 ≤ t < t_1`, `t_1 ≤ t < t_2`, `t_2 ≤ t < t_3`). Green leftward arrows denote backward ODEs for $P_t, r_t$.
* **Caption & Text Claims:**
  * Caption (p. 5): $P_t, r_t$ in Eq. (5) are solved backward, propagating the influence of future pinned points into preceding segments through the intermediate constraints.
* **Plot-Read Observations (`read_file` on `src/Images/dyn_princ.png`):**
  * **CRITICAL FORMULA TYPOS INSIDE SCHEMATIC vs Eq. (5):**
    * Rightmost box correctly states $P_3 = R^{-1}$ and $r_3 = -\bar{m}_3$.
    * All three preceding boxes (`n = 2, 1, 0`) write **`P_n = (P_{n+} - R)^{-1}`** (wrong sign `- R` instead of `+ R` AND missing inverse `^{-1}` on `P_{n+}`) and **`r_n = P_n(P_{n+} r_{n+} - R \bar{m}_n)`** (missing inverse `^{-1}` on `P_{n+}`), directly contradicting Eq. (5) (`P_n = (P_{n^+}^{-1} + R)^{-1}`, `r_n = P_n(P_{n^+}^{-1} r_{n^+} - R \bar{m}_n)`).
* **Scientific Claim:** Illustrates backward dynamic programming recursion propagating terminal/intermediate soft quadratic constraints $R$ from $t_N$ back to $t_0$.

---

## Figure 3: Bridge Materializations Among 3 Pinned Points (`bridges.png`)

* **PDF Location:** Section 3.1, p. 5 (`Methodology.tex:131–138`, `\label{fig:3margbridges}`).
* **Layout & Axes:** Single 2D trajectory plot, X-axis `[-2, 2]`, Y-axis `[-1.5, 0.5]` (extends to `~[-1.65, 0.7]`), colorbar `Time steps` from `0.0` (dark blue) to `2.0` (dark red). Black crosses (`×`) mark 3 `Pinned Points`.
* **Caption & Text Claims:**
  * Caption (p. 5): Bridge materializations among 3 pinned points.
  * Section 3.1 (p. 5): Depicts stochastic realizations of Eq. (7) ($t_0=0, t_1=1, t_2=2$) converging tightly to all 3 pinned points.
* **Plot-Read Observations (`read_file` on `src/Images/bridges.png`):**
  * Pinned points located at approximately `(-1.85, 0.24)` ($t=0$), `(1.44, 0.04)` ($t=1$), and `(1.48, -1.56)` ($t=2$).
  * Stochastic trajectories fan out in the middle of each segment (vertical spread `~0.8` near $x=0$, horizontal spread `~0.6` near $y=-0.7$) and pinch cleanly onto the crosses at $t=1$ and $t=2$, curving smoothly downward right before $t=1$ in anticipation of $\bar{x}_2$.
* **Scientific Claim:** Demonstrates that the closed-form 3-marginal momentum Brownian bridge (Eq. 7) anticipates future pinned point $\bar{x}_2$ while passing smoothly through $\bar{x}_1$ and $\bar{x}_2$.

---

## Figure 4: Iterative Propagation of Dynamics for Velocity Profile Approximation (`iter_rec.png`)

* **PDF Location:** Section 3.2, p. 6 (`Methodology.tex:191–199`, `\label{fig:iter_rec}`).
* **Layout & Axes:** Two side-by-side 2D quiver plots: Left = `Direction: Forward`, Right = `Direction: Backward`. X-axis `[-2.0, 1.5]`, Y-axis `[-1.7, 0.3]`. Clusters: pink `X_0` near `(-1.8, 0.2)`, dark purple `X_1` near `(1.45, 0.0)`, medium purple `X_2` near `(-0.5, -1.6)`.
* **Caption & Text Claims:**
  * Caption (p. 6): Iterative propagation of dynamics using the optimal conditional acceleration to approximate the velocity profile $\pi_n(v_n \mid x_n)$ at the intermediate marginals.
  * Section 3.3 (p. 6): Corresponds to Algorithm 1 lines 4–9 (`for j = 0 to J` alternating forward `0 → T` and backward `T → 0` conditional SDE integrations to approximate unknown velocity conditionals without backpropagation).
* **Plot-Read Observations (`read_file` on `src/Images/iter_rec.png`):**
  * Left panel shows particles moving rightward from `X_0` to `X_1` (red/orange arrows) and then turning southwest from `X_1` to `X_2` (blue arrows). Right panel reverses the flow from `X_2` northeast to `X_1` (red arrows) and then leftward to `X_0` (blue arrows).
* **Scientific Claim:** Illustrates alternating forward/backward conditional bridge rollouts to infer latent initial/intermediate velocity distributions $\pi_n(v_n \mid x_n)$ from position-only snapshots.

---

## Figure 5: Trajectory Comparison on Lotka-Volterra (`LV_comp.png`)

* **PDF Location:** Section 4.1, p. 7 (`Experiments.tex:9–18`, `\label{fig:LV_comp}`).
* **Layout & Axes:** 2 × 2 grid without axis ticks/labels: Top-left `SBIRR`, Top-right `Smooth SB`, Bottom-left `MMFM`, Bottom-right `3MSBM(Ours)`. Colorbar `Time Marginal` (`t_0` dark blue → `t_8` dark red). Black dotted/translucent paths show inferred trajectories over ground-truth colored snapshot clouds.
* **Caption & Text Claims:**
  * Caption (p. 7): Trajectory comparison on LV among SBIRR, MMFM, Smooth SB, and our 3MSBM. *(Omits `MIOFlow`, `DMSB`, and `DeepRUOT`.)*
  * Section 4.1 (p. 7): 3MSBM outperforms baselines in inferring left-out marginals (`t_1, t_3, t_5, t_7`) while preserving training marginals (`t_0, t_2, t_4, t_6, t_8`).
* **Plot-Read Observations (`read_file` on `src/Images/LV_comp.png`):**
  * Ground-truth snapshots follow a C-shaped counterclockwise predator-prey arc from tight cluster `t_0` (top-middle) left to `t_1, t_2, t_3, t_4`, then fanning horizontally rightward across a wide dispersed cloud at `t_5..t_8`.
  * `SBIRR` covers `t_0..t_8` tightly (including `t_1`, matching its best Table 2 `SWD t_1 = 0.17`), with noisy local trajectory jitter.
  * `Smooth SB` produces smooth curves but visibly **cuts inside (misses) the `t_1` upper-left blue cluster** and leaves rightmost `t_8` red dots uncovered.
  * `MMFM` collapses onto a single thin deterministic spine, completely failing to capture the large dispersion at `t_6, t_7, t_8`.
  * `3MSBM(Ours)` produces smooth trajectories that cover the full spread of `t_3..t_8` well, while passing slightly below the upper tip of `t_1` (consistent with `SBIRR 0.17` beating `3MSBM 0.23` at `t_1` in Table 2).
* **Scientific Claim:** Qualitative visual support for Table 2 showing 3MSBM combines trajectory smoothness with full population variance coverage on Lotka-Volterra.

---

## Figure 6: Trajectory Comparison on Gulf of Mexico (`gom_comp.png` / LaTeX `GoM_comp.png`)

* **PDF Location:** Section 4.2, p. 7 (`Experiments.tex:20–28`, `\label{fig:GoM_comp}`).
* **Layout & Axes:** 2 × 2 grid without axis ticks/labels: `SBIRR`, `Smooth SB`, `MMFM`, `3MSBM(Ours)`. Colorbar `Time Marginal` (`t_0..t_8`).
* **Caption & Text Claims:**
  * Caption (p. 7): Trajectory comparison on GoM among SBIRR, MMFM, Smooth SB, and our 3MSBM.
  * Section 4.2 (p. 8): 3MSBM yields smoother trajectories with more accurate recovery of left-out marginals than SBIRR (noisier/kinked), MMFM (misses dynamics), and Smooth SB.
* **Plot-Read Observations (`read_file` on `src/Images/gom_comp.png`):**
  * Ground-truth snapshots trace a clockwise vortex loop starting at bottom-center `t_0` → bottom-left `t_1` → lower-left `t_2` → mid-left `t_3` → top-center `t_4` → upper-right `t_5` → right `t_6, t_7, t_8`.
  * `SBIRR` exhibits dense, slightly fuzzy black paths that closely touch `t_3` (matching its best Table 3 `SWD t_3 = 0.11`), while slightly missing `t_1` (passing above it).
  * `Smooth SB` shows several outlier chord-like trajectories cutting straight across the interior from `t_4` toward `t_7/t_8`, and misses `t_1` and `t_3`.
  * `MMFM` generates a thick, rigid oval missing `t_3` widely on the inside and overshooting outside `t_8` on the right.
  * `3MSBM(Ours)` smoothly passes directly through `t_1` and wraps closely through `t_5, t_6, t_7, t_8`, though its trajectories still pass noticeably to the right (inside) of the left-out `t_3` light-blue cluster (matching Table 3 `SWD t_3 = 0.14` vs `SBIRR 0.11`).
* **Scientific Claim:** Visually supports Table 3 on Gulf of Mexico vortex current trajectory inference.

---

## Figure 7: Embryoid Body 100D PCA Projections (`EB_comp.png`)

* **PDF Location:** Section 4.4, p. 9 (`Experiments.tex:131–137`, `\label{fig:EB_comp}`).
* **Layout & Axes:** 2 rows (`PC2 vs PC1` top, `PC4 vs PC3` bottom; no numeric ticks) × 5 columns (`Ground Truth`, `SBIRR`, `DMSB`, `MMFM`, `3MSBM(Ours)`). Colorbar `Time Marginal` (`t_0` dark blue → `t_4` red-orange).
* **Caption & Text Claims:**
  * Caption (p. 9): Comparison of the evolution of the EB dataset on the 100-dimensional PCA feature space among SBIRR, MMFM, DMSB, and 3MSBM.
  * Section 4.4 (p. 9): 3MSBM recovers population dynamics closely matching ground truth; DMSB also generates accurate PCA reconstructions but takes ~2.5× longer to train.
* **Plot-Read Observations (`read_file` on `src/Images/EB_comp.png`):**
  * `SBIRR` exhibits severe red (`t_4`) over-dispersion covering almost the entire support in both `PC1–PC2` and `PC3–PC4`, obscuring earlier marginals (`t_0..t_2`).
  * `MMFM` visibly under-disperses the upper-left red tail in `PC1–PC2` and exhibits a sharp artificial blue/red cluster separation in `PC3–PC4`.
  * `DMSB` and `3MSBM(Ours)` both closely reproduce the `Ground Truth` diagonal sweep in `PC1–PC2` and overlapping cloud geometry in `PC3–PC4`, with `3MSBM` matching the `PC1–PC2` upper-left tail slightly more tightly than `DMSB` (which spreads a bit wider toward top-left).
* **Scientific Claim:** Visually demonstrates high-dimensional (`d = 100`) trajectory preservation on EB-100 alongside Table 5.

---

## Figure 8: GoM Conditional Bridges — 1 vs 4 Pinned Points (`gom_point.png`)

* **PDF Location:** Section 4.5, p. 9 (`Experiments.tex:141–148`, `\label{fig:gom-points}`).
* **Layout & Axes:** Two side-by-side 2D GoM plots without axis ticks: Left `1-point Bridge`, Right `4-point Bridge`, colorbar `t_0..t_8`.
* **Caption & Text Claims:**
  * Caption (p. 9): Conditional bridges on GoM currents using LEFT: 1 pinned point, RIGHT: 4 pinned points.
  * Section 4.5 (p. 9): Incorporating multiple future pinned points yields smoother, more accurate trajectory inference than conditioning only on the single nearest point.
* **Plot-Read Observations (`read_file` on `src/Images/gom_point.png`):**
  * `1-point Bridge` creates a visibly sharper corner near `t_2`, bows outward above `t_4`, and misses `t_1` slightly upward; `4-point Bridge` rounds the trajectory into a smoother vortex arc passing directly through `t_1` and hugging `t_4, t_5, t_6` more closely.
* **Scientific Claim:** Visual ablation proving multi-point future conditioning improves trajectory curvature over 1-point pairwise momentum bridges.

---

## Figure 9: Mean $\mathcal{W}_2$ vs Number of Pinned Points on GoM (`w2.png`)

* **PDF Location:** Section 4.5, p. 9 (`Experiments.tex:151–159`, `\label{fig:ablation}` — overwritten by Fig. 14!).
* **Layout & Axes:** Line plot; X-axis `Number of Pinned Points` (`1, 2, 3, 4`); Y-axis `W_2` (`0.0` to `~0.34`, ticks `0.0, 0.1, 0.2, 0.3`).
* **Caption & Text Claims:**
  * Caption (p. 9): Mean $\mathcal{W}_2$ distance of left-out marginals for varying number of pinned points.
  * Section 4.5 (p. 9): Performance improves sharply from 1 to 2–3 pinned points and plateaus beyond $K = n + 3$. *(Note: Text erroneously prints `"Figure 14 demonstrates..."` due to duplicate `\label{fig:ablation}`.)*
* **Plot-Read Observations (Pixel-Calibrated from `src/Images/w2.png`, max tick residual `0.00024` — NOT Tabulated in Paper):**

| Number of Future Pinned Points (`k`) | Pixel-Calibrated Mean Left-Out $\mathcal{W}_2$ (GoM) | Marginal Reduction vs Previous |
| :---: | :---: | :---: |
| **1** | **`0.310`** (`0.3097`) | — |
| **2** | **`0.176`** (`0.1755`) | `-43.3%` |
| **3** | **`0.150`** (`0.1504`) | `-14.3%` |
| **4** | **`0.140`** (`0.1400`) | `-6.9%` |

  * *Cross-check with Appendix Table 10d (GoM $\mathcal{W}_2$ for 3MSBM):* Mean of Table 10d's 4 validation time points `(0.20 + 0.18 + 0.07 + 0.09) / 4 = 0.135`, closely consistent with Figure 9's `k = 4` reading of `0.140` (within 5-seed variance/rounding). No error bars are plotted.
* **Scientific Claim:** Justifies truncating multi-marginal future lookahead to `k = 3` (or `4`) future pinned points in practice.

---

## Figure 10: Exponential Decay of $|\lambda_j|$ Coefficients (`lambdaj.png`)

* **PDF Location:** Section 4.5, p. 9 (`Experiments.tex:162–169`, `\label{fig:lambdaj}`).
* **Layout & Axes:** Semi-log line plot; X-axis `j` (`1..9`); Y-axis `|\lambda_j|` (`10^{-4}` to `~3×10^0`, log scale). 8 curves: `2 Points` (blue) through `9 Points` (gray).
* **Caption & Text Claims:**
  * Caption (p. 9): Exponential Decay of $|\lambda_j|$ coefficients for increasing number pinned points. *(Typo: missing `"of"`.)*
  * Section 4.5 (p. 9) & Appendix B.2 (p. 20): $|\lambda_j|$ decays exponentially with lookahead index $j$, explaining why distant pinned points contribute negligibly.
* **Plot-Read Observations (`read_file` on `src/Images/lambdaj.png`):**
  * Values match the exact Appendix B.2.1 examples:
    * `2 Points`: `|λ_1| = 1.0`, `|λ_2| = 1.0`.
    * `3 Points`: `|λ_1| = 1.25`, `|λ_2| = 1.50`, `|λ_3| = 0.25`.
    * `4 Points`: `|λ_1| = 1.267`, `|λ_2| = 1.60`, `|λ_3| = 0.40`, `|λ_4| = 0.067`.
    * `9 Points`: peaks at `j = 2` (`~1.6–1.7`), then decays almost strictly linearly on log scale (`~0.42` at `j=3`, `~0.11` at `j=4`, `~0.030` at `j=5`, `~0.008` at `j=6`, `~0.0022` at `j=7`, `~0.00058` at `j=8`, `~0.00009` at `j=9`), matching the commented-out exponential law in `Appendix.tex:417` (`6 * exp(-1.317 * (j - 1))`, slope ~`e^{-1.317} ≈ 0.268` per step).
* **Scientific Claim:** Analytic justification for truncating multi-marginal lookahead at 3–4 future marginals.

---

## Figure 11: Training Time Percentage Comparison (`training_time.png`)

* **PDF Location:** Section 4.6, p. 10 (`Experiments.tex:223–230`, `\label{fig:time_hours_min}`).
* **Layout & Axes:** Grouped bar chart; X-axis datasets (`EB-100`, `GoM`, `LV`, `BAQ`); Y-axis `Percentage of Training Time (%)` (`0–100+`). Orange = `DMSB` (normalized to `100%` on every dataset), Blue = `3MSBM`.
* **Caption & Text Claims:**
  * Caption (p. 10): Training time percentage (%) comparison between 3MSBM and DMSB.
  * Section 4.4 (p. 9) & Section 4.6 (p. 10): 3MSBM is faster in wall-clock time on every dataset (`~2.5×` faster on EB-100).
* **Plot-Read Observations (Pixel-Calibrated from `src/Images/training_time.png` + Exact Cross-Check vs Commented-Out Raw Table at `Experiments.tex:195–204`):**

| Dataset | DMSB Bar (`%`) | 3MSBM Pixel-Calibrated (`%`) | Commented-Out Raw Table (`Experiments.tex:201–202`) | Exact Ratio & Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **`EB-100`** | `100%` | **`39.0%`** | `2:18` vs `5:51` (`138` vs `351` min) | `39.32%` (`2.54×` faster) |
| **`GoM`** | `100%` | **`19.1%`** | `0:34` vs `2:55` (`34` vs `175` min) | `19.43%` (`5.15×` faster) |
| **`LV`** | `100%` | **`12.5%`** | `0:21` vs `2:43` (`21` vs `163` min) | `12.88%` (`7.76×` faster) |
| **`BAQ`** | `100%` | **`62.9%`** | `2:03` vs `3:15` (`123` vs `195` min) | `63.08%` (`1.59×` faster) |

  * *Anomaly:* The compiled PDF hides raw wall-clock times behind normalized percentages (removing the commented-out raw table). Notice also a potential conflict with **Table 6** (p. 10), which reports **`773–812 s` (~13 min) per epoch** — meaning `2:18` (`8,280 s`) on EB-100 would correspond to only ~`10.7` epochs (or Table 6 reports per-outer-stage time rather than per-epoch time!).
* **Scientific Claim:** Matching-based 3MSBM cuts training wall-clock time by `37%–87%` relative to IPF-based DMSB across all four benchmarks.

---

## Figure 12: Allocated GPU Memory Percentage Comparison (`memory.png`)

* **PDF Location:** Section 4.6, p. 10 (`Experiments.tex:232–239`, `\label{fig:memory}`).
* **Layout & Axes:** Grouped bar chart on `EB-100`; X-axis batch size (`256`, `512`); Y-axis `Percentage of Allocated Memory (%)` (`0–100+`). Orange = `DMSB` (`100%`), Blue = `3MSBM`.
* **Caption & Text Claims:**
  * Caption (p. 10): Allocated memory percentage (%) comparison between 3MSBM and DMSB. *(Note: Caption omits dataset name `EB-100` and X-axis label `"Batch Size"`.)*
* **Plot-Read Observations (Pixel-Calibrated from `src/Images/memory.png` + Exact Cross-Check vs Commented-Out Raw Table at `Experiments.tex:208–217`):**

| Batch Size (`EB-100`) | DMSB Bar (`%`) | 3MSBM Pixel-Calibrated (`%`) | Commented-Out Raw Table (`Experiments.tex:214–215`) | Exact Ratio |
| :---: | :---: | :---: | :---: | :---: |
| **`256`** | `100%` | **`29.2%`** | `1.8 GB` vs `6.1 GB` | `29.51%` (`3.39×` less VRAM) |
| **`512`** | `100%` | **`29.8%`** | `3.7 GB` vs `12.3 GB` | `30.08%` (`3.32×` less VRAM) |
| **`1024`** *(dropped from Fig. 12)* | *(not plotted)* | *(not plotted)* | `7.1 GB` vs `NA` (DMSB OOM/unavailable) | — |

* **Scientific Claim:** Simulation-free matching reduces peak GPU VRAM by `~70%` relative to trajectory-caching DMSB on EB-100.

---

## Figure 13: GoM Trajectories Under Varying Diffusion Noise $\sigma$ (`gom_sigma.png`)

* **PDF Location:** Appendix E.6, p. 30 (`Appendix.tex:1189–1194`, `\label{fig:gom_sigma}`).
* **Layout & Axes:** 3 side-by-side GoM trajectory panels without axis ticks: `σ = 0.05`, `σ = 0.4`, `σ = 1.0`, colorbar `t_0..t_8`.
* **Caption & Text Claims:**
  * Caption (p. 30): Comparison of the trajectories inferred on the Gulf Mexico current dataset for different values of $\sigma$.
  * Appendix E.6 (p. 30): Low noise (`σ = 0.05`) produces overly tight trajectories; high noise (`σ = 1.0`) produces overly diffuse trajectories; moderate noise (`σ = 0.4`) balances smoothness and spread to match validation marginals.
* **Plot-Read Observations (`read_file` on `src/Images/gom_sigma.png`):**
  * At `σ = 0.05`, trajectories collapse into a narrow ribbon missing much of the `t_1`, `t_3`, and `t_7/t_8` spread (with one lone straight chord cutting from `t_4` to `t_7`).
  * At `σ = 0.4`, trajectories fan evenly across `t_1`, `t_5`, `t_6`, `t_7`, `t_8` while maintaining smooth vortex curvature (still slightly inside `t_3`).
  * At `σ = 1.0`, trajectories scatter chaotically across the domain with looping excursions outside `t_0..t_2` and past `t_8`.
* **Scientific Claim:** Qualitative visual support for choosing intermediate $\sigma \approx 0.3–0.4$ on GoM.

---

## Figure 14: SWD vs $\sigma$ Sensitivity Curves on EB and GoM (`ablation_study.png`)

* **PDF Location:** Appendix E.6, p. 31 (`Appendix.tex:1196–1201`, `\label{fig:ablation}` — duplicates Fig. 9's label!).
* **Layout & Axes:** Two side-by-side line plots: Left `EB` (`SWD ∈ [0.0, 0.4]`, `σ ∈ [0.05, 1.0]`); Right `GoM` (`SWD ∈ [0.0, 0.3]`, `σ ∈ [0.05, 1.0]`). Blue = `Validation`, Orange = `Training`. No error bars plotted.
* **Caption & Text Claims:**
  * Caption (p. 31): SWD from the marginals in the Validation and Training set for varying values of sigma on EB and GoM.
  * Appendix E.6 (p. 30): Training SWD stays consistent across all tested $\sigma$, whereas Validation SWD improves with increasing $\sigma$ up to an intermediate optimum before rising again.
* **Plot-Read Observations (Pixel-Calibrated from `src/Images/ablation_study.png` — NOT Tabulated in Paper):**

| Diffusion Scale $\sigma$ | EB Validation SWD | EB Training SWD | GoM Validation SWD | GoM Training SWD |
| :---: | :---: | :---: | :---: | :---: |
| **`0.05`** | `0.330` | `0.138` | `0.271` | `0.050` |
| **`0.10`** *(Table 5 EB $\sigma$)* | **`0.317`** | **`0.112`** | `0.233` | `0.052` |
| **`0.20`** | `0.316` | `0.119` | `0.205` | `0.033` |
| **`0.30`** *(Table 3 GoM $\sigma$)* | **`0.255`** *(EB min)* | `0.129` | **`0.201`** | **`0.034`** |
| **`0.40`** | `0.269` | `0.146` | `0.211` | `0.043` |
| **`0.50`** | `0.289` | `0.113` | **`0.200`** *(GoM min)* | `0.026` |
| **`0.70`** | `0.335` | `0.126` | `0.219` | `0.044` |
| **`0.80`** | `0.321` | `0.123` | `0.234` | `0.025` |
| **`1.00`** | `0.343` | `0.134` | `0.249` | `0.025` |

  * **CRITICAL CONTRADICTION WITH MAIN TABLES 3 & 5:**
    1. **EB (`σ = 0.1` reported in App. E.5, `Appendix.tex:1100`):** Figure 14 plots EB Validation SWD `≈ 0.317` and Training SWD `≈ 0.112` at `σ = 0.1` (and reaches its minimum `0.255` at `σ = 0.3`, NOT `0.1`!), whereas **Table 5** reports `SWD t_1 = 0.48`, `SWD t_3 = 0.38` (mean `= 0.43`) and `Rest SWD = 0.36` (**3.2× higher** than Figure 14's `0.112` Training SWD!).
    2. **GoM (`σ = 0.3` reported in App. E.3, `Appendix.tex:916`):** Figure 14 plots GoM Validation SWD `≈ 0.201` and Training SWD `≈ 0.034` at `σ = 0.3`, whereas **Table 3** reports `SWD t_1, t_3, t_5, t_7 = 0.14, 0.14, 0.08, 0.06` (mean `= 0.105`, **nearly 2× lower** than Figure 14's `0.201`!) and `Rest SWD = 0.05` (higher than Figure 14's `0.034`).
* **Scientific Claim:** Demonstrates moderate sensitivity of held-out marginal SWD to diffusion strength $\sigma$, with flat training marginal fidelity.
