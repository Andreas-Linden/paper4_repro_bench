# Figures Inventory — Paired Paper #37: IDBM (`arXiv:2304.00917v2` / JMLR 2023) & DSBM (`arXiv:2303.16852v3` / NeurIPS 2023)

**Sources:**
* **Part A — IDBM:** Local arXiv `2304.00917.pdf` (51 pages, identical camera-ready content to `jmlr_23-0527.pdf`, JMLR Vol. 24 No. 374, 2023), `37a_idbm/src/main.tex`, `37a_idbm/src/figure/` (42 PDF assets total: 22 compiled across 12 figures + 20 uncompiled draft assets), and 150-DPI `pdftoppm` page renders (`p17, p25, p26, p27, p28, p30, p31, p32, p33, p42, p43, p44`).
* **Part B — DSBM:** Local arXiv `2303.16852.pdf` (41 pages, NeurIPS 2023 camera-ready), `37b_dsbm/src/main.tex`, `37b_dsbm/src/{Figs,img_celeba}/` (84 image assets total: 78 unique files referenced across 20 graphics figures + 6 uncompiled files; plus 1 TikZ diagram in Fig. 1 and 1 PGFPlots dual-axis chart in Fig. 7 reading `fid.csv` & `lpip.csv`), and 150-DPI `pdftoppm` page renders (`p2, p8, p9, p10, p29, p34, p36, p37, p38, p39, p40`) plus full-resolution `Figs/2d_sigma/transport.png`.
* **Epistemic Boundary:** Every caption, text claim, and plot-read observation below was extracted strictly from the local LaTeX sources, embedded CSVs (`fid.csv`, `lpip.csv`), and rendered PDF pages. Zero GitHub repositories or code hosts were accessed.

---

# Part A — IDBM (`arXiv:2304.00917v2`, JMLR Vol. 24(374), 2023)

## Summary Table of All 12 Compiled Figures (22 Unique PDF Assets) + 20 Uncompiled Assets

| Compiled Figure | PDF Page | LaTeX Location & Label | Asset(s) under `37a_idbm/src/figure/` | Type | Status |
| :---: | :---: | :--- | :--- | :--- | :---: |
| **Figure 1** | p. 17 | §3.4, `main.tex` L655–659 (`fig:sketch`) | `sketch.pdf` | Conceptual schematic (IPF vs IDBM geometry in path space) | Compiled |
| **Figure 2** | p. 25 | §6.1, `main.tex` L955–973 (`fig:normal_dbm_ipf_1d`) | `gaussian_rot_dbm_ipf.pdf` *(paired with Table 1)* | Empirical 1D Gaussian KL convergence ($i=1..5$, log-scale) | Compiled |
| **Figure 3** | p. 25 | §6.1, `main.tex` L984–990 (`fig:normal_dbm_ipf_sigma_1d`) | `gaussian_rot_dbm_sigmas.pdf`, `gaussian_rot_ipf_sigmas.pdf` | Empirical 1D Gaussian $\sigma$-sweep ($10^{-2}..10^{2}$, IDBM vs IPF) | Compiled |
| **Figure 4** | p. 26 | §6.1, `main.tex` L1002–1008 (`fig:normal_dbm_ipf_sigma_nd`) | `gaussian_rot_dbm_ipf_d5.pdf`, `gaussian_rot_dbm_ipf_d10.pdf` | Empirical multivariate Gaussian KL convergence ($d=5, 10$; 20 scenarios) | Compiled |
| **Figure 5** | p. 27 | §6.2, `main.tex` L1029–1042 (`fig:mixture_drifts`) | `mixture_{dbm,ipf}_{drift,net,terminal}.pdf` (6 files) | Empirical 1D Mixture true drift, NN drift & terminal KDE (IDBM vs IPF) | Compiled |
| **Figure 6** | p. 28 | §6.2, `main.tex` L1085–1093 (`fig:mixture_joint`) | `mixture_{sb,dbm,ipf}_joint.pdf` (3 files) | Empirical 2D joint couplings ($S^*_{0,1}$, $\widehat{M}^{(1)}_{0,1}$, $\widehat{F}^{(1)}_{0,1}$) | Compiled |
| **Figure 7** | p. 30 | §6.3, `main.tex` L1177–1181 (`fig:generative_fid`) | `cifar-10-fid.pdf` | Empirical CIFAR-10 test FID vs SGD steps (`SGM` vs `BDBM`) | Compiled |
| **Figure 8** | p. 31 | §6.3, `main.tex` L1192–1196 (`fig:generative_grid`) | `cifar-10.pdf` | Qualitative CIFAR-10 image grids ($\Delta t = 1/25, 1/100, 1/1000$ vs train) | Compiled |
| **Figure 9** | p. 32 | §6.4, `main.tex` L1223–1229 (`fig:tansfer_bwd_fwd`) | `idbm-transfer-bwd.pdf`, `idbm-transfer-fwd.pdf` | Empirical MNIST$\leftrightarrow$EMNIST test FID vs SGD steps (`IDBM`, `DIPF`, `BDBM`) | Compiled |
| **Figure 10** | p. 42 | App. D, `main.tex` L1559–1563 (`fig:idbm_grid_bwd`) | `idbm-grid-bwd.pdf` | Qualitative EMNIST$\to$MNIST paths $X_t$ & estimators $E_t$ (`IDBM`, `BDBM`) | Compiled |
| **Figure 11** | p. 43 | App. D, `main.tex` L1565–1569 (`fig:idbm_grid_fwd`) | `idbm-grid-fwd.pdf` | Qualitative MNIST$\to$EMNIST paths $X_t$ & estimators $E_t$ (`IDBM`) | Compiled |
| **Figure 12** | p. 44 | App. D, `main.tex` L1571–1575 (`fig:dipf_grid`) | `dipf-grid.pdf` | Qualitative MNIST$\leftrightarrow$EMNIST paths $X_t$ (`DIPF`, $\sigma=1.0, 0.5, 0.2$) | Compiled |
| *(Unused)* | — | *(none)* | 20 uncompiled PDFs in `figure/`: `circulant-embedding.pdf`, `figure.pdf`, `figure2.pdf`, `fit-hist.pdf`, `fl-fit-cifar10-{0,1}.pdf`, `noise.pdf`, `reverse-nn-{ve,vp}sde-grid-T{100,1000}-N{1,8}.pdf`, `reverse-{ve,vp}sde-{grid,w}.pdf`, `toy-num.pdf` | Uncompiled legacy/exploratory plots (VP-SDE/VE-SDE experiments dropped from paper) | **Not compiled** |

---

## Detailed Per-Figure Extraction — IDBM

### IDBM Figure 1: Conceptual Representation of IPF and IDBM Iterations (`figure/sketch.pdf`)
* **PDF Location:** Section 3.4, p. 17 (`main.tex` L655–659, `\label{fig:sketch}`).
* **Type:** Non-empirical conceptual diagram in path-measure space.
* **Text & Caption Claims:** Inspired by Bernton et al. (2019, Fig. 1); illustrates IPF alternating between $\mathcal{P}_{\mathcal{C}}(\cdot, \Upsilon)$ and $\mathcal{P}_{\mathcal{C}}(\Gamma, \cdot)$, whereas IDBM stays inside $\mathcal{P}_{\mathcal{C}}(\Gamma, \Upsilon)$ with KL ordering $D_{\mathrm{KL}}(\Pi^{(i)} \| S^*) \ge D_{\mathrm{KL}}(M^{(i)} \| S^*) \ge D_{\mathrm{KL}}(\Pi^{(i+1)} \| S^*)$ from Theorem 2.
* **Plot-Read Observations:** Three smooth curves meet at $S^*$ (bottom-left): upper curve $\mathcal{P}_{\mathcal{C}}(\cdot, \Upsilon)$ (orange diamonds $F^{(1)}, F^{(3)}$), lower curve $\mathcal{P}_{\mathcal{C}}(\Gamma, \cdot)$ (orange diamonds $F^{(2)}, F^{(4)}$) connected by dashed orange alternating arcs, and central curve $\mathcal{P}_{\mathcal{C}}(\Gamma, \Upsilon)$ along which blue asterisks $\Pi^{(1)}, \Pi^{(2)}, \Pi^{(3)}, \Pi^{(4)}$ and blue stars $M^{(1)}, M^{(2)}, M^{(3)}, M^{(4)}$ interleave monotonically toward $S^*$.
* **Scientific Claim:** Visually contrasts IPF's marginal-violating alternating half-bridge projections against IDBM's marginal-preserving bridge-mixture / Markov-projection iterates.

### IDBM Figure 2: 1D Gaussian KL Convergence — IPF vs. IDBM (`figure/gaussian_rot_dbm_ipf.pdf`)
* **PDF Location:** Section 6.1, p. 25 (`main.tex` L958, L970, `\label{fig:normal_dbm_ipf_1d}`).
* **Axes / Models / Scenario:** X-axis: iteration $i \in \{1, 2, 3, 4, 5\}$; Y-axis: $D_{\mathrm{KL}}(\cdot \| S^*_{0,1})$ on log-scale (`10^-11` to `10^0`). Scenario: $d=1, \mu_0 = -1, \mu_1 = 1, \Sigma_0 = \Sigma_1 = \sigma^2 = 1$. Curves: `F^(i)_{0,1}` (orange diamonds, IPF), `M^(i)_{0,1}(ρ_{C(0)} = 0)` (medium blue stars), `M^(i)_{0,1}(ρ_{C(0)} = 1)` (teal stars), `M^(i)_{0,1}(ρ_{C(0)} = -1)` (light blue stars).
* **Text & Caption Claims:** Analytical Gaussian KL; IDBM exhibits faster KL convergence than IPF across all three initializations despite indexing favoring IPF ($F^{(0)}_{0,1}$ already uses $R$).
* **Plot-Read Observations:**
  * IPF (`F^(i)_{0,1}`) starts at `~10^0` ($i=1$) and decays slowly to `~2 × 10^-2` at $i=5$ (linearly on log-scale, ~0.4 decades/iter).
  * IDBM (`ρ = 1` teal, `ρ = 0` blue, `ρ = -1` light blue) starts at `~3 × 10^-3`, `~1 × 10^-2`, `~2 × 10^-1` at $i=1$, and plunges linearly in log-KL at ~2.2 decades/iter down to **`~10^-11`**, **`~5 × 10^-11`**, and **`~2 × 10^-10`** by $i=5$ (8–9 orders of magnitude below IPF!).
* **Scientific Claim:** Demonstrates analytically that IDBM achieves dramatically faster geometric KL convergence than IPF in 1D Gaussian transport regardless of initial coupling correlation.

### IDBM Figure 3: 1D Gaussian Regularization Sweep $\sigma \in \{10^{-2}, \dots, 10^2\}$ (`figure/gaussian_rot_{dbm,ipf}_sigmas.pdf`)
* **PDF Location:** Section 6.1, p. 25 (`main.tex` L984–990, `\label{fig:normal_dbm_ipf_sigma_1d}`).
* **Axes / Panels:** Left = IDBM $D_{\mathrm{KL}}(M^{(i)}_{0,1} \| S^*_{0,1})$; Right = IPF $D_{\mathrm{KL}}(F^{(i)}_{0,1} \| S^*_{0,1})$. Shared log Y-axis `10^-100` to `10^20`; X-axis $i \in \{1, 2, 3, 4, 5\}$. Color gradient blue ($\sigma = 10^{-2}$) to red ($\sigma = 10^2$) across 9 curves (half-decade or intermediate spacing; prose writes $s = -2, \dots, 2$, yet **9 distinct colored lines** are visibly plotted, i.e., step `0.5` in $\log_{10}\sigma$!).
* **Text & Caption Claims:** IDBM converges rapidly for both small and large $\sigma$ (slowest at $\sigma = 1$), whereas IPF degrades severely as $\sigma \to 0$.
* **Plot-Read Observations:**
  * Left (IDBM): Topmost (slowest) gray curve ($\sigma = 1$) ends near `~10^-10` at $i=5$; both small $\sigma = 10^{-2}$ (dark blue, `~10^-35` at $i=5$) and large $\sigma = 10^2$ (dark red, `~10^-77` at $i=5$) converge dramatically faster.
  * Right (IPF): Large $\sigma = 10^2$ (dark red) decays to `~10^-40` at $i=5$, but small $\sigma$ curves (blue/purple) stay completely flat above `10^0` (near `~10^4` for $\sigma = 10^{-2}$) across all 5 iterations, confirming IPF stagnation in the small-noise regime.
  * **Minor Plot-vs-Text Detail:** Prose L992 writes "$s = -2, \dots, 2$" (implying 5 integer powers), whereas 9 curves are plotted in both panels (likely $s \in \{-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2\}$).
* **Scientific Claim:** Shows 1D IDBM is uniformly well-conditioned across 4 orders of magnitude in $\sigma$, whereas IPF blows up / stalls as $\sigma \to 0$.

### IDBM Figure 4: Multivariate Gaussian KL Convergence ($d = 5$ and $d = 10$) (`figure/gaussian_rot_dbm_ipf_d{5,10}.pdf`)
* **PDF Location:** Section 6.1, p. 26 (`main.tex` L1002–1008, `\label{fig:normal_dbm_ipf_sigma_nd}`).
* **Axes / Panels:** Left = $d=5$ ($\sigma = 0.2$, Y-axis `10^-1` to `10^2`); Right = $d=10$ ($\sigma = 1$, Y-axis `10^-4` to `10^0`+). X-axis $i \in \{1..5\}$. Solid lines = mean across 20 random scenarios ($\mu_0, \mu_1 \sim U[-1,1]^d$, $\Sigma_0, \Sigma_1 \sim \text{Wishart}(d, 0.2I)$); shaded bands = min–max range across the 20 scenarios. Orange diamonds = IPF $F^{(i)}_{0,1}$; blue stars = IDBM $M^{(i)}_{0,1}$.
* **Text & Caption Claims:** Unlike $d=1$, for $d>1$ IDBM convergence slows as $\sigma \to 0$ (matching Rectified Flow's non-OT behavior in $d>1$), yet IDBM strictly outperforms IPF in all 20 scenarios for both $d=5$ and $d=10$.
* **Plot-Read Observations:**
  * Left ($d=5, \sigma=0.2$): IPF mean drops gently from `~25` ($i=1$) to `~11` ($i=5$), band spanning `[~5, ~90]`; IDBM mean drops from `~0.65` ($i=1$) to `~0.16` ($i=5$), band spanning `[~0.12, ~2.2]`. The min–max bands never even overlap!
  * Right ($d=10, \sigma=1$): IPF mean drops from `~1.3` ($i=1$) to `~0.025` ($i=5$); IDBM mean drops from `~0.08` ($i=1$) to `~1.3 × 10^-4` ($i=5$) — ~200× lower KL at $i=5$, again with completely disjoint bands.
* **Scientific Claim:** Confirms IDBM's faster convergence over IPF extends to multivariate non-isotropic Gaussian transports solved via matrix ODE numerical integration.

### IDBM Figure 5: 1D Mixture Transports — True Drift, Estimated Drift & Terminal Density (`figure/mixture_{dbm,ipf}_{drift,net,terminal}.pdf`)
* **PDF Location:** Section 6.2, p. 27 (`main.tex` L1029–1042, `\label{fig:mixture_drifts}`).
* **Axes / Layout (2 rows × 3 cols):** Top row = 1st iteration IDBM ($M^{(1)}$); Bottom row = 1st iteration IPF ($F^{(1)}$). Left = analytical true drift surface $\mu(x, t)$ over $x \in [-5, 5], t \in [0, 1]$ with gray marginal density level-set contours; Center = 3-layer 512-unit ReLU NN approximation $\alpha(x, t)$; Right = terminal density KDE over $x_1 \in [-5, 5]$ (10M Euler samples at $\Delta t = 10^{-4}$). Task: $\Upsilon = \mathcal{N}(0, 2^2) \to \Gamma = \frac{1}{3}(\mathcal{N}(-3, 0.2^2) + \mathcal{N}(0.5, 0.2^2) + \mathcal{N}(3, 0.2^2))$, $\sigma = 0.2$.
* **Text & Caption Claims:** IPF suffers severe simulation-inference mismatch: $r_t$ concentrates narrowly around the three modes $\{-3, 0.5, 3\}$, so $\alpha_{F^{(1)}}$ fails between modes and yields a distorted terminal density $\widehat{F}^{(1)}_1$ (different even from exact $F^{(1)}_1$, which itself does not match $\Gamma$). By contrast, IDBM's true drift $\mu_{M^{(1)}}$ is smoother, $\pi^{(1)}_t = m^{(1)}_t$ covers the exact simulation support, and $\widehat{M}^{(1)}_1$ overlays $\Gamma$ closely.
* **Plot-Read Observations:**
  * Bottom row (IPF): True $\mu_{F^{(1)}}$ shows steep cliff-like step walls separating the three narrow contour channels of $r_t$; NN $\alpha_{F^{(1)}}$ smears and mis-extrapolates the cliff regions; bottom-right terminal density shows true $\Gamma$ (blue, 3 sharp equal spikes at `-3, 0.5, 3`), exact $F^{(1)}_1$ (green, broad central lump at `0.5` + small shoulders at `-2.5, 2.8`), and NN-simulated $\widehat{F}^{(1)}_1$ (orange, flat plateau across `[-3, 3]` with flattened center bump — completely failing both $\Gamma$ and exact $F^{(1)}_1$!).
  * Top row (IDBM): $\mu_{M^{(1)}}$ is smooth across the broad fan of $\pi^{(1)}_t$ contours; $\alpha_{M^{(1)}}$ reproduces it accurately on the contour support; top-right terminal density $\widehat{M}^{(1)}_1$ (orange) tracks all three sharp modes of $\Gamma$ (blue) almost identically, with only a slight ~5% peak overshoot on the middle spike at `x_1 = 0.5`.
* **Scientific Claim:** Directly demonstrates the simulation-inference distribution mismatch failure mode of DIPF at small $\sigma = 0.2$ and its resolution by IDBM.

### IDBM Figure 6: 1D Mixture Joint Couplings ($S^*_{0,1}$, $\widehat{M}^{(1)}_{0,1}$, $\widehat{F}^{(1)}_{0,1}$) (`figure/mixture_{sb,dbm,ipf}_joint.pdf`)
* **PDF Location:** Section 6.2, p. 28 (`main.tex` L1085–1093, `\label{fig:mixture_joint}`).
* **Axes / Panels:** 3 side-by-side 2D heatmaps ($x_0 \in [-5, 5]$ vs. $x_1 \in [-5, 5]$): Left = $S^*_{0,1}$ (POT Sinkhorn on 5,000 bins); Center = $\widehat{M}^{(1)}_{0,1}$ (IDBM iter 1); Right = $\widehat{F}^{(1)}_{0,1}$ (IPF iter 1).
* **Text & Caption Claims:** Caption says center = IDBM, right = IPF. **PROSE-VS-CAPTION SWAP ANOMALY:** Prose (`main.tex` L1098) erroneously writes *"$\widehat{F}^{(1)}_{0,1}$ (center) and $\widehat{M}^{(1)}_{0,1}$ (right)"*, reversing the two panels!
* **Plot-Read Observations:**
  * Left ($S^*_{0,1}$): Crisp 3-step horizontal staircase at $x_1 \approx -3, 0.5, 3$ with sharp transitions near $x_0 \approx -1.1$ and $x_0 \approx 1.2$.
  * Center ($\widehat{M}^{(1)}_{0,1}$, label printed inside top-right corner of plot!): Nearly identical 3-step horizontal staircase at $x_1 \approx -3, 0.5, 3$ with slightly softer transition corners — confirms the caption is correct and prose L1098 is swapped.
  * Right ($\widehat{F}^{(1)}_{0,1}$, label printed inside top-right corner): Smeared diagonal ribbon $x_1 \approx x_0$ with almost no concentration onto the three target modes.
* **Scientific Claim:** Even a single IDBM iteration closely recovers the static EOT coupling structure, whereas 1-step DIPF produces near-identity smeared transport.

### IDBM Figure 7: CIFAR-10 Test FID vs. SGD Steps — SGM vs. BDBM (`figure/cifar-10-fid.pdf`)
* **PDF Location:** Section 6.3, p. 30 (`main.tex` L1177–1181, `\label{fig:generative_fid}`).
* **Axes / Curves:** X-axis: `s (SGD steps × 100,000)` from `0.5` to `13` (`50k` to `1,300k` at `50k` intervals, 26 checkpoints); Y-axis: `FID(·, D^test_{CIFAR-10})` on log-scale (`~12` to `~150`, labeled ticks `20, 50, 100`). Orange diamonds = `SGM` (Song et al. VE-SDE NCSN++ smaller, $\sigma_{\max}=50$); blue stars = `BDBM` (1-iter backward DBM, $\sigma_{\max}=1$).
* **Text & Caption Claims:** Caption & p. 30 prose state Euler sampling with `Δt = 10^-3`, 5,000 generated samples vs. CIFAR-10 test set; BDBM trains much faster and attains better FID than SGM across all 1.3M steps.
* **Plot-Read Observations:**
  * `SGM` starts `>130` at `50k–100k`, drops sharply between `150k` (`~115`) and `250k` (`~24`), then declines gradually to `~18–19` at `1,200k–1,300k`.
  * `BDBM` starts at `~18` already at `50k`, drops to its minimum **`~14.0`** at **`250k–300k`** (`s = 2.5–3`), then drifts slightly upward to `~15.5` by `1,300k` (supporting §7's overfitting remark).
  * **CRITICAL ANOMALY (`Δt = 10^-3` vs `Δt = 1/100` MISMATCH):** Visually, at the selected checkpoints (`250k` BDBM, `1,200k` SGM), Figure 7 reads **`~14.0`** for BDBM and **`~18.3`** for SGM — matching p. 31 prose's **`Δt = 1/100`** numbers (`14.0` and `18.3`) rather than p. 31's **`Δt = 1/1000`** numbers (`12.1` and `12.0`)! Thus Figure 7 was almost certainly plotted at **`Δt = 10^-2` (`100` steps)** despite both caption and p. 30 prose printing `Δt = 10^-3` (and similarly p. 30 mentions `Δt = 10^-4` taking 1 day).
* **Scientific Claim:** Shows 1-iteration BDBM converges ~5× faster in SGD steps and achieves substantially lower coarse-step Euler FID than VE-SDE SGM using only a loss-function change.

### IDBM Figure 8: CIFAR-10 Qualitative Sample Grid Across Discretization Intervals (`figure/cifar-10.pdf`)
* **PDF Location:** Section 6.3, p. 31 (`main.tex` L1192–1196, `\label{fig:generative_grid}`).
* **Layout:** 2 rows (`BDBM` top, `SGM` bottom) × 4 blocks of 4×4 image grids: `Δt = 1/25`, `Δt = 1/100`, `Δt = 1/1000`, and `D^{train}_{CIFAR-10}` (first 16 training images repeated in both rows).
* **Text & Caption Claims:** Prose reports test FID `(BDBM vs SGM)` at `Δt = 1/25, 1/100, 1/1000` as `93.7 vs 420.3`, `14.0 vs 18.3`, and `12.1 vs 12.0`.
* **Plot-Read Observations:** At `Δt = 1/25`, `SGM` outputs pure RGB static noise (`FID 420.3`) whereas `BDBM` produces recognizable (though grainy/colored) natural scene/animal silhouettes (`FID 93.7`). At `Δt = 1/100`, `BDBM` images are noticeably cleaner than `SGM` (which shows speckling/oversaturation). At `Δt = 1/1000`, both produce crisp, visually comparable CIFAR-10 objects (`12.1` vs `12.0`).
* **Scientific Claim:** Visually corroborates BDBM's superior robustness under large Euler step sizes (`NFE = 25, 100`).

### IDBM Figure 9: MNIST $\leftrightarrow$ EMNIST Test FID vs. SGD Steps — IDBM vs. DIPF vs. BDBM (`figure/idbm-transfer-{bwd,fwd}.pdf`)
* **PDF Location:** Section 6.4, p. 32 (`main.tex` L1223–1229, `\label{fig:tansfer_bwd_fwd}`).
* **Axes / Panels:** Left = backward (`D^test_EMNIST → D^test_MNIST`); Right = forward (`D^test_MNIST → D^test_EMNIST`). X-axis: `s (SGD steps × 1,000)` from `0` to `300` (60 iters × 5k steps); Y-axis: test FID linear-scale `[0, 60]` (truncated at 60). Curves: `DIPF` $\sigma \in \{0.2, 0.5, 1.0\}$ (light→dark blue diamonds), `IDBM` $\sigma \in \{0.2, 0.5, 1.0\}$ (yellow→orange→brown stars), and `BDBM σ = 1.0` (gray diamonds, left panel only).
* **Text & Caption Claims:** IDBM achieves much lower FID and faster convergence than DIPF across all $\sigma$; DIPF fails to make significant progress for $\sigma = 0.5, 0.2$ (staying near domain-distance FID ~30); IDBM degrades at lowest $\sigma = 0.2$.
* **Plot-Read Observations (CRITICAL TABLE-2 CONTRADICTION PROOF):**
  * **Left panel (backward, `EMNIST → MNIST`) at `s = 300k`:**
    * `DIPF σ = 0.2` (light blue): flat at **`~27.6`**
    * `DIPF σ = 0.5` (medium blue): slowly declines to **`~22.8`**
    * `DIPF σ = 1.0` (dark blue): drops steadily from `>60` to **`~11.7`**
    * `IDBM σ = 0.2` (yellow): plateaus near **`~8.2`**
    * `IDBM σ = 0.5` (orange): reaches best **`~4.9`**
    * `IDBM σ = 1.0` (brown): reaches **`~5.2`**
    * `BDBM σ = 1.0` (gray): overlaps brown closely, reaches **`~5.3`**
  * **Right panel (forward, `MNIST → EMNIST`) at `s = 300k`:**
    * `DIPF σ = 0.2` (light blue): flat at **`~29.2`**
    * `DIPF σ = 0.5` (medium blue): declines slowly to **`~23.4`**
    * `DIPF σ = 1.0` (dark blue): drops steadily to **`~9.8`**
    * `IDBM σ = 0.2` (yellow): plateaus near **`~10.9`**
    * `IDBM σ = 0.5` (orange): reaches best **`~6.1`**
    * `IDBM σ = 1.0` (brown): reaches **`~6.8`**
  * **SMOKING-GUN ANOMALY vs. TABLE 2 (p. 33):** Every single terminal FID value in Figure 9 proves **beyond doubt** that **Table 2's printed column headers `1.0 | 0.5 | 0.2` are REVERSED relative to the FID values (`0.2 | 0.5 | 1.0`) for BOTH IDBM and DIPF**! (In Table 2, `10.9/8.2` and `29.2/27.6` sit under header `1.0`, while `6.8/5.2` and `9.8/11.7` sit under header `0.2`, directly contradicting both Figure 9's legend and §6.4 prose!)
* **Scientific Claim:** Demonstrates IDBM's superior convergence and low-$\sigma$ stability over DIPF on high-dimensional ($d=784$) image-to-image domain transfer, while revealing that 1-step BDBM ($\sigma=1$) already approaches full 60-iter IDBM FID.

### IDBM Figures 10, 11, 12: MNIST $\leftrightarrow$ EMNIST Qualitative Trajectories $X_t$ & Terminal Estimators $E_t$ (`figure/{idbm-grid-bwd,idbm-grid-fwd,dipf-grid}.pdf`)
* **PDF Locations:** Appendix D, pp. 42, 43, 44 (`main.tex` L1559–1575).
* **Layout:** 5 time snapshots uniformly spaced on $[0, 1]$ ($[0, 1-\Delta t]$ for $E_t$) of 5×5 test-set character grids (`EMNIST` fixed for Fig. 10 & Fig. 12 bottom; `MNIST` fixed for Fig. 11 & Fig. 12 top).
* **Plot-Read Observations:**
  * **Fig. 10 (IDBM & BDBM backward):** For all three IDBM $\sigma \in \{1.0, 0.5, 0.2\}$, clean EMNIST letters morph cleanly into sharp MNIST digits (with visibly less intermediate noise as $\sigma$ shrinks). Crucially, for IDBM $\sigma = 0.2$, $E_t$ at $t=0$ is already a sharp final digit (`3, 4, 9, 7, 3...`), illustrating why small $\sigma$ forces near-deterministic one-step prediction (and why $\sigma=0$ RF failed). By contrast, `BDBM σ = 1.0` starts with blurry average digits at $E_0$ (independent coupling!) before sharpening by $t=0.25$, producing digits with less visual stroke resemblance to the source letters (e.g., `C`→`0` instead of `7/3`).
  * **Fig. 11 (IDBM forward):** Symmetric behavior from MNIST digits (`7 3 3 9 7...`) to clean EMNIST letters (`C b d e B...` at $\sigma=1.0$; `d b e e d...` at $\sigma=0.2$), again showing immediate crisp $E_0$ prediction at $\sigma=0.2$.
  * **Fig. 12 (DIPF forward & backward):** **Independently confirms our Table 2 column-reversal discovery!** Only **`DIPF σ = 1.0`** transforms domains (digits → letters top row; letters → digits row 4), whereas **`DIPF σ = 0.5`** and **`DIPF σ = 0.2`** leave inputs virtually unchanged (digits stay `7 3 3 9 7`; letters stay `C d a d b`), matching `FID ≈ 23–29`!
* **Scientific Claim:** Qualitatively illustrates noise-level control over path stochasticity, coupling alignment (IDBM vs. BDBM), and DIPF's total stagnation for $\sigma \le 0.5$.

---
---

# Part B — DSBM (`arXiv:2303.16852v3`, NeurIPS 2023 Vol. 36)

## Summary Table of All 22 Compiled Figures (78 Unique Image Assets + 1 TikZ + 1 PGFPlots) + 6 Uncompiled Assets

| Compiled Figure | PDF Page | LaTeX Location & Label | Asset(s) under `37b_dsbm/src/` | Type | Status |
| :---: | :---: | :--- | :--- | :--- | :---: |
| **Figure 1** | p. 2 | §1, `main.tex` L172–188 (`fig:venn_diagram`) | Inline TikZ diagram *(paired with Table 1)* | Conceptual Venn diagram (`DSBM ⊃ BM ⊃ DDM, FM`) | Compiled |
| **Figure 2** | p. 8 | §6, `main.tex` L816–820 (`fig:2d_sigma_paths`) | `Figs/2d_sigma/transport.png` *(paired with Table 2)* | Empirical 2D `3gaussians` probability flow ODE trajectories vs $\sigma$ | Compiled |
| **Figure 3** | p. 9 | §6, `main.tex` L848–857 (`fig:gaussian_ipf_convergence`) | `Figs/Gaussian/dim50_a0.1_mlp_large_10_10000_{mean,var,cov}_tueplots_nomarker.pdf` (3 PDFs) | Empirical $d=50$ Gaussian Mean, Variance, Covariance convergence (iters `0..20`) | Compiled |
| **Figure 4** | p. 9 | §6, `main.tex` L886–903 (`fig:mnist_backward_samples`) | `Figs/MNIST_EMNIST/{CFM/OTCFM250000b,DSB/DSB20b,DSBM/DSBM50b}.png` (3 PNGs) | Qualitative EMNIST$\to$MNIST sample grids (`OT-CFM`, `DSB`, `DSBM-IPF`) | Compiled |
| **Figure 5** | p. 9 | §6, `main.tex` L905–910 (`fig:mnist_fid`) | `Figs/MNIST_EMNIST/mnist_emnist_fid_tueplots_new.pdf` | Empirical EMNIST$\to$MNIST FID vs training steps (`0..250k`, 7 methods) | Compiled |
| **Figure 6** | p. 10 | §6, `main.tex` L938–949 (`fig:visual_sigma`) | `img_celeba/{init,sigma_0.01,sigma_0.1,sigma_1,sigma_10}.png` (5 PNGs) | Qualitative CelebA $64\times 64$ transfers for $\sigma^2 \in \{0.01, 0.1, 1, 10\}$ | Compiled |
| **Figure 7** | p. 10 | §6, `main.tex` L951–969 (`fig:fid_sigma`) | Inline PGFPlots reading `fid.csv` & `lpip.csv` | Empirical CelebA $64\times 64$ FID (blue) & LPIPS (red) vs $\sigma^2$ | Compiled |
| **Figure 8** | p. 10 | §6, `main.tex` L971–979 (`fig:sigma_dim`) | `img_celeba/{sigma_1_dim_study,generated_128_female_dim_study_downscale,init_128_male_dim_study_downscale}.pdf` (3 PDFs) | Qualitative CelebA resolution effect ($\sigma=1$, $64\times 64$ vs $128\times 128$) | Compiled |
| **Figure 9** | p. 10 | §6, `main.tex` L990–1003 (`fig:afhq_transfer`) | `Figs/AFHQ/{cat_,_wild,wild_,_cat}.jpg` (4 JPGs) | Qualitative AFHQ $512\times 512$ `cat`$\leftrightarrow$`wild` transfer | Compiled |
| **Figure 10** | p. 10 | §6, `main.tex` L1005–1017 (`fig:downscaler_vis`) | `Figs/Downscaler/k=2/dsbm-ipf/clip_im_grid_{start,15,last,data_x}.png` (4 PNGs) | Qualitative Fluid Flows downscaling ($64\times 64 \to 512\times 512$, `DSBM-IPF`) | Compiled |
| **Figure 11** | p. 10 | §6, `main.tex` L1019–1024 (`fig:downscaler_l2`) | `Figs/Downscaler/downscaler_l2_tueplots.pdf` | Empirical Fluid Flows $\ell_2$ boxplots (Supersaturation & Vorticity, $k \in \{2,4,8,16\}$) | Compiled |
| **Figure 12** | p. 29 | App. D, `main.tex` L2176–2184 (`fig:analytic_convergence_appendix`) | `Figs/analytic/analytic_{0.1_0,1_0,1_1,5_1}.pdf` (4 PDFs) | Empirical 1D Gaussian analytic IMF cobweb convergence plots | Compiled |
| **Figure 13** | p. 36 | App. I.3, `main.tex` L2527–2566 (`fig:mnist_backward_samples_comparison`) | 10 PNGs under `Figs/MNIST_EMNIST/{CFM,RF,DSB,DSBM}/` | Qualitative EMNIST$\to$MNIST comparison across methods & outer iters | Compiled |
| **Figure 14** | p. 37 | App. I.3, `main.tex` L2569–2627 (`fig:mnist_backward_trajectory`) | 12 PNGs under `Figs/MNIST_EMNIST/{BM,DSBM,DSBM-IMF}/b/` + 3 embedded tables | Qualitative EMNIST$\to$MNIST trajectories ($t=0, 1/3, 2/3, 1$) + FID & MSD | Compiled |
| **Figure 15** | p. 37 | App. I.3, `main.tex` L2628–2684 (`fig:mnist_forward_trajectory`) | 12 PNGs under `Figs/MNIST_EMNIST/{BM,DSBM,DSBM-IMF}/f/` + 3 embedded tables | Qualitative MNIST$\to$EMNIST trajectories ($t=0, 1/3, 2/3, 1$) + FID & MSD | Compiled |
| **Figure 16** | p. 38 | App. I.4, `main.tex` L2686–2695 (`fig:celeba_128`) | `img_celeba/{init,generated}_128_{male,female}.png` (4 PNGs) | Qualitative CelebA $128\times 128$ `male/old`$\leftrightarrow$`female/young` transfer | Compiled |
| **Figure 17** | p. 39 | App. I.6, `main.tex` L2769–2774 (`fig:fid_nfe_cifar10_appendix`) | `Figs/CIFAR10/cifar10_fid_extended.pdf` *(paired with Table 5)* | Empirical CIFAR-10 FID vs NFE (`1..1000`, log-log, 5 methods) | Compiled |
| **Figure 18** | p. 39 | App. I.6, `main.tex` L2776–2781 (`fig:fid_nfe_cifar10_high_appendix`) | `Figs/CIFAR10/cifar10_fid_high.pdf` | Empirical CIFAR-10 zoomed FID vs NFE (`100..1000`) | Compiled |
| **Figure 19** | p. 39 | App. I.7, `main.tex` L2798–2821 (`fig:downscaler_vis_others`) | 9 PNGs under `Figs/Downscaler/k=2/{dsbm-ipf,diffusion-fb,bm,dsbm-imf}/` | Qualitative Fluid Flows comparison ($k=2$: `Diffusion-fb`, `BM`, `DSBM-IPF`, `DSBM-IMF`) | Compiled |
| **Figure 20** | p. 40 | App. I.7, `main.tex` L2823–2829 (`fig:downscaler_pixel_kde_appendix`) | `Figs/Downscaler/kdes_ch{1,2}.pdf` (2 PDFs) | Empirical Fluid Flows pixel-value KDEs (log density, $k \in \{2,4,8,16\}$) | Compiled |
| **Figure 21** | p. 40 | App. I.7, `main.tex` L2831–2836 (`fig:downscaler_spectra_appendix`) | `Figs/Downscaler/spectra_ch{1,2}.pdf` (2 PDFs) | Empirical Fluid Flows spectral density estimates (log-log, $k \in \{2,4,8,16\}$) | Compiled |
| **Figure 22** | p. 40 | App. I.7, `main.tex` L2838–2843 (`fig:downscaler_mean_kde_appendix`) | `Figs/Downscaler/mean_kdes_ch1.pdf` | Empirical Fluid Flows spatial-mean KDEs of supersaturation (99% bootstrap CI) | Compiled |
| *(Unused)* | — | *(none)* | 6 uncompiled files: `Figs/CIFAR10/cifar10_fid.pdf`, `Figs/Downscaler/k=2/{bm,dsbm-imf}/clip_im_grid_{data_x,start}.png`, `Figs/Downscaler/k=2/diffusion-fb/clip_source_samples_2.0_1.png` | Uncompiled earlier CIFAR-10 plot & redundant Downscaler source/target grids | **Not compiled** |

---

## Detailed Per-Figure Extraction — DSBM

### DSBM Figure 1: Relationship Between DSBM and Existing Methods (Inline TikZ)
* **PDF Location:** Section 1, p. 2 (`main.tex` L172–188, `\label{fig:venn_diagram}`).
* **Plot-Read Observations:** Nested rounded-box/ellipse Venn diagram: outer olive box `DSBM` encloses purple ellipse `Bridge Matching`, which in turn encloses two overlapping sub-ellipses `Denoising Diffusion` (blue) and `Flow Matching` (red).
* **Scientific Claim:** Visually positions DSBM as a unifying framework subsuming Bridge Matching, DDMs, and Flow Matching as 1-iteration / $\sigma \to 0$ special cases.

### DSBM Figure 2: 2D `3gaussians` Probability Flow ODE vs. $\sigma$ (`Figs/2d_sigma/transport.png`)
* **PDF Location:** Section 6, p. 8 (`main.tex` L816–820, `\label{fig:2d_sigma_paths}`).
* **Layout & Axes:** 5 panels for $\sigma \in \{0.0, 0.1, 0.3, 1.0, 3.0\}$; unlabeled 2D plane showing 3 teal/green source Gaussian clusters (upper-left, upper-right, bottom) transported to 3 yellow/orange target Gaussian clusters (top, lower-left, lower-right) alternating on a hexagonal ring, with dotted gray probability-flow ODE paths.
* **Text & Caption Claims:** Visualizes trade-off between straightness and sample accuracy; $\sigma = 0$ shows artifacts on yellow target samples, while large $\sigma$ yields curved paths (quantified in Appendix Table 4).
* **Plot-Read Observations:**
  * $\sigma = 0.0$ (RF): Yellow generated clusters split along sharp crease lines with visible gaps and scattered yellow points along the edges (`W2 = 0.646`).
  * $\sigma = 0.1, 0.3$: Paths remain nearly straight; yellow modes fill cleanly with mild residual triangular distortion (`W2 = 0.724, 0.546`).
  * $\sigma = 1.0$: Outward-bowed smooth curves landing cleanly inside circular yellow clusters (`W2 = 0.439`, best in Table 4).
  * $\sigma = 3.0$: Wild looping paths bowing far outside and across the interior with scattered outlier points (`W2 = 0.543`).
* **Scientific Claim:** Illustrates an optimal intermediate diffusion scale $\sigma > 0$ balancing marginal smoothing against trajectory curvature.

### DSBM Figure 3: High-Dimensional Gaussian Convergence ($d = 50$) (`Figs/Gaussian/dim50_a0.1_mlp_large_10_10000_{mean,var,cov}_tueplots_nomarker.pdf`)
* **PDF Location:** Section 6, p. 9 (`main.tex` L848–857, `\label{fig:gaussian_ipf_convergence}`).
* **Axes / Panels:** 3 side-by-side panels over `Iteration` `0..20`: `Mean` (`[-0.12, 0.02]`), `Variance` (`[0.85, 1.12]`), `Covariance` (`[0.50, 0.68]`). Methods: `DSB` (blue), `IMF-b` (orange, backward-only IMF), `DSBM-IPF` (green), `DSBM-IMF` (red), `RF` (gray; omitted from Covariance panel as non-SB), plus horizontal dashed black ground-truth reference lines.
* **Text & Caption Claims:** All methods approach true mean, but `RF` and `IMF-b` fail on variance and `DSB`/`IMF-b` drift on SB covariance, whereas `DSBM-IPF` and `DSBM-IMF` converge accurately.
* **Plot-Read Observations:**
  * `Mean`: Dashed truth at **`-0.10`**; `DSB`, `DSBM-IPF`, `DSBM-IMF`, and `IMF-b` converge within 2–5 iterations to `-0.10`, while `RF` overshoots slightly (`~-0.085` to `-0.095`).
  * `Variance`: Dashed truth at **`1.0`**. `DSB`, `DSBM-IPF`, `DSBM-IMF` stay flat right on `1.00`; **`IMF-b`** diverges steadily upward past `1.12` (clipped at top by iter 6!); **`RF`** sags monotonically downward to `~0.85` (confirming one-directional bias accumulation!).
  * `Covariance`: Dashed analytical SB truth at **`~0.618`** (`(sqrt(5)-1)/2`). `DSBM-IPF` (green) and `DSBM-IMF` (red) lock tightly onto `~0.618` by iter 2–3 and remain stable through iter 20. `DSB` (blue) peaks near `0.62` at iter 2 then drifts steadily downward to `~0.57` by iter 20 (prior forgetting!); `IMF-b` (orange) overshoots to `~0.67` by iter 5 and exits the top axis.
* **Scientific Claim:** Empirically validates bidirectional IMF alternation (`DSBM-IMF` / `DSBM-IPF`) against one-directional `IMF-b`/`RF` variance drift and `DSB` prior forgetting in $d=50$.

### DSBM Figures 4, 5, 13, 14, 15: MNIST $\leftrightarrow$ EMNIST Domain Transfer
* **PDF Locations:** Main text Fig. 4 & Fig. 5 (p. 9, `main.tex` L886–912); Appendix I.3 Fig. 13 (p. 36, L2527–2566), Fig. 14 & Fig. 15 (p. 37, L2569–2684).
* **Axes / Curves (Fig. 5):** X-axis `Training step (×1000)` from `0` to `250`; Y-axis `FID` on log-scale (`10, 20, 50, 100, 200`). Solid curves: `DSB` (blue), `DSBM-IPF` (green), `DSBM-IMF` (red, starting at `100k` after BM pretraining); Dashed curves: `BM` (purple), `CFM` (brown), `OT-CFM` (pink), `RF` (gray, starting at `100k`).
* **Plot-Read Observations:**
  * **Fig. 5 (FID vs. steps):** `DSB` drops to a brief minimum `~28` near `75k`, then explodes past `200` by `150k–200k` (matching Fig. 13e `DSB @ 30` severe noise collapse). `RF` degrades from `~25` at `100k` up to `~45` by `250k`. `CFM` plateaus at `~30–35`, `OT-CFM` at `~20`, `BM` at `~17`. `DSBM-IPF` drops monotonically from `~80` to **`~15.3`** at `250k`; `DSBM-IMF` starts at `~17` (`100k`) and drops smoothly to **`~10.6`** at `250k` — matching the exact embedded tabular scores in **Fig. 14** (`BM: 17.14`, `DSBM-IPF: 15.27`, `DSBM-IMF: 10.59`).
  * **Figs. 4 & 13 (sample grids):** `OT-CFM`, `CFM`, and `RF @ 3` (`2RF.png` — note 1-indexed vs 0-indexed naming discrepancy!) produce blurry/malformed hybrid glyphs; `DSB @ 10` leaves letters un-transferred, `DSB @ 20` collapses heavily onto `0`s, `DSB @ 30` collapses into noisy smudges; `DSBM-IPF` sharpens progressively from `@ 10` through `@ 50`.
  * **Figs. 14 & 15 (trajectories + FID/MSD tables):** Across `t = 0, 1/3, 2/3, 1`, `DSBM-IPF` and `DSBM-IMF` preserve strong stroke/orientation alignment (`MSD = 0.354–0.375` vs `BM = 0.561–0.579`) while `DSBM-IMF` attains the best FID in both directions (`10.59` backward, `8.990` forward; extracted verbatim in `dsbm_table_fig14_15_mnist_transfer.csv`).
* **Scientific Claim:** Shows DSBM eliminates DSB's late-iteration collapse and outperforms BM/CFM/OT-CFM/RF in both visual fidelity (FID) and transport alignment (MSD).

### DSBM Figures 6, 7, 8, 16: CelebA $64\times 64$ & $128\times 128$ Transfer (`male/old` $\leftrightarrow$ `female/young`)
* **PDF Locations:** Main text Figs. 6, 7, 8 (p. 10, `main.tex` L935–981); Appendix I.4 Fig. 16 (p. 38, L2686–2695).
* **Plot-Read Observations:**
  * **Fig. 7 (`fid.csv`, `lpip.csv`):** Dual-axis log-X plot (`10^-2, 10^-1, 10^0, 10^1` — plus a **5th point at `x = 25`** beyond the `10^1` tick!). Blue `FID` drops from `67.728` (`0.01`) → `40.99` (`0.1`) → `37.018` (`1`) → minimum **`30.466`** (`10`), then rebounds up to `34.484` (`25`). Red `LPIPS` increases monotonically from `0.048` → `0.083` → `0.148` → `0.202` → `0.210`. **Notation Anomaly:** Fig. 6 & Fig. 7 captions label the swept parameter **`σ²`**, prose L926 writes **`σ`**, Fig. 8 writes **`σ = 1`**, CSV column is named `sigma`, and Fig. 6 omits the 5th value `25` plotted in Fig. 7.
  * **Fig. 6:** From left (`init`) to right (`σ² = 0.01..10`), faces transition from barely-edited male originals (at `0.01`) to realistic female faces with progressively looser pose/background fidelity (at `10`).
  * **Fig. 8 & Fig. 16:** At fixed $\sigma = 1$, $128\times 128$ outputs retain tighter background/identity similarity to originals than $64\times 64$, matching App. C.10's non-invariance claim; Fig. 16 shows 25 male$\to$female and 25 female$\to$male $128\times 128$ pairs with plausible facial edits and mild background smoothing.
* **Scientific Claim:** Quantifies the quality-vs-alignment ($\text{FID}$ vs $\text{LPIPS}$) trade-off controlled by $\sigma^2$ and illustrates resolution-dependent entropic regularization.

### DSBM Figure 9: AFHQ $512\times 512$ Transfer (`Figs/AFHQ/{cat_,_wild,wild_,_cat}.jpg`)
* **PDF Location:** Section 6, p. 10 (`main.tex` L990–1003, `\label{fig:afhq_transfer}`).
* **Plot-Read Observations:** 4-image grids (2×2 pairs) for `cat → wild` (left) and `wild → cat` (right) at $512\times 512$ ($\sigma^2 = 5$, 100 steps); pose, ear geometry, and lighting stay well-aligned across species, with no quantitative metric (FID/LPIPS) reported anywhere in the paper for AFHQ.
* **Scientific Claim:** Demonstrates qualitative scalability of DSBM to $512\times 512$ high-resolution image transfer.

### DSBM Figure 12: 1D Gaussian Analytic IMF Cobweb Convergence (`Figs/analytic/analytic_{0.1_0,1_0,1_1,5_1}.pdf`)
* **PDF Location:** Appendix D, p. 29 (`main.tex` L2176–2184, `\label{fig:analytic_convergence_appendix}`).
* **Axes / Panels:** 4 panels showing $c_{n+1}^2 = f(c_n^2)$ vs. $c_n^2 \in [0, 1]$ (blue curve), diagonal identity (orange), true SB fixed point $c_{\mathrm{SB}}^2$ (green dot), and dashed red cobweb iterates: (a) $\bar{\sigma}=0.1, c_0^2=0$; (b) $\bar{\sigma}=1, c_0^2=0$; (c) $\bar{\sigma}=1, c_0^2=1$; (d) $\bar{\sigma}=5, c_0^2=1$.
* **Plot-Read Observations:** Update map $f(c^2)$ is nearly flat (very small slope) across all four regimes, contracting directly onto the green fixed point $c_{\mathrm{SB}}^2$ (`~0.995`, `~0.618`, `~0.618`, `~0.04`) in 1–2 iterations.
* **Scientific Claim:** Visually confirms rapid geometric contraction of analytical 1D Gaussian IMF.

### DSBM Figures 17 & 18: CIFAR-10 Generative Modeling FID vs. NFE (`Figs/CIFAR10/cifar10_fid_{extended,high}.pdf`)
* **PDF Location:** Appendix I.6, p. 39 (`main.tex` L2769–2781, `\label{fig:fid_nfe_cifar10_appendix}`, `\label{fig:fid_nfe_cifar10_high_appendix}`).
* **Axes / Curves:** X-axis `NFE` (log-scale: Fig. 17 `[1, 1000]`, Fig. 18 zoomed `[100, 1000]`); Y-axis `FID` (50k generated vs 50k CIFAR-10 train set; log-scale in Fig. 17, linear `[~4.0, 6.0]` in Fig. 18). Curves: `BM` (purple), `CFM` (brown), `OT-CFM` (pink), `RF` (gray), `DSBM-IMF` (red; $\sigma^2 = 0.2$ per Table 5).
* **Plot-Read Observations:**
  * **Fig. 17 (`NFE = 1..1000`):** At `NFE = 1..20`, `DSBM-IMF` (red) and `RF` (gray) achieve drastically lower FID (`~25` at NFE=1, `~9–10` at NFE=10) than 1-step methods `BM`, `CFM`, `OT-CFM` (`>200` at NFE=1, `~30–60` at NFE=10).
  * **Fig. 18 (`NFE = 100..1000`, IMPORTANT FINDING):** At `NFE = 100`, `DSBM-IMF` (`~4.5`, Table 5 `4.511`) beats `OT-CFM` (`~4.9`), `CFM` (`~5.0`), `BM` (`~5.4`), and `RF` (`~6.0`). However, **`DSBM-IMF` reaches a minimum near `NFE ≈ 250–300` (`~4.35`) and then INCREASES (worsens) to `~4.6` at `NFE = 1000`**, while deterministic ODE methods **`OT-CFM` (`~4.1`) and `CFM` (`~4.2`) monotonically improve and BOTH beat `DSBM-IMF` at `NFE ≥ 500`**! (`BM` also dips near `NFE ≈ 300` then rises slightly.)
* **Scientific Claim:** Shows DSBM-IMF significantly boosts few-step CIFAR-10 sampling over BM/CFM/OT-CFM and outperforms RF across all NFEs, while revealing diminishing returns / non-monotonic SDE FID at high NFE (`>300`).

### DSBM Figures 10, 11, 19, 20, 21, 22: Unpaired Geophysical Fluid Flows Downscaling ($64\times 64 \to 512\times 512$)
* **PDF Locations:** Main text Figs. 10 & 11 (p. 10, `main.tex` L1005–1025); Appendix I.7 Fig. 19 (p. 39, L2798–2821), Figs. 20–22 (p. 40, L2823–2846).
* **Plot-Read Observations:**
  * **OMITTED WAVENUMBER CLASS (`k = 1`):** Appendix I.7 prose L2786 states $k_x = k_y \in \{1, 2, 4, 8, 16\}$ (5 classes), yet **every single plot (Figs. 11, 20, 21, 22) displays ONLY 4 wavenumber classes `{2, 4, 8, 16}`** (`k = 1` is absent everywhere!).
  * **Fig. 11 (`downscaler_l2_tueplots.pdf`):** Boxplots of $\ell_2$ distance between low-res source and reconstructed high-res fields across $k \in \{2, 4, 8, 16\}$ for `Random` (blue), `Diffusion-fb` (orange), `DSBM-IPF` (green), `DSBM-IMF` (red). On both `Supersaturation` (`[0, 1.2]`) and `Vorticity` (`[0, 0.8]`), `DSBM-IPF` achieves the lowest medians (`~0.08–0.12` supersat, `~0.03–0.05` vorticity), closely followed by `DSBM-IMF` (`~0.10–0.15`, `~0.05–0.07`), both far lower than `Diffusion-fb` (`~0.20–0.28`, `~0.10–0.20`) and `Random` (`~0.40–0.55`, `~0.25–0.65`).
  * **Figs. 10 & 19 (visual reconstructions at `k = 2`):** `DSBM-IPF` and `DSBM-IMF` add fine-scale filaments while preserving large-scale vortex locations from the $64\times 64$ source, whereas `Diffusion-fb` and `BM` alter macro-vortex structure.
  * **Fig. 20 (Pixel KDEs, log density) & Fig. 21 (Power Spectra, log-log):** On `Vorticity`, all methods match `True high-res` closely. On `Supersaturation`, `DSBM-IMF` (red) closely tracks `True high-res` (solid black) including left tails and the spectral modulation spike at `k = 4, 8, 16`, whereas `DSBM-IPF` (green) shifts slightly rightward in density and overestimates low-wavenumber spectral energy.
  * **Fig. 22 (Spatial-mean KDEs of Supersaturation, 99% bootstrap CI):** `True high-res` (gray) is sharply peaked at `~-6.3` (density `~0.85–0.95`), `True low-res` (light blue) peaks at `~-2.3` (`~0.6`). **All three generative models (`Diffusion-fb`, `DSBM-IPF`, `DSBM-IMF`) produce heavily over-dispersed spatial-mean densities (peaks only `~0.40–0.45`, ~2× too wide!)**, revealing imperfect macro-mean calibration across all methods.
* **Scientific Claim:** Demonstrates DSBM-IMF outperforms `Diffusion-fb` (Bischoff & Deck, 2023) in conditional low-to-high-res consistency ($\ell_2$) while retaining better unconditional marginal/spectral statistics than `DSBM-IPF`.
