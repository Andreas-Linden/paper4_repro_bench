# Figures Inventory — Paper #39: CSBM (`arXiv:2502.01416v4`)

**Source:** Local arXiv `2502.01416.pdf` (25 pages, `v4`, 16 Aug 2025) and `src/images/` (54 PNG image files total).  
**Epistemic boundary:** All captions, text claims, visual inspections (`read_file` on rendered PDF pages and source PNGs), and pixel-calibrated plot-read values are extracted strictly from local paper files (`arxiv_meta.xml`, `2502.01416.pdf`, `src/main.tex`, and `src/images/**/*.png`). No external repository or web resource was consulted.

---

## Summary Table of All 13 Compiled Figures (Covering 54 Unique PNG Assets / 63 `\includegraphics` Calls; 0 Unused Assets)

| Compiled Figure | Source PNG File(s) (`src/images/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `convergence/{alpha,gauss_num_timesteps,unif_num_timesteps}_comparison.png` (3 files) | p. 7 | `fig:convergence` | **Empirical analytical D-IMF convergence curves** (log-scale KL vs iteration $l$, $S=50, D=1$) | Compiled |
| **Figure 2** | `toy/{input,target,csbm_gaus_0.02,csbm_gaus_0.05,csbm_unif_0.005,csbm_unif_0.01}.png` (6 files) | p. 8 | `fig:toy-images` | Qualitative 2D discrete Gaussian $\to$ Swiss-Roll trajectories (KL loss, $q^{\text{gauss}}$ vs $q^{\text{unif}}$) | Compiled |
| **Figure 3** | `cmnist/cmnist_pics_orig_vert.png` (reused 3×) + `cmnist/csbm_{2,4,10,25,50,100}.png` (7 unique files, 9 calls) | p. 8 | `fig:cmnist-images` | Qualitative Colored MNIST `"3" → "2"` ($q^{\text{gauss}}, \alpha=0.01$, varying $N$) | Compiled |
| **Figure 4** | `celeba/celeba_128_f_start_data_samples.png` (reused 2×) + `csbm_{0.005,0.01}.png` + `asbm_celeba_128_samples_eps_{1,10}.png` + `dsbm_celeba_128_samples_eps_{1,10}_imf_5.png` (7 unique files, 8 calls) | p. 9 | `fig:celeba_images` | Qualitative CelebA $128\times 128$ `male → female` comparison (CSBM vs ASBM vs DSBM; low & high stochasticity) | Compiled |
| **Figure 5** | `toy/{input_target,csbm_mse_gaus_0.02,csbm_mse_gaus_0.05,csbm_mse_unif_0.005,csbm_mse_unif_0.01}.png` (5 files) | p. 15 | `fig:mse-toy-images` | Qualitative 2D discrete Gaussian $\to$ Swiss-Roll trajectories with **MSE loss** (Eqs. 19–20) | Compiled |
| **Figure 6** | `cmnist/cmnist_pics_orig_vert{,_backward}.png` + `csbm_unif_{0.01,0.05}_25_{forward,backward}.png` (6 files; 1 reused from Fig. 3, 1 shared with Fig. 8) | p. 16 | `fig:unif-cmnist-images` | Qualitative Colored MNIST `"3" → "2"` and `"2" → "3"` ablation with **$q^{\text{unif}}$** ($N=25, \alpha \in \{0.01, 0.05\}$) | Compiled |
| **Figure 7** | `celeba/celeba_128_{f,b}_start_data_samples.png` + `vq_dsbm_{1.0,3.0}_{forward,backward}.png` (6 files; 2 start panels shared with Figs. 4 & 9) | p. 16 | `fig:vq_dsbm_celeba_images` | Qualitative DSBM in VQ-GAN continuous latent space (`male ↔ female`); **filenames say `3.0` while captions say `ε = 10`** | Compiled |
| **Figure 8** | `cmnist/cmnist_pics_orig_vert_backward.png` (reused 2×) + `cmnist/csbm_{2,4,10,25,50,100}_backward.png` (7 unique files, 8 calls) | p. 20 | `fig:cmnist-images_backward` | Qualitative Colored MNIST `"2" → "3"` backward translation ($q^{\text{gauss}}, \alpha=0.01$, varying $N$) | Compiled |
| **Figure 9** | `celeba/celeba_128_b_start_data_samples.png` (reused 2×) + `csbm_{0.005,0.01}_backward.png` + `asbm_b_celeba_128_samples_eps_{1,10}.png` + `dsbm_b_celeba_128_samples_eps_{1,10}.png` (7 unique files, 8 calls) | p. 21 | `fig:celeba_images_backward` | Qualitative CelebA $128\times 128$ `female → male` comparison (CSBM vs ASBM vs DSBM; no quantitative table reported for this direction) | Compiled |
| **Figure 10** | `celeba/csbm_traj_0.01.png` (1 file) | p. 22 | *(none)* | Qualitative CelebA `male → female` intermediate trajectories ($\alpha=0.01$; $t \in \{0, 10, 25, 50, 75, 90, 101\}$) | Compiled |
| **Figure 11** | `celeba/csbm_traj_0.005.png` (1 file) | p. 23 | *(none)* | Qualitative CelebA `male → female` intermediate trajectories ($\alpha=0.005$; $t \in \{0, 10, 25, 50, 75, 90, 101\}$) | Compiled |
| **Figure 12** | `celeba/csbm_traj_0.01_backward.png` (1 file) | p. 24 | *(none)* | Qualitative CelebA `female → male` intermediate trajectories ($\alpha=0.01$; $t \in \{0, 10, 25, 50, 75, 90, 101\}$) | Compiled |
| **Figure 13** | `celeba/csbm_traj_0.005_backward.png` (1 file) | p. 25 | *(none)* | Qualitative CelebA `female → male` intermediate trajectories ($\alpha=0.005$; $t \in \{0, 10, 25, 50, 75, 90, 101\}$) | Compiled |

*Note on LaTeX path inconsistency:* `main.tex` L19 sets `\graphicspath{{./images/}}`, yet 6 `\includegraphics` calls in Figures 4 and 7 prepend a redundant `images/` prefix (`images/celeba/dsbm_celeba_128_samples_eps_{1,10}_imf_5.png` and `images/celeba/vq_dsbm_{1.0,3.0}_{forward,backward}.png`), which still resolves from the top-level directory. Zero unused image files exist in `src/images/`.

---

## Figure 1: Analytical D-IMF Convergence on Discrete 1D Space (`convergence/{alpha,gauss_num_timesteps,unif_num_timesteps}_comparison.png`)

* **PDF Location:** Section 4.1, p. 7 (`main.tex` L432–452, `\label{fig:convergence}`).
* **Layout & Axes:** 3 vertically stacked semi-log line charts (`1580 × 579 px` each).
  * **X-axis:** `D-IMF iterations (l)` (`0` to `10`, ticks at `0, 2, 4, 6, 8, 10`).
  * **Y-axis:** `KL(q^l(x_0, x_1) || q*(x_0, x_1))` (log scale, major ticks at `10^-1, 10^-3, 10^-5, 10^-7, 10^-9`, plus horizontal black reference line `threshold = 1e-10`).
  * **Plotted Dataset & Models:** Synthetic 1D discrete problem ($D=1, S=50$), uniform initial marginal $p_0(x_0) = 1/S$, linear target marginal $p_1(x_1) = x_1 / \sum_{s=1}^S s$; exact analytical D-IMF compared against Sinkhorn ground-truth static SB $q^*$ (cost $= -\log \prod_{n=1}^{N+1} Q_n$).
    * **Panel (a):** `KL vs D-IMF iteration (S = 50, N = 10)` — 4 curves: `q^gauss: α = 0.05`, `q^gauss: α = 0.1`, `q^unif: α = 0.01`, `q^unif: α = 0.03`. *(Caption contains verbatim typo `"stochastisity"`.)*
    * **Panel (b):** `KL vs D-IMF iteration (S = 50, α = 0.05)` — 6 curves for `q^gauss`: `N ∈ {1, 2, 5, 10, 50, 100}`.
    * **Panel (c):** `KL vs D-IMF iteration (S = 50, α = 0.01)` — 6 curves for `q^unif`: `N ∈ {1, 2, 5, 10, 50, 100}`.
* **Caption & Text Claims:**
  * Caption (p. 7): Dependence of convergence of D-IMF procedure on discrete data under different $N$, $\alpha$ and $q^{\text{ref}}$.
  * Section 4.1 (p. 7): *"The resulting convergence curves, shown in Figure 1, indicate notably fast convergence of $\mathrm{KL}(q^l \| q^*)$."*
* **Plot-Read Observations (Direct `read_file` Inspection + Pixel-Calibrated Extraction from High-Res PNGs — NOT Tabulated in Paper):**
  * *Calibration accuracy:* Linear fit on the 5 horizontal log-gridlines (`10^-1..10^-9`) has max residual `0.0107` decades (`y_thresh` reads `1.05e-10`); linear fit on vertical gridlines (`0, 2, 4, 6`) has max residual `0.40 px` (`126.85 px/iter`).

### Panel 1(a): `KL(q^l(x_0, x_1) || q*(x_0, x_1))` vs. $\alpha$ and $q^{\text{ref}}$ ($S=50, N=10$)

| Reference & $\alpha$ | $l=0$ | $l=1$ | $l=2$ | $l=3$ | $l=4$ | $l=5$ | $l=6$ | Crosses `1e-10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q^unif: α = 0.03` | `3.45e-04` | `1.69e-08` | `<1e-10` | — | — | — | — | `l ≈ 1.52` |
| `q^gauss: α = 0.1` | `2.16e-03` | `3.09e-06` | `3.14e-09` | `<1e-10` | — | — | — | `l ≈ 2.45` |
| `q^gauss: α = 0.05` | `9.41e-03` | `5.83e-05` | `7.83e-08` | `1.94e-10` | `<1e-10` | — | — | `l ≈ 3.06` |
| `q^unif: α = 0.01` | `1.17e-02` | `1.93e-04` | `1.26e-05` | `9.64e-07` | `7.36e-08` | `5.98e-09` | `4.71e-10` | `l ≈ 6.48` |

### Panel 1(b): `KL(q^l(x_0, x_1) || q*(x_0, x_1))` vs. $N$ for $q^{\text{gauss}}$ ($S=50, \alpha=0.05$)

| $N$ | $l=0$ | $l=1$ | $l=2$ | $l=3$ | $l=5$ | $l=7$ | Crosses `1e-10` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `5.76e-03` | `7.64e-04` | `7.92e-05` | `6.84e-06` | `4.80e-08` | `3.16e-10` | `l ≈ 7.33` |
| `2` | `7.14e-03` | `4.98e-04` | `1.56e-05` | `3.73e-07` | `2.40e-10` | `<1e-10` | `l ≈ 5.14` |
| `5` | `~9e-03` *(occluded)* | `1.60e-04` | `6.68e-07` | `3.05e-09` | `<1e-10` | — | `l ≈ 3.61` |
| `10` | `9.41e-03` *(from 1a)* | `5.83e-05` | `7.83e-08` | `1.94e-10` | `<1e-10` | — | `l ≈ 3.06` |
| `50` | `~9e-03` *(occluded)* | `1.26e-05` | `7.41e-09` | `<1e-10` | — | — | `l ≈ 2.62` |
| `100` | `9.12e-03` | `9.58e-06` | `5.13e-09` | `<1e-10` | — | — | `l ≈ 2.56` |

### Panel 1(c): `KL(q^l(x_0, x_1) || q*(x_0, x_1))` vs. $N$ for $q^{\text{unif}}$ ($S=50, \alpha=0.01$)

| $N$ | $l=0$ | $l=1$ | $l=2$ | $l=4$ | $l=6$ | Crosses `1e-10` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `3.22e-03` | `6.20e-05` | `3.49e-06` | `1.50e-08` | `<1e-10` (`l=5: 1.01e-09`) | `l ≈ 5.75` |
| `2` | `6.92e-03` | `1.25e-04` | `7.97e-06` | `4.65e-08` | `2.88e-10` | `l ≈ 6.28` |
| `5` | `1.00e-02` | `1.60e-04` | `1.05e-05` | `6.32e-08` | `3.92e-10` | `l ≈ 6.42` |
| `10, 50, 100` *(visually overlapping)* | `1.13e-02 – 1.32e-02` | `1.70e-04 – 2.05e-04` | `1.15e-05 – 1.30e-05` | `7.36e-08 – 7.59e-08` | `4.71e-10` | `l ≈ 6.47` |

  * **Key Plot-Read Observations & Paper-Internal Tension:**
    1. **Opposite $N$-monotonicity between $q^{\text{gauss}}$ and $q^{\text{unif}}$:** For $q^{\text{gauss}}$ ($\alpha=0.05$), increasing $N$ accelerates convergence monotonically from `7.33` ($N=1$) down to `2.56` ($N=100$) iterations. In contrast, for $q^{\text{unif}}$ ($\alpha=0.01$), **$N=1$ converges fastest (`5.75` iterations)** while larger $N$ slows convergence slightly and saturates near `6.47` iterations for $N \ge 10$.
    2. **Non-constant initial KL at $l=0$ across $N$:** In both Panels (b) and (c), $\mathrm{KL}(q^0 \| q^*)$ increases with $N$ (`5.76e-03 → 9.12e-03` for $q^{\text{gauss}}$; `3.22e-03 → 1.32e-02` for $q^{\text{unif}}$) and then saturates as $N \to 100$, implying the target static SB $q^*$ varies with $N$ (and that per-step transition strength is likely normalized/scaled with $N$ differently from the unscaled fixed-$\alpha$ formulas in Eqs. 7–8; verify in Stage 2!).
    3. **Notation discrepancy:** Y-axis plots static endpoint KL $\mathrm{KL}(q^l(x_0, x_1) \| q^*(x_0, x_1))$, whereas Corollary 3.2 and Section 4.1 prose refer to full path-space KL $\mathrm{KL}(q^l \| q^*)$ and do not specify the initial coupling $q^0$ used for Figure 1.
* **Scientific Claim:** Empirically corroborates Corollary 3.2 that exact discrete-space D-IMF converges exponentially fast in KL (reaching $10^{-10}$ within 2–8 outer iterations even at $N=1$) across both $q^{\text{gauss}}$ and $q^{\text{unif}}$.

---

## Figure 2: 2D Discrete Gaussian $\to$ Swiss-Roll Translation — KL Loss (`toy/*.png`)

* **PDF Location:** Section 4.2, p. 8 (`main.tex` L457–495, `\label{fig:toy-images}`).
* **Layout & Axes:** 3 rows × 2 columns (6 square panels, unlabeled coordinate ticks over the $50 \times 50$ categorical grid):
  * `(a) x ~ p_0` (green dots, discretized 2D Gaussian, darker in center), `(b) x ~ p_1` (orange dots, discretized 2D Swiss Roll).
  * `(c) Low stochasticity, q^gauss, α = 0.02`, `(d) High stochasticity, q^gauss, α = 0.05`.
  * `(e) Low stochasticity, q^unif, α = 0.005`, `(f) High stochasticity, q^unif, α = 0.01`.
  * Legend in `(c)–(f)`: salmon dots = `Fitted distribution`, large bright-green circles = `Trajectory start (x ~ p_0)`, yellow circles = `Trajectory end (fitted)`, gray polylines = `Intermediate predictions`.
* **Caption & Text Claims:**
  * Caption (p. 8): SB between 2D Gaussian and Swiss-Roll distributions learned by CSBM with $q^{\text{unif}}$ and $q^{\text{gauss}}$ and varying $\alpha$ ($N=10$).
  * Section 4.2 (p. 7): Increasing $\alpha$ increases the number of jumps; $q^{\text{gauss}}$ jumps predominantly to neighboring categories whereas $q^{\text{unif}}$ jumps across all categories.
* **Plot-Read Observations (`read_file` on `page-08.png`, `toy/csbm_gaus_0.02.png`, `toy/csbm_unif_0.01.png`):**
  * 4 fixed starting points $x_0$ (top-left, top-right, center, bottom-right) each spawn **4 stochastic trajectories** (`16` endpoints total).
  * `(c) q^gauss α=0.02`: Smooth, short axis-aligned / diagonal local hops from each green start directly onto the nearest Swiss-Roll arm; fitted salmon cloud reproduces the clean Swiss-Roll spiral with almost zero off-manifold noise.
  * `(d) q^gauss α=0.05`: Much longer wandering local random-walk paths with wider endpoint dispersion across spiral arms; slightly noisier fitted support.
  * `(e) q^unif α=0.005`: Straight horizontal/vertical long-range jumps (reflecting coordinate-wise factorized $q^{\text{unif}}$ transitions where one coordinate jumps globally while the other stays fixed); clean Swiss-Roll support.
  * `(f) q^unif α=0.01`: Dense crisscrossing horizontal, vertical, and diagonal global jumps spanning the entire $50\times 50$ grid (even exiting the clipped frame edges on the zoomed PNG!), accompanied by noticeably more scattered off-spiral salmon dots filling the gap between spiral arms.
* **Scientific Claim:** Demonstrates that neural CSBM (Algorithm 1) learns discrete Schrödinger bridges whose trajectory geometry directly reflects the chosen Markov reference kernel ($q^{\text{gauss}}$ local vs. $q^{\text{unif}}$ global) and stochasticity level $\alpha$.

---

## Figure 3: Colored MNIST `"3" → "2"` Translation with $q^{\text{gauss}}$ (`cmnist/csbm_{2,4,10,25,50,100}.png`)

* **PDF Location:** Section 4.3, p. 8 (`main.tex` L509–562, `\label{fig:cmnist-images}`).
* **Layout & Axes:** 3 rows × 3 columns (no numeric axes). Each row shows the same 4 source `"3"` digits `(a)/(d)/(g) x ~ p_0` (green, yellow-orange, violet-blue, magenta) on the left, followed by two `4 × 4` grids (4 stochastic outputs per source digit) for $N \in \{2, 4\}$ (row 1), $N \in \{10, 25\}$ (row 2), and $N \in \{50, 100\}$ (row 3). Reference: $q^{\text{gauss}}, \alpha = 0.01$.
* **Caption & Text Claims:**
  * Caption (p. 8): Results of colored digits unpaired translation `"3" → "2"` learned by CSBM with $q^{\text{gauss}}$ and varying $N$.
  * Section 4.3 (p. 8): Even $N=2$ maintains decent visual quality and preserves color; some pixelation appears due to factorized transitions and declines slightly as $N$ increases; color/shape similarity reduces as $N$ grows (hypothesized to stem from fixed gradient updates causing underfitting at larger $N$).
* **Plot-Read Observations (`read_file` on `page-08.png`):**
  * At **`N=2` and `N=4`**: Colors match source digits tightly (green→green, yellow→yellow, purple→purple, magenta→magenta), while digit strokes show slightly granular/pixelated edges.
  * At **`N=10` and `N=25`**: Strokes become smoother and cleaner while mostly preserving color, though slight color drift begins on row 2 (yellow `"3"` shifts toward orange-yellow) and row 4 (magenta shifts slightly toward purple).
  * At **`N=50` and `N=100`**: Severe color drift is clearly visible on row 2 — the **yellow-orange `"3"` turns bright red `"2"`** across all 4 samples at $N=50$ and $N=100$, and green shifts slightly teal-green at $N=50$. *(Note: No quantitative metric—e.g., color MSE, FID, or classifier accuracy—is reported for Colored MNIST.)*
* **Scientific Claim:** CSBM scales to raw discrete pixel space ($S=256, D=3072$) and translates digits with as few as $N=2$ intermediate steps, trading off factorized pixelation (low $N$) against color-preservation drift under a fixed training budget (high $N$).

---

## Figure 4: CelebA $128 \times 128$ `male → female` Comparison (`celeba/*.png`)

* **PDF Location:** Section 4.4, p. 9 (`main.tex` L564–619, `\label{fig:celeba_images}`).
* **Layout & Axes:** 2 stochasticity blocks (`Low stochasticity` top; `High stochasticity` bottom) × 4 columns: `x ~ p_0` (4 male source faces), `CSBM (ours)` ($\alpha = 0.005$ / $\alpha = 0.01$, $N=100$, VQ-GAN discrete latent space $D=256, S=1024$), `ASBM` ($\epsilon = 1$ / $\epsilon = 10$, pixel space, copied from Gushchin et al., 2024b), `DSBM` ($\epsilon = 1$ / $\epsilon = 10$, `imf_5`, pixel space, copied from Gushchin et al., 2024b). Each method shows 4 stochastic translations per source image (4×4 grid).
* **Caption & Text Claims:**
  * Caption (p. 9): Comparison of `male → female` translation on CelebA $128\times 128$; ASBM & DSBM images copied from Gushchin et al. (2024b).
  * Section 4.4 (p. 9): Qualitatively comparable visual results; *"Notably, the background remains nearly identical across all images for CSBM, which is not the case for all other methods, especially in high stochasticity setups."*
* **Plot-Read Observations (`read_file` on `page-09.png`):**
  * **Background & pose preservation:** CSBM preserves background texture/text (e.g., row 2 glasses/wall background, row 3 red sign/cross behind shoulder) almost verbatim at both $\alpha=0.005$ and $\alpha=0.01$, whereas ASBM ($\epsilon=10$) noticeably washes out/shifts backgrounds and hair colors, and DSBM ($\epsilon=10$) exhibits heavy pixel-space grain, background artifacts, and severe color distortion (matching Table 2's FID `92.15`).
  * **Per-sample caveats in CSBM:** In row 1 (`Low` & `High`), the male subject wearing a suit/hat-like background produces female faces with slightly softened VQ-GAN eyes; in row 2 (`High`, $\alpha=0.01$), CSBM keeps heavy dark-rimmed glasses / masculine jaw on 2 of 4 outputs; diversity across the 4 stochastic draws in CSBM is visibly modest (consistent with low LPIPS `0.175`/`0.170` in Table 2).
* **Scientific Claim:** Qualitative complement to Table 2 showing that discrete VQ-latent CSBM yields sharper, better-preserved `male → female` translations than continuous pixel-space ASBM and DSBM, especially at high stochasticity.

---

## Figure 5: 2D Discrete Gaussian $\to$ Swiss-Roll Translation — MSE Loss (`toy/*_mse_*.png`)

* **PDF Location:** Appendix C.1, p. 15 (`main.tex` L783–812, `\label{fig:mse-toy-images}`).
* **Layout & Axes:** 1 row × 5 panels: `(a) x_0 ~ p_0, x_1 ~ p_1` (overlaid green Gaussian + orange Swiss Roll), `(b) q^gauss α=0.02`, `(c) q^gauss α=0.05`, `(d) q^unif α=0.005`, `(e) q^unif α=0.01`. Same 4 starting points and legend as Figure 2.
* **Caption & Text Claims:**
  * Caption (p. 15) & Appendix C.1 (p. 15): Repeating the 2D experiment with Bregman MSE loss (Eqs. 19–20) produces generated samples and trajectories visually similar to KL loss (Figure 2).
* **Plot-Read Observations (`read_file` on `page-15.png`):**
  * Matches Figure 2's qualitative structure closely: local stepwise trajectories for `q^gauss` (`(b)` tight, `(c)` wider) and axis-aligned global jumps for `q^unif` (`(d)` clean spiral, `(e)` denser off-manifold scatter). Slightly noisier boundary scatter appears in `(e)` compared to Figure 2(f). No quantitative KL/Wasserstein comparison between KL loss and MSE loss is given.
* **Scientific Claim:** Validates Appendix C.1's Bregman-divergence generalization that replacing KL with MSE preserves the learned Schrödinger bridge behavior.

---

## Figure 6: Colored MNIST Unpaired Translation with $q^{\text{unif}}$ Ablation (`cmnist/csbm_unif_*.png`)

* **PDF Location:** Appendix C.2, p. 16 (`main.tex` L823–858, `\label{fig:unif-cmnist-images}`).
* **Layout & Axes:** Left half = forward `"3" → "2"` (`(a) x ~ p_0`, `(b) α=0.01`, `(c) α=0.05`); Right half = backward `"2" → "3"` (`(d) x ~ p_1`, `(e) α=0.01`, `(f) α=0.05`), all at $N=25$ without mini-batch OT initialization.
* **Caption & Text Claims:**
  * Appendix C.2 (p. 16): *"The samples in Figure 6 demonstrate the failure to match the digit colors, showing that a uniform transition matrix is not suitable for this domain."*
* **Plot-Read Observations (`read_file` on `page-16.png`):**
  * Digits remain crisp and properly transformed (`3 ↔ 2`), but color correspondence completely breaks down: e.g., green `"3"` maps to orange/red `"2"`s at $\alpha=0.01$, yellow `"3"` maps to purple/magenta `"2"`s, and in the backward pass `(e)` at $\alpha=0.01$, **nearly all outputs collapse to red/yellow `"3"`s** regardless of input color (green/blue/yellow/red `"2"`s). *(Note: Appendix C.2 also disables mini-batch OT initialization, confounding $q^{\text{unif}}$ vs. $q^{\text{gauss}}$ with `Ind` vs. `MB` initial coupling.)*
* **Scientific Claim:** Demonstrates that matching reference-kernel inductive bias to the data domain ($q^{\text{gauss}}$ for ordered pixel intensities vs. $q^{\text{unif}}$ for unordered tokens) is essential for semantic/color preservation.

---

## Figure 7: Continuous DSBM in VQ-GAN Latent Space on CelebA (`celeba/vq_dsbm_*.png`)

* **PDF Location:** Appendix C.3, p. 16 (`main.tex` L864–899, `\label{fig:vq_dsbm_celeba_images}`).
* **Layout & Axes:** 2 rows × 3 columns: Top row = `male → female` (`(a) x ~ p_0`, `(b) ε = 1`, `(c) ε = 10`); Bottom row = `female → male` (`(d) x ~ p_1`, `(e) ε = 1`, `(f) ε = 10`).
* **Caption & Text Claims:**
  * Appendix C.3 (p. 16): Trains continuous DSBM on continuous VQ-GAN pre-quantization latents followed by VQ quantization + decoding; reports collapse to near-identity mapping at $\epsilon=1$ and $\epsilon=10$, justifying why ASBM/DSBM are compared in pixel space rather than VQ latent space.
  * *(Caption contains verbatim typo `"VQ-GAN lantent space of CelebA"`.)*
* **Plot-Read Observations (`read_file` on `page-16.png` & `main.tex` L873–896):**
  * **Strong visual identity collapse confirmed:** Every output across `(b)`, `(c)`, `(e)`, and `(f)` is nearly indistinguishable from its source face (`male` stays `male`, `female` stays `female` with minor blurring/color shifts), confirming DSBM failed to translate gender in the continuous VQ-GAN latent space.
  * **Filename-vs-Caption Discrepancy:** Panels `(c)` and `(f)` are captioned **`ε = 10`**, yet their source PNG filenames in `main.tex` L878 & L894 are **`vq_dsbm_3.0_forward.png`** and **`vq_dsbm_3.0_backward.png`** (whereas `(b)`/`(e)` are `vq_dsbm_1.0_*.png` for $\epsilon=1$; note $\sigma = 3.0 \implies \sigma^2 = 9 \ne 10$, or $\epsilon=3.0$ was mislabeled as `10` — flag for Stage 2 inspection).
* **Scientific Claim:** Justifies evaluating baseline continuous SB methods (ASBM, DSBM) in pixel space rather than VQ-GAN latent space, attributing CSBM's success in VQ space to the unordered $q^{\text{unif}}$ reference process.

---

## Figure 8: Colored MNIST Backward `"2" → "3"` Translation with $q^{\text{gauss}}$ (`cmnist/csbm_*_backward.png`)

* **PDF Location:** Appendix D.4, p. 20 (`main.tex` L1055–1100, `\label{fig:cmnist-images_backward}`).
* **Layout & Axes:** 2 rows × 4 columns: each row shows the same 4 source `"2"` digits (`x ~ p_1`: green, blue, yellow-orange, red), followed by `N ∈ {2, 4, 10}` (top) and `N ∈ {25, 50, 100}` (bottom), $q^{\text{gauss}}, \alpha=0.01$.
* **Caption & Text Claims:**
  * Caption (p. 20): Backward `"2" → "3"` unpaired translation learned by CSBM with $q^{\text{gauss}}$ and varying $N$.
* **Plot-Read Observations (`read_file` on `page-20.png`):**
  * Same trend as forward Figure 3: crisp color preservation with slight edge pixelation at `N=2, 4` (notice bottom-right `"3"` of row 3 at `N=2` is faint/broken), cleanest overall balance at `N=10, 25`, and color drift at `N=50, 100` (e.g., red `"2"` in row 4 turns orange-red `"3"` across all 4 samples at `N=50, 100`; at `N=10`, row 4 column 2 drifts pink/magenta).
* **Scientific Claim:** Confirms bidirectional translation capability (`"2" → "3"`) of the backward CSBM model $q_\eta$.

---

## Figure 9: CelebA $128 \times 128$ `female → male` Comparison (`celeba/*_backward.png`)

* **PDF Location:** Appendix D.4, p. 21 (`main.tex` L1102–1157, `\label{fig:celeba_images_backward}`).
* **Layout & Axes:** Exact mirror of Figure 4 for the backward `female → male` direction (`x ~ p_1`: 4 female source faces; `CSBM` $\alpha=0.005/0.01$, `ASBM` $\epsilon=1/10$, `DSBM` $\epsilon=1/10$).
* **Caption & Text Claims:**
  * Caption (p. 21): Qualitative `female → male` comparison; ASBM/DSBM stochasticity parameters taken from Gushchin et al. (2024b). *(No quantitative FID/CMMD/LPIPS table is reported for `female → male`.)*
* **Plot-Read Observations (`read_file` on `page-21.png`):**
  * CSBM again strongly preserves backgrounds and original long hair contours (in row 1 and row 4, CSBM retains longer hair on male outputs, whereas ASBM and DSBM crop hair short). At `High stochasticity`, ASBM (`ε=10`) introduces saturated magenta/yellow/green background color casts (rows 1 & 3) and DSBM (`ε=10`) adds strong pink/speckled background noise, while CSBM keeps natural backgrounds.
* **Scientific Claim:** Demonstrates qualitative bidirectional CelebA translation (`female → male`) with superior background preservation vs. ASBM/DSBM.

---

## Figures 10–13: CelebA Intermediate Discrete Bridge Trajectories (`celeba/csbm_traj_*.png`)

* **PDF Locations:** Appendix D.4, pp. 22–25 (`main.tex` L1159–1177; **all 4 figures have no `\label` and are never referenced in prose**):
  * **Figure 10** (p. 22, `csbm_traj_0.01.png`): `male → female`, $\alpha = 0.01$.
  * **Figure 11** (p. 23, `csbm_traj_0.005.png`): `male → female`, $\alpha = 0.005$.
  * **Figure 12** (p. 24, `csbm_traj_0.01_backward.png`): `female → male`, $\alpha = 0.01$.
  * **Figure 13** (p. 25, `csbm_traj_0.005_backward.png`): `female → male`, $\alpha = 0.005$.
* **Layout & Axes:** Each figure is an **8 rows (8 distinct source subjects) × 7 columns** grid showing decoded VQ-GAN images at discrete time indices **`0, 10, 25, 50, 75, 90, 101`** ($N=100 \implies N+1 = 101$ total transition steps!).
* **Caption & Text Claims:**
  * Captions (pp. 22–25) identify direction, $\alpha$, and time moments `0, 10, 25, 50, 75, 90, 101`.
* **Plot-Read Observations (`read_file` on `page-22.png` to `page-25.png`):**
  * **Exact $N+1=101$ indexing confirmed:** Columns run from `t=0` (source) to `t=101` (target), confirming `N=100` intermediate points means **`101` discrete Markov transitions (101 NFE)**.
  * **Smooth mid-trajectory semantic morphing & occasional failure modes:** Most rows transition smoothly across `t=25..75` while keeping background/pose static, though several failure/partial-translation cases are visibly preserved without cherry-picking removal: e.g., **Fig. 10 row 4** (profile man holding microphone) barely feminizes at `t=101` (unlike Fig. 11 row 4 at $\alpha=0.005$, which changes more cleanly); **Fig. 12 row 2 & Fig. 13 row 2** (woman in sunglasses) barely masculinizes; **Fig. 13 row 5** (woman in red) remains visually feminine at `t=101` (whereas Fig. 12 row 5 at $\alpha=0.01$ adds beard/masculine features); and mid-trajectory `t=50` frames occasionally display localized VQ-token artifacts around eyes/mouth (e.g., Fig. 10 row 1 `t=50`, Fig. 12 row 4 & row 8 `t=50`).
* **Scientific Claim:** Visually illustrates that CSBM's discrete VQ-token Markov chain traverses coherent, semantically interpretable intermediate states rather than collapsing to uncorrelated noise.
