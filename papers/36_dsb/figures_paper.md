# Figures Inventory — Paper #36: DSB (`arXiv:2106.01357v5`)

**Source:** Local arXiv `2106.01357v5.pdf` (59 pages) and extracted arXiv LaTeX tarball `src/` (`main.tex` 5,115 lines; 152 image files total on disk).  
**Epistemic boundary:** All captions, text claims, direct visual inspections (`read_file` on rendered PDF pages and source PNGs), and pixel-calibrated plot-read values are extracted strictly from local arXiv files. No GitHub repositories, external websites, or network resources were consulted.

---

## Summary Table of All 18 Compiled Figures (124 Active `\includegraphics` Calls / 115 Unique Assets) + Commented & Unused Assets

| Compiled Figure | Source Asset(s) (`src/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `fig/scurve/diag/{0_forward_0,10000_backward_1,10000_forward_5,10000_backward_6}_registration_{0,8,15,23,29}.png` (20 files) | p. 2 | `fig:schro_bridge` | 2D S-curve IPF forward/backward progression schematic | Compiled |
| **Figure 2** | `fig/mean.png`, `fig/variance.png`, `fig/covariance.png` (3 files) | p. 9 | `fig:conv_gt` | **Empirical quantitative line plots** (Gaussian SB ground-truth recovery, $d \in \{5, 50\}$) | Compiled |
| **Figure 3** | `fig/{8gaussians,moon,scurve,circle_gaussian_adaptive}/im/{0_forward_0_registration_0,9999_backward_1_registration_19,9999_backward_{15,20}_registration_19}.png` (12 files; `wrapfigure`) | p. 9 | `fig:target_2d` | Qualitative 2D toy distributions (Data vs DSB Iter 1 vs Iter 15/20) | Compiled |
| **Figure 4** | `fig/celeba_im/im_grid_{1,24,30,49}.png` (4 files) | p. 9 | `fig:celeba` | Qualitative CelebA $32\times 32$ generative trajectory (10 DSB iters, $N=50$) | Compiled |
| **Figure 5** | `fig/mnist/mnist_12_b{1,8}_5000.png` (2 files) | p. 10 | `fig:mnist` | Qualitative MNIST samples at $N=12$ (DSB 1 vs DSB 8) | Compiled |
| **Figure 6** | `fig/fid.png` (1 file) | p. 10 | `fig:fid` | **Empirical quantitative line plot** (MNIST FID vs DSB iterations 1–10 for $N \in \{10,20,40\}$) | Compiled |
| **Figure 7** | `fig/crop_swiss/backward_9_registration_{0,19,39,49}_crop.png`, `fig/emnist_to_mnist/im_grid_{0,10,20,29}.png` (8 files) | p. 10 | `fig:transport` | Qualitative dataset interpolation (Swiss-roll $\leftrightarrow$ S-curve; EMNIST $\to$ MNIST) | Compiled |
| **Figure 8** | `fig/kappa_graph.png` (1 file) | p. 46 | `fig:kappa_cv` | Theoretical heatmap of Gaussian geometric contraction rate $\kappa^2(\alpha, \beta)$ | Compiled |
| **Figure 9** | Pure TikZ diagram (0 external images) | p. 55 | `fig:2d_architecture` | 2D MLP + PositionalEncoding network architecture schematic | Compiled |
| **Figure 10** | `fig/{circle_gaussian_adaptive,scurve,8gaussians,mixture,checker,moon,swiss,pinwheel}/im/9999_backward_{1,3,5,15,20}_registration_19.png` (32 files; 8 reused from Fig. 3) | p. 56 | `fig:ipf_iteration` | Qualitative 8-dataset 2D grid across DSB iterations 1, 3, 5, 15/20 | Compiled |
| **Figure 11** | `fig/circle_gaussian_non_adaptive/im/9999_backward_{1,5}_registration_19.png`, `fig/circle_gaussian_adaptive/im/9999_backward_{1_registration_1,5_registration_19}.png` (4 files; 1 reused from Fig. 10) | p. 56 | `fig:effect_init_figure` | Qualitative prior variance sensitivity on 2D concentric circles ($\sigma^2=5$ vs $\sigma^2 \approx \sigma_{\mathrm{data}}^2$) | Compiled |
| **Figure 12** | `fig/failure.png` (1 file) | p. 57 | `fig:failure` | Qualitative failure mode of DSB at low discretization ($N=2$, Iter 3, 30k steps) | Compiled |
| **Figure 13** | `fig/interp/7_000{00,02,04,06,08,10,12,14,16,18,19}.jpg` (11 files) | p. 57 | `fig:interpolation` | Qualitative MNIST latent-space linear interpolation (digit `8` $\to$ `4` $\to$ `9`) | Compiled |
| **Figure 14** | `fig/original.png`, `fig/high_quality_mnist.png` (2 files) | p. 58 | `fig:high_quality` | Qualitative MNIST ground truth vs high-quality DSB ($N=30$, 15k iters, Iter 12) | Compiled |
| **Figure 15** | `fig/temperature/im_grid_49_ratio_{0,2,10}.png` (3 files) | p. 58 | `fig:temperature` | Qualitative CelebA latent-space temperature scaling (3 grids; temperatures unstated) | Compiled |
| **Figure 16** | `fig/im_grid_49_ratio_{0,13,36,86}.png` (4 files) | p. 58 | `fig:ornstein_ulhenbeck` | Qualitative CelebA latent OU exploration ($t=0, 1.3, 3.6, 8.6$) | Compiled |
| **Figure 17** | `fig/mnist_to_emnist/im_grid_{0,10,20,29}.png` (4 files) | p. 59 | `fig:transport_mnist` | Qualitative MNIST $\to$ EMNIST (5 letters, upper/lower) transport (Iter 10, $T=1.5, N=30$) | Compiled |
| **Figure 18** | `fig/{circle_scurve,moon_scurve}/30000_{backward,forward}_9_registration_{0,15,30,49}.png` (12 files) | p. 59 | `fig:2d_interp` | Qualitative 2D dataset interpolation (Circles$\to$S-curve, Moons$\leftrightarrow$S-curve, Iter 9) | Compiled |
| *(Commented out)* | `fig/mnist/mnist_12_b{1,8}_5000.png`, `fig/fid.png` (3 calls in `main.tex` L1003–1027) | — | `fig:mnist`, `fig:fid` | Earlier nested-figure layout draft replaced by side-by-side minipages at L1030–1056 | **Not compiled** |
| *(Unused on disk)* | `fig/vae_backward_{1_long,20_short}/train_m_it_9.png` (2), `mnist_to_emnist/im_grid_*.png` (32 full trajectory frames), `Tex_arxiv_6/fig/swiss/im/9999_backward_1_registration_19.png` (1), `image/{000001.jpg,normal_sample.png}` (2) + `image/tikz.tex` | — | — | Unused draft VAE latent-space plots (referenced in commented `main.tex` L997), full 30-frame MNIST$\to$EMNIST sequence, stray `Tex_arxiv_6` artifact, unused TikZ sketch | **Not compiled** |

---

## Figure 1: Forward & Backward DSB Evolution on 2D S-Curve (`fig/scurve/diag/*.png`)

* **PDF Location:** Section 1, p. 2 (`main.tex` L139–224, `\label{fig:schro_bridge}`).
* **Axes / Layout:** Vertical axis = `DSB Steps` (`DSB 1` top two rows; `DSB 5` bottom two rows); Horizontal axis = diffusion time $t$ from $t = 0$ (left) to $t = T$ (right). 4 rows × 5 snapshots = 20 scatter plots of a 2D S-curve (`viridis` density colormap; no numeric ticks shown). Bottom row boxed in red and labeled `Generative Model`.
* **Caption & Text Claims:**
  * Caption (p. 2): Reference forward diffusion initialized from the 2D data distribution fails to converge to the Gaussian prior in **$T = 0.2$ diffusion-time ($N = 20$ discrete time steps)**, and reverse diffusion from the Gaussian prior fails to recover the data distribution; convergence occurs after **5 DSB iterations**.
* **Plot-Read Observations (`read_file` on `page-02.png` + `main.tex` L143–191):**
  * **THREE PAPER-INTERNAL DISCREPANCIES BETWEEN CAPTION AND COMPILED ASSETS:**
    1. **Step count mismatch (`N = 30` vs claimed `N = 20`):** Every image filename uses indices `registration_{0, 8, 15, 23, 29}` — i.e., **30 discrete steps (`0..29`)**, not $N = 20$!
    2. **Reversed intermediate panels in Row 1 (`Forward DSB 1`):** `main.tex` L143–152 places `registration_0` at $x=0$, **`registration_23` at $x=\text{diaW}/4$**, `registration_15` at $x=\text{diaW}/2$, **`registration_8` at $x=3\text{diaW}/4$**, and `registration_29` at $x=\text{diaW}$. Visually on p. 2, Row 1 jumps from a crisp S-curve (`t=0`) to a heavily diffused S-curve (2nd panel), then becomes *sharper* in panels 3 and 4, then suddenly blurs again at `t=T`!
    3. **Iteration mismatch in Row 4 (`DSB 5` Backward):** While Row 3 loads `10000_forward_5_registration_*.png`, Row 4 (labeled `DSB 5`) actually loads **`10000_backward_6_registration_*.png`** (DSB backward iteration **6**, not 5).
  * Qualitatively, Row 2 (`Backward DSB 1`) collapses into an amorphous horizontal blob at $t=0$, whereas Row 4 (`Backward DSB 6`) cleanly transports the compact Gaussian blob at $t=T$ back onto the full 2D S-curve at $t=0$.
* **Scientific Claim:** Illustrates conceptually why standard 1-iteration SGM fails at short time horizon $T$, whereas multi-iteration DSB converges to a finite-horizon bridge.

---

## Figure 2: Convergence of DSB to Analytic Gaussian Ground-Truth (`fig/{mean,variance,covariance}.png`)

* **PDF Location:** Section 4, p. 9 (`main.tex` L854–871, `\label{fig:conv_gt}`).
* **Layout & Axes:** 3 side-by-side line plots (`Mean`, `Variance`, `Covariance`) for the first coordinate of the Gaussian static SB $\mathcal{N}((-a, a), \Sigma)$ with $a = 0.1 \cdot \mathbf{1}_d$, Brownian reference ($N = 20$, $\gamma = 1/40$, $T = 0.5$, batch size `128`). X-axis: DSB iterations `1..10` (unlabeled axis title). Y-axes: `Mean` `[-0.11, 0.09]`, `Variance` `[0.72, 1.78]`, `Covariance` `[0.48, 0.96]`.
* **Plotted Models / Configurations (from Legend in `mean.png`):**
  1. Blue (`*`): `DSB (10k it) / small / d=50` (~30k params)
  2. Orange (`*`): `DSB (20k it) / small / d=50` (~30k params)
  3. Green (`*`): `DSB (50k it) / large / d=50` (~240k params)
  4. Red (`*`): `DSB (10k it) / small / d=5` (~30k params)
  5. Purple dashed: `Theoretical value` (`Mean = -0.1`, `Variance = 1.0`, `Covariance = (-1 + sqrt(5))/2 ≈ 0.6180`)
* **Caption & Text Claims:**
  * Caption (p. 9): Estimated mean, variance, and covariance (first component) after each DSB iteration vs dashed ground truth.
  * Section 4 text (p. 8): States $p_{\mathrm{prior}} = \mathcal{N}(-a, \mathbf{I})$, $p_{\mathrm{data}} = \mathcal{N}(a, \mathbf{I})$, $a = 0.1 \times \mathbf{1}$, $d \in \{5, 50\}$. Claims the small network (30k params) recovers SB statistics for $d=5$ but fails on variance and covariance for $d=50$, and *"Increasing the size of the network solves this problem."*
* **Plot-Read Observations (Direct `read_file` Inspection + Pixel-Calibrated Extraction from Original Source PNGs; Max Y-Tick Residual `≤ 3.9e-4`):**

### Panel 2(a): Estimated Mean (`fig/mean.png`, Theoretical = `-0.1000`, pixel-fit residual `7.2e-5`)

| Configuration | Iter 1 | Iter 2 | Iter 3 | Iter 4 | Iter 5 | Iter 6 | Iter 7 | Iter 8 | Iter 9 | Iter 10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DSB (10k it) / small / d=50` | `+0.0808` | `+0.0080` | `-0.0226` | `-0.0430` | `-0.0536` | `-0.0617` | `-0.0608` | `-0.0626` | `-0.0597` | `-0.0531` |
| `DSB (20k it) / small / d=50` | `-0.0272` | `-0.0417` | `-0.0531` | `-0.0633` | `-0.0696` | `-0.0771` | `-0.0861` | `-0.0883` | `-0.0879` | `-0.0965` |
| `DSB (50k it) / large / d=50` | `-0.0122` | `-0.0631` | `-0.0806` | `-0.0877` | `-0.0979` | `-0.1028` | `-0.0993` | `-0.0851` | `-0.0905` | `-0.0939` |
| `DSB (10k it) / small / d=5` | `-0.0030` | `-0.0674` | `-0.0925` | `-0.0919` | `-0.1035` | `-0.1006` | `-0.1033` | `-0.1031` | `-0.1015` | `-0.1031` |

### Panel 2(b): Estimated Variance (`fig/variance.png`, Theoretical = `1.0000`, pixel-fit residual `3.9e-4`)

| Configuration | Iter 1 | Iter 2 | Iter 3 | Iter 4 | Iter 5 | Iter 6 | Iter 7 | Iter 8 | Iter 9 | Iter 10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DSB (10k it) / small / d=50` | `1.619` | `1.601` | `1.645` | `1.645` | `1.666` | `1.667` | `1.669` | `1.670` | `1.721` | `1.729` |
| `DSB (20k it) / small / d=50` | `1.528` | `1.493` | `1.492` | `1.463` | `1.461` | `1.448` | `1.434` | `1.450` | `1.444` | `1.441` |
| `DSB (50k it) / large / d=50` | `0.758` | `0.966` | `1.006` | `~1.022`* | `1.007` | `1.028` | `1.015` | `1.013` | `1.011` | `1.013` |
| `DSB (10k it) / small / d=5` | `0.786` | `0.987` | `1.019` | `1.023` | `1.021` | `1.015` | `1.028` | `1.032` | `1.029` | `1.030` |

*\*At Iter 4 in `variance.png`, the green star is directly occluded underneath the red star at `~1.022`.*

### Panel 2(c): Estimated Covariance (`fig/covariance.png`, Theoretical = `(\sqrt{5}-1)/2 = 0.6180`, pixel-fit residual `1.3e-4`)

| Configuration | Iter 1 | Iter 2 | Iter 3 | Iter 4 | Iter 5 | Iter 6 | Iter 7 | Iter 8 | Iter 9 | Iter 10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DSB (10k it) / small / d=50` | `0.884` | `0.873` | `0.893` | `0.895` | `0.904` | `0.904` | `0.905` | `0.906` | `0.929` | `0.932` |
| `DSB (20k it) / small / d=50` | `0.843` | `0.828` | `0.827` | `0.815` | `0.814` | `0.809` | `0.802` | `0.809` | `0.808` | `0.806` |
| `DSB (50k it) / large / d=50` | `0.501` | `0.606` | `0.625` | `0.630` | `0.626` | `0.627` | `0.630` | `0.626` | `0.625` | `0.628` |
| `DSB (10k it) / small / d=5` | `0.523` | `0.623` | `0.638` | `0.638` | `0.638` | `0.635` | `0.641` | `0.644` | `0.642` | `0.641` |

* **Key Plot-Read Anomalies:**
  1. **Confounded ablation omitted from prose:** The legend reveals `large / d=50` was trained for **`50k it`** per DSB iteration (5× the `10k it` and 2.5× the `20k it` of `small / d=50`), whereas Section 4 prose omits iteration counts completely and attributes recovery solely to increasing network size.
  2. **Sign swap between Section 4 prose and plot/Appendix G.2:** Section 4 states $p_{\mathrm{data}} = \mathcal{N}(+a, \mathbf{I})$ and $p_{\mathrm{prior}} = \mathcal{N}(-a, \mathbf{I})$, yet `mean.png` converges to **`-0.100`** (`-a`, matching Appendix G.2's $\nu_0 = \mathcal{N}(-a, \mathbf{I})$).
  3. **IPF error accumulation / drift:** On `DSB (10k it) / small / d=50`, all three statistics *worsen* between iterations 8 and 10 (Mean drifts away from `-0.10` from `-0.063` to `-0.053`; Variance rises from `1.67` to `1.73`; Covariance rises from `0.91` to `0.93`). Even `DSB (50k it) / large / d=50` oscillates slightly upward in Mean at Iter 8 (`-0.085`).
  4. **Zero uncertainty / single run:** Single point curves with no seeds, error bars, or sample size reported for the empirical moment estimators.
* **Scientific Claim:** Validates that DSB converges to the exact analytic Gaussian Schrödinger Bridge coupling (not merely matching marginals, but also matching the optimal off-diagonal cross-covariance $(\sqrt{5}-1)/2 \approx 0.618$) when network capacity and training budget scale with dimension $d$.

---

## Figure 3: 2D Toy Distributions — Data vs DSB Iteration 1 and 20 (`fig/{8gaussians,moon,scurve,circle_gaussian_adaptive}/im/*.png`)

* **PDF Location:** Section 4, p. 9 (`main.tex` L893–930, `\begin{wrapfigure}`, `\label{fig:target_2d}`).
* **Layout & Axes:** 3 rows (`Data distribution`, `DSB Iteration 1`, `DSB Iteration 20`) × 4 columns (`8gaussians`, `moon`, `scurve`, `circle_gaussian_adaptive` / concentric circles) = 12 2D scatter plots (`viridis` coloring).
* **Caption & Text Claims:**
  * Caption (p. 9): Data distributions $p_{\mathrm{data}}$ vs distribution at $t = 0$ for $T = 0.2$ ($N = 20, \gamma_k = 0.01$, $f(x) = -\alpha x$, $p_{\mathrm{prior}} = \mathcal{N}(0, \sigma_{\mathrm{data}}^2 \mathbf{I})$, $\alpha = 1/\sigma_{\mathrm{data}}^2$) after `1` and `20` DSB iterations.
* **Plot-Read Observations (`read_file` on `page-09.png` + `main.tex` L917–924):**
  * **Caption-vs-asset iteration mismatch:** In Row 3 (labeled `DSB Iteration 20`), Columns 1–2 (`8gaussians`, `moon`) load `9999_backward_20_registration_19.png` (Iteration 20), whereas Columns 3–4 (`scurve`, `circle_gaussian_adaptive`) actually load **`9999_backward_15_registration_19.png`** (**Iteration 15**, NOT 20!).
  * Visually, Row 2 (`DSB Iteration 1`, equivalent to classical SGM at short $T=0.2$) yields blurry clouds that fail to resolve modes/manifolds across all 4 datasets, whereas Row 3 cleanly recovers all 8 Gaussian modes, the two interlocking moons, the crisp S-curve, and both concentric circles (with a few stray off-manifold dots around `8gaussians` and `circle`).
* **Scientific Claim:** Demonstrates qualitatively that multi-iteration DSB fixes short-horizon ($T=0.2, N=20$) generative failure of single-iteration SGM on multimodal/manifold 2D distributions.

---

## Figure 4: CelebA $32\times 32$ Generative Trajectory (`fig/celeba_im/im_grid_{1,24,30,49}.png`)

* **PDF Location:** Section 4, p. 9 (`main.tex` L965–987, `\label{fig:celeba}`).
* **Layout & Axes:** 4 horizontally aligned $8 \times 8$ RGB image grids (`64` faces each, $32\times 32\times 3$, $d=3072$) labeled below as $t = 0$, $t = 0.31$, $t = 0.60$, $t = 0.63$.
* **Caption & Text Claims:**
  * Caption (p. 9): Generative model for CelebA $32\times 32$ after `10` DSB iterations with $N = 50$ ($T = 0.63$).
* **Plot-Read Observations (`read_file` on `page-09.png` + `main.tex` L971–982):**
  * **Time-direction inversion:** Left panel (`t = 0`, `im_grid_1.png`) is isotropic noise and rightmost panel (`t = 0.63`, `im_grid_49.png`) shows clean celebrity faces — plotting **reverse/generative time** ($0 \to T$) opposite to Sections 2–3 ($t=0$ data $\to t=T$ prior).
  * **Schedule arithmetic contradiction with Appendix J.2:** Appendix J.2 (p. 56) states a single symmetric triangular schedule with $\gamma_0 = 10^{-5}$ and $\bar{\gamma} = 10^{-1}$ for all image experiments. At $N = 50$, that schedule sums to **$T = 2.500$**, NOT **`T = 0.63`** (which requires $\bar{\gamma} \approx 0.0252$)! Moreover, under a symmetric triangular schedule with $T=0.63$ and $N=50$, step `30` (`im_grid_30.png`) corresponds to cumulative time `~0.43`, NOT `t = 0.60` (`im_grid_30` still looks visibly very noisy in the 3rd panel!).
  * Visually, generated faces at `t = 0.63` are recognizable, diverse in hair/skin/pose/background, though slightly soft/blurry at $32\times 32$ resolution with occasional mild facial asymmetry. **No quantitative CelebA metric (FID, NLL, IS) is reported anywhere in the paper.**
* **Scientific Claim:** Qualitative proof-of-concept that DSB scales to $d = 3072$ RGB images in $N = 50$ Euler–Maruyama steps.

---

## Figure 5: MNIST Generated Samples at $N = 12$ (`fig/mnist/mnist_12_b{1,8}_5000.png`)

* **PDF Location:** Section 4, p. 10 (`main.tex` L1031–1046, `\label{fig:mnist}`).
* **Layout & Axes:** Two $5 \times 10$ grayscale digit grids (`50` samples each, $28 \times 28$): left labeled `DSB 1`, right labeled `DSB 8` (filenames indicate `N=12`, `5000` training iterations).
* **Caption & Text Claims:**
  * Caption (p. 10): Generated samples ($N = 12$). Section 4 text: illustrates qualitative improvement over 8 DSB iterations with as few as $N=12$ steps.
* **Plot-Read Observations (`read_file` on `page-10.png`):**
  * `DSB 1` produces heavily distorted, mostly illegible stroke fragments and broken glyphs.
  * `DSB 8` yields mostly legible handwritten digits spanning all classes `0–9`, though several digits remain slightly noisy or malformed (e.g., row 1 col 3, row 4 col 7).
* **Scientific Claim:** Visual demonstration that 8 IPF iterations markedly improve MNIST sample legibility at a very small step budget ($N=12$).

---

## Figure 6: MNIST FID vs. DSB Iterations (`fig/fid.png`)

* **PDF Location:** Section 4, p. 10 (`main.tex` L1050–1055, `\label{fig:fid}`).
* **Layout & Axes:** Single line chart with no printed axis titles. X-axis ticks: `1, 2, 3, 4, 5, 6, 7, 8, 9, 10` (DSB iterations). Y-axis ticks: `20, 40, 60, 80` (FID, lower is better $\downarrow$). Legend: blue solid `N = 10`, orange solid `N = 20`, green dashed `N = 40`.
* **Caption & Text Claims:**
  * Caption (p. 10): *"FID vs DSB Iterations."*
  * Section 4 (p. 10): Sample quality measured in Fréchet Inception Distance (Heusel et al., 2017) improves with DSB iterations for various numbers of steps $N$. (Dataset name is omitted from both caption and immediate prose; inferred as MNIST from surrounding Figure 5 and Appendix J.2 p. 56.)
* **Plot-Read Observations (Direct `read_file` Inspection + Pixel-Calibrated Extraction from `fig/fid.png`; Max Y-Tick Residual `0.0000`):**

| Method / Diffusion Steps | Iter 1 | Iter 2 | Iter 3 | Iter 4 | Iter 5 | Iter 6 | Iter 7 | Iter 8 | Iter 9 | Iter 10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`N = 10`** (blue solid, $T \approx 0.50$) | `~91.2`* | `45.7` | `30.2` | `23.7` | `22.2` | `18.8` | **`16.0`** | `18.1` | `18.1` | `18.0` |
| **`N = 20`** (orange solid, $T \approx 1.00$) | `36.5` | `23.0` | `19.0` | `17.2` | `14.8` | `15.1` | `14.2` | **`13.2`** | `14.6` | `13.3` |
| **`N = 40`** (green dashed horizontal line) | `9.4` | `9.4` | `9.4` | `9.4` | `9.4` | `9.4` | `9.4` | `9.4` | `9.4` | `9.4` |

*\*At Iter 1, the steep blue stroke spans `89.1–92.8` (center `91.2`); exact peak endpoint sits near `~92`.*

* **Key Plot-Read Anomalies & Omissions:**
  1. **`N = 40` is a flat horizontal dashed line (`~9.4`), NOT an iteration curve:** Neither caption nor text explains what `N = 40` represents (e.g., single-iteration SGM at $N=40$, or converged DSB at $N=40$).
  2. **Non-monotonic late-iteration plateau/uptick:** `N = 10` bottoms out at Iter 7 (`16.0`) then worsens slightly to `18.0–18.1` at Iters 8–10; `N = 20` bottoms out at Iter 8 (`13.2`) then ticks up to `14.6` at Iter 9 before `13.3` at Iter 10.
  3. **Undocumented FID protocol:** Neither dataset (MNIST), reference split (train 60k vs test 10k), generated sample count, grayscale-to-RGB conversion, nor Inception-v3 feature extractor implementation is specified. Zero error bars / seeds.
* **Scientific Claim:** Quantitative evidence that multi-iteration DSB reduces MNIST FID dramatically at low NFE (`N = 10`: `~91 → 16`; `N = 20`: `~37 → 13`), approaching the `N = 40` reference (`~9.4`).

---

## Figure 7: Dataset Interpolation — 2D Swiss-Roll $\to$ S-Curve & EMNIST $\to$ MNIST (`fig/crop_swiss/*.png`, `fig/emnist_to_mnist/*.png`)

* **PDF Location:** Section 4, p. 10 (`main.tex` L1065–1097, `\label{fig:transport}`).
* **Layout & Axes:** 2 rows × 4 snapshots:
  * Row 1: 2D scatter plots transitioning from Swiss-roll (left) to S-curve (right), connected by a bidirectional dashed arrow (`backward_9_registration_{0,19,39,49}_crop.png`).
  * Row 2: $8 \times 8$ grayscale grids transitioning from 5 handwritten EMNIST letters (`a/A, b/B, c/C, d/D, e/E` — wait visually `A/a, B/b, C/c, D/d`, plus `L`? Actually visually `a, A, b, B, c, C, d, D` — let's check visually: `a, b, c, d, A, B, C, D` + `e/E`? Look at row 2 left panel: `d, b, c, c, d, a, c, B` / `d, d, d, D, D, C, B, b` / `L` or `d` / `A, A, d, d, a, A, C, a` — letters `A–E` upper & lower case!) to MNIST digits `0–9` (`im_grid_{0,10,20,29}.png`).
* **Caption & Text Claims:**
  * Row 1: Swiss-roll to S-curve (2D), Iteration 9 of DSB with **$T = 1$ ($N = 50$)**, left to right: **$t = 0, 0.4, 0.6, 1$**.
  * Row 2: EMNIST to MNIST, Iteration 10 of DSB with $T = 1.5$ ($N = 30$), left to right: $t = 0, 0.4, 1.25, 1.5$.
* **Plot-Read Observations (`read_file` on `page-10.png` + `main.tex` L1071–1089):**
  * **Timestamp-vs-index mismatch in Row 1:** Files are `registration_{0, 19, 39, 49}` ($N=50$); under uniform step size $\gamma_k$, step `39` is $t/T \approx 0.78$–$0.80$, NOT `0.6`! Also contradicts Appendix J.3 (p. 59) + Figure 18, which report $T = 0.5$ (`γ_k = 0.01, N = 50`) for 2D interpolation.
  * **Row 2 timestamps match symmetric triangular schedule (`N=30, T=1.5`):** Cumulative sum of symmetric linear $\gamma_k \in [10^{-5}, 0.1]$ at steps `0, 10, 20, 29` equals `0.000, 0.393, 1.243, 1.500`, matching `0, 0.4, 1.25, 1.5` cleanly.
  * Visually, strokes stay spatially aligned across the EMNIST $\to$ MNIST transport (e.g., `d` morphs smoothly into `4`, `b`/`B` into `6`/`8`, `C`/`c` into `0`/`5`/`9`), qualitatively reflecting minimum-displacement entropic OT.
* **Scientific Claim:** Demonstrates that DSB bridges arbitrary non-Gaussian data distributions (both 2D manifolds and $28\times 28$ image domains).

---

## Figure 8: Theoretical Contraction Rate $\kappa^2(\alpha, \beta)$ (`fig/kappa_graph.png`)

* **PDF Location:** Appendix G.1, p. 46 (`main.tex` L4017–4022, `\label{fig:kappa_cv}`).
* **Layout & Axes:** 2D heatmap (`viridis` colorbar `0.00` to `0.99`). X-axis: $\alpha \in [0.0, 1.0]$; Y-axis: $\beta \in [0.0, 1.5]$.
* **Caption & Text Claims:** Evolution of $\kappa^2$ depending on $\alpha$ and $\beta$ from Proposition 43, where $\kappa = \rho / (1 + \rho)$ and $\rho = 2\alpha / \beta^2$, proving geometric convergence $\mathrm{KL}(\pi^\star \mid \pi^n) \le C \kappa^{2n}$ independent of dimension $d$.
* **Plot-Read Observations (`read_file` on `page-46.png`):**
  * $\kappa^2 \approx 0$ (dark purple, rapid convergence) when $\alpha \approx 0$ (near-independent marginals) or large $\beta$ ($\beta \gtrsim 1.0$, concentrated marginals); $\kappa^2 \to 1$ (bright yellow, slow convergence) as $\beta \to 0$ for $\alpha > 0$. Purely analytical plot (no neural training).
* **Scientific Claim:** Visualizes dimension-free geometric IPF contraction rate dependence on reference coupling strength $\alpha$ and target precision $\beta$.

---

## Figure 9: Two-Dimensional Network Architecture (`main.tex` L4767–4795, TikZ)

* **PDF Location:** Appendix J.1, p. 55 (`\label{fig:2d_architecture}`).
* **Layout:** Pure TikZ block diagram (no external image):
  * Branch 1: `x` $\to$ `MLPBlock (1a)` $\to$ `Concatenate`.
  * Branch 2: `k` $\to$ `PositionalEncoding` $\to$ `MLPBlock (1b)` $\to$ `Concatenate`.
  * Trunk: `Concatenate` $\to$ `MLPBlock (2)` $\to$ `Output`.
* **Caption & Text Claims:**
  * Caption (p. 55): PositionalEncoding uses Vaswani et al. (2017) sine transform. `MLPBlock (1a)` has shape `(2, 16, 32)`, `MLPBlock (1b)` has shape `(1, 16, 32)`, and `MLPBlock` (i.e., `(2)`) has shape `(64, 128, 128, 2)`. Total number of parameters is **`26498`**.
* **Plot-Read Observations (`read_file` on `page-55.png` + Exact Parameter Arithmetic):**
  * **Arithmetic Anomaly:** Counting Linear weights + biases for `(2,16,32) + (1,16,32) + (64,128,128,2)` yields `592 + 576 + 25,090 = 26,258` — **`240` parameters short** of `26,498`. The exact `240` gap equals `15 × 16`, proving `MLPBlock (1b)` takes a **`16`-dimensional** sinusoidal `PositionalEncoding` output `(16, 16, 32)` (`816` params) rather than scalar `(1, 16, 32)`, which sums to `592 + 816 + 25,090 = 26,498` **exactly**.
* **Scientific Claim:** Documents the non-residual MLP architecture used for 2D (and scaled for Gaussian) drift-matching experiments.

---

## Figure 10: Full 8-Dataset 2D Toy Grid Across DSB Iterations (`fig/*/im/*.png`)

* **PDF Location:** Appendix J.1, p. 56 (`main.tex` L4807–4845, `\label{fig:ipf_iteration}`).
* **Layout & Axes:** 4 rows (`Iter 1`, `Iter 3`, `Iter 5`, `Iter 20`) × 8 columns (left to right: `circle`, `scurve`, `8gaussians`, `mixture` [2 Gaussians], `checker`, `moon`, `swiss`, `pinwheel`) = 32 scatter plots (`[-15, 15]^2` range visible on small axes).
* **Caption & Text Claims:** Rows correspond to DSB iterations `1`, `3`, `5`, and `20`.
* **Plot-Read Observations (`read_file` on `page-56.png` + `main.tex` L4833–4840):**
  * **Caption-vs-asset mismatch (same as Fig. 3):** In Row 4 (claimed `iteration 20`), Columns 1–2 (`circle_gaussian_adaptive`, `scurve`) actually load **`9999_backward_15_registration_19.png`** (**Iteration 15**), while Columns 3–8 load `9999_backward_20_registration_19.png` (Iteration 20). Eight of the 32 files are reused directly from Figure 3.
  * Across all 8 datasets, Row 1 (`Iter 1`) shows blurred clouds; by Row 3 (`Iter 5`), global shapes emerge; by Row 4 (`Iter 15/20`), `circle`, `scurve`, `mixture`, `moon`, `swiss`, and `pinwheel` are crisp, while `checker` (col 5) remains noticeably noisy/fuzzy at grid boundaries and `8gaussians` (col 3) retains thin inter-mode bridge scatter.
* **Scientific Claim:** Demonstrates broad 2D density-estimation convergence across 8 canonical toy manifolds/mixtures over 1–20 DSB iterations.

---

## Figure 11: Prior Variance Sensitivity on 2D Concentric Circles (`fig/circle_gaussian_{non_,}adaptive/im/*.png`)

* **PDF Location:** Appendix J.1, p. 56 (`main.tex` L4855–4868, `\label{fig:effect_init_figure}`).
* **Layout & Axes:** 4 scatter plots (`[-15, 15]^2`): `(a) p_prior` ($\sigma^2 = 5$), `(b) DSB iteration 5` ($\sigma^2 = 5$), `(c) p_prior` ($\sigma^2 \approx \sigma_{\mathrm{data}}^2$), `(d) DSB iteration 5` ($\sigma^2 \approx \sigma_{\mathrm{data}}^2$).
* **Caption & Text Claims:** Small prior variance ($\sigma^2 = 5$) causes slow DSB convergence; matching $\sigma^2 \approx \sigma_{\mathrm{data}}^2$ produces more sample diversity in fewer iterations (supporting Technique 4).
* **Plot-Read Observations (`read_file` on `page-56.png` + `main.tex` L4856–4860):**
  * **Asset mismatch in Panel (a):** Panel `(a)` labeled `$p_{\mathrm{prior}}$` actually loads `circle_gaussian_non_adaptive/im/9999_backward_1_registration_19.png` (**DSB Iteration 1 output at $t=0$**, not $p_{\mathrm{prior}}$), whereas Panel `(c)` loads `circle_gaussian_adaptive/im/9999_backward_1_registration_1.png` (step `1`, near $p_{\mathrm{prior}}$).
  * Visually, Panel `(b)` collapses almost entirely onto the inner ring (only ~15 scattered points near the outer ring), whereas Panel `(d)` cleanly recovers both concentric rings by iteration 5.
* **Scientific Claim:** Empirically justifies Technique 4 (choosing prior variance $\ge \sigma_{\mathrm{data}}^2$ to avoid slow mode discovery / inner-mode collapse).

---

## Figure 12: Failure Mode of DSB for Low Discretization $N = 2$ (`fig/failure.png`)

* **PDF Location:** Appendix J.1, p. 57 (`main.tex` L4871–4879, `\label{fig:failure}`).
* **Layout & Axes:** Single 2D scatter plot (`[-15, 15]^2`; raw PNG title `IPFP iteration: 3` cropped off in compiled PDF via `trim=0 0 0 0.6cm`).
* **Caption & Text Claims:** Failure of DSB for low $N$: DSB iteration `3` with $N = 2$ and `30,000` training steps per DSB iteration; results deteriorate significantly after `5` iterations. Appendix J.1 prose (p. 55) cites Figure 12 while discussing why $N = 1$ fails compared to $N = 10$.
* **Plot-Read Observations (`read_file` on `page-57.png` & raw `fig/failure.png`):**
  * Shows a distorted figure-eight / filled double-lobe cloud on the S-curve domain rather than a thin 1D S-curve manifold, illustrating severe discretization and neural approximation error when $N$ is too small ($N = 2$).
  * Note slight text-vs-caption drift: prose discusses $N = 1$, whereas Figure 12 plots $N = 2$ (and mentions deterioration after 5 iterations without showing iteration $> 5$).
* **Scientific Claim:** Establishes that DSB cannot be pushed down to $N = 1$–$2$ steps without severe manifold degradation and iterative instability.

---

## Figure 13: MNIST Latent-Space Linear Interpolation (`fig/interp/7_000*.jpg`)

* **PDF Location:** Appendix J.2, p. 57 (`main.tex` L4954–4969, `\label{fig:interpolation}`).
* **Layout:** 11 horizontal $28 \times 28$ grayscale MNIST digits (`7_00000.jpg` through `7_00019.jpg`, stride 2 plus final frame `19`).
* **Caption & Text Claims:** Linear interpolation $X_N^\lambda = (1-\lambda) X_N^0 + \lambda X_N^1$ ($\lambda \in [0, 1]$) with fixed sampling Gaussian noise $\{Z_k\}$ for deterministic decoding.
* **Plot-Read Observations (`read_file` on `page-57.png`):**
  * Smoothly morphs a handwritten `8` (frames 1–3) through `4` (frames 4–7) into `9` (frames 8–11) with clean, sharp strokes throughout.
* **Scientific Claim:** Demonstrates smooth semantic latent-space interpolation under fixed-noise DSB sampling.

---

## Figure 14: High-Quality MNIST Samples (`fig/original.png`, `fig/high_quality_mnist.png`)

* **PDF Location:** Appendix J.2, p. 58 (`main.tex` L4978–4990, `\label{fig:high_quality}`).
* **Layout:** Side-by-side $10 \times 10$ grayscale MNIST grids (`100` digits each): original dataset (left) vs generated samples after `12` DSB iterations (right).
* **Caption & Text Claims:** Uses baseline MNIST setup modified to $N = 30$ steps (vs $10$), $15 \times 10^3$ training iterations (vs $5 \times 10^3$), and cache size $M = 500$ (note: baseline text on p. 56 states $5 \times 10^4$ samples in cache — a 100× discrepancy in reported cache size wording).
* **Plot-Read Observations (`read_file` on `page-58.png`):**
  * Generated digits (right) are visually very crisp and closely comparable in stroke sharpness and diversity to the original MNIST grid (left), with only ~3–4 mildly ambiguous glyphs out of 100. No FID is reported for this $N = 30$ configuration.
* **Scientific Claim:** Shows high visual fidelity on MNIST when scaling DSB to $N = 30$ steps and 15k training iterations per IPF stage.

---

## Figure 15: CelebA Latent-Space Temperature Scaling (`fig/temperature/im_grid_49_ratio_{0,2,10}.png`)

* **PDF Location:** Appendix J.2, p. 58 (`main.tex` L4997–5008, `\label{fig:temperature}`).
* **Layout:** 3 horizontal $8 \times 8$ CelebA $32 \times 32$ grids (`ratio_0`, `ratio_2`, `ratio_10`).
* **Caption & Text Claims:** Temperature scaling in the latent space with fixed sampling noise for deterministic mapping. Exact temperature / scaling parameter values corresponding to the 3 panels are **never stated** in the caption or text.
* **Plot-Read Observations (`read_file` on `page-58.png`):**
  * Moving left (`ratio_0`) to right (`ratio_10`), images shift from bright, high-contrast/saturated portraits (some near-overexposed) to darker, lower-contrast, more homogeneous average-looking faces (consistent with reducing prior temperature / variance).
* **Scientific Claim:** Qualitative demonstration of temperature control in DSB's prior latent space.

---

## Figure 16: CelebA Latent-Space Exploration via OU Process (`fig/im_grid_49_ratio_{0,13,36,86}.png`)

* **PDF Location:** Appendix J.2, p. 58 (`main.tex` L5016–5032, `\label{fig:ornstein_ulhenbeck}`).
* **Layout:** 4 horizontal $8 \times 8$ CelebA $32 \times 32$ grids sampled from an Ornstein–Uhlenbeck trajectory targeting $p_{\mathrm{prior}}$ at $t = 0, 1.3, 3.6, 8.6$ (note caption typos: *"a Ornstein-Ulhenbeck"* and *"From left to right to right"*).
* **Plot-Read Observations (`read_file` on `page-58.png`):**
  * Each grid position evolves smoothly across the 4 frames into a new identity/pose/lighting while remaining a plausible face throughout.
* **Scientific Claim:** Qualitative verification that DSB's prior-to-data map is continuous across latent OU trajectories.

---

## Figure 17: MNIST $\to$ EMNIST Dataset Interpolation (`fig/mnist_to_emnist/im_grid_{0,10,20,29}.png`)

* **PDF Location:** Appendix J.3, p. 59 (`main.tex` L5055–5070, `\label{fig:transport_mnist}`).
* **Layout:** 4 horizontal $10 \times 10$ grayscale grids (`100` samples each) at $t = 0, 0.4, 1.25, 1.5$ (Iteration 10, $T = 1.5$, $N = 30$; caption typo: *"30 diffusions steps"*).
* **Caption & Text Claims:** Reverse direction of Figure 7 Row 2: transports MNIST digits (left) into a 5-letter (upper + lower case = 10 classes) EMNIST subset (right), initialized from a Gaussian-prior DSB reference model.
* **Plot-Read Observations (`read_file` on `page-59.png`):**
  * Clean MNIST digits at `t=0` add mild intermediate noise at `t=0.4` and resolve into recognizable upper/lower-case letters (`A/a–E/e`) at `t=1.5` (with a few residual digit-like shapes, e.g., `0`/`1` remaining close to `O`/`l` or `a`/`d`).
* **Scientific Claim:** Confirms bidirectional image-domain transport (digits $\to$ letters) using the same learned Schrödinger Bridge.

---

## Figure 18: Additional 2D Dataset Interpolations (`fig/{circle_scurve,moon_scurve}/30000_{backward,forward}_9_registration_*.png`)

* **PDF Location:** Appendix J.3, p. 59 (`main.tex` L5075–5107, `\label{fig:2d_interp}`).
* **Layout & Axes:** 3 rows × 4 snapshots (`[-15, 15]^2`, `registration_{0, 15, 30, 49}`, Iteration 9, $N = 50$):
  * Row 1 (`circle_scurve`, `backward_9`): Concentric circles $\to$ S-curve.
  * Row 2 (`moon_scurve`, `backward_9`): Two moons $\to$ S-curve.
  * Row 3 (`moon_scurve`, `forward_9`): S-curve $\to$ Two moons (exact forward/reverse pair of Row 2).
* **Caption & Text Claims:** Dataset interpolation (DSB iteration 9); left to right: **$t = 0, 0.15, 0.30, 0.5$** ($T = 0.5$, contradicting Figure 7 Row 1's $T = 1$ at $N = 50$!).
* **Plot-Read Observations (`read_file` on `page-59.png`):**
  * All three rows display smooth, mass-preserving geometric deformations between disconnected/curved 2D manifolds; note filenames carry `30000_` prefix (indicating `30,000` training steps per DSB iteration rather than Appendix J.1's `10,000`!).
* **Scientific Claim:** Demonstrates bidirectional optimal-transport interpolation across multiple non-Gaussian 2D manifold pairs.

---

## Commented-Out & Unused Assets in arXiv Source (`src/`)

1. **Commented-Out Figure Layout (`main.tex` L1003–1027):** Earlier draft nesting Figures 5 and 6 inside one minipage (`mnist_12_b1_5000.png`, `mnist_12_b8_5000.png`, `fid.png`), plus commented-out VAE latent-space prose at `main.tex` L997.
2. **Unused Image Files (37 files on disk):**
   * `fig/vae_backward_1_long/train_m_it_9.png` and `fig/vae_backward_20_short/train_m_it_9.png`: Uncompiled VAE latent-space MNIST coverage scatter plots referenced only in the commented-out sentence at `main.tex` L997.
   * `mnist_to_emnist/im_grid_{0..29,first,final}.png` (32 files): Full 30-step trajectory frames of the MNIST $\to$ EMNIST bridge (a separate top-level copy outside `fig/mnist_to_emnist/`).
   * `Tex_arxiv_6/fig/swiss/im/9999_backward_1_registration_19.png` (1 file): Stray archive artifact from an earlier draft directory (`Tex_arxiv_6`).
   * `image/000001.jpg`, `image/normal_sample.png`, and `image/tikz.tex`: Unused CelebA-to-Gaussian conceptual diagram draft.
