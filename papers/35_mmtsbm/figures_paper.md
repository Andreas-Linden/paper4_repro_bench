# Figures Inventory — Paper #35: MMtSBM (`arXiv:2510.01894v3`)

**Source:** Local arXiv `2510.01894v3.pdf` (23 pages) and `src/figures/` (34 PNG image assets total).  
**Epistemic boundary:** All captions, text claims, visual inspections, and pixel-calibrated plot-read values are extracted strictly from local paper files (`2510.01894v3.pdf`, `src/main.tex`, and `src/figures/**/*.png`). No external repository or web resource was consulted.

---

## Summary Table of All 8 Compiled Figures (Covering 34 Unique PNG Assets / 34 `\includegraphics` Calls; 0 Unused Assets)

| Compiled Figure | Source PNG File(s) (`src/figures/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `epoch_crossing_total.png` (1 file, 1070×1034 px) | p. 6 | `fig:crossing_mixture` | 2D toy trajectory snapshots & drift quiver (epoch 0 vs epoch 5) | Compiled |
| **Figure 2** | `{mean,variance,covariance}_evolution_50d.png` (3 files, ~1286×985 px) | p. 7 | `fig:gaussian-evolution` | **Empirical line plots**: 50D Gaussian mean, variance, covariance vs IMFF iteration `0..29` | Compiled |
| **Figure 3** | `mnist_images/frame_{0,75,150,225,300,375,450,525,600}.png` (9 files, 600×600 px) | p. 8 | `fig:mnist` | Qualitative MNIST backward digit-morphing video (`t = 4 .. 0`) | Compiled |
| **Figure 4** | `biotine_images/true/{A_13..F_14}_time_{1,4,7,10,13,16,19}_*.png` (7 files) | p. 8 | `fig:biotine_true` | Ground-truth unpaired Biotine fluorescence microscopy examples (`t = 0..6`) | Compiled |
| **Figure 5** | `biotine_images/gen/frame_{0,100,200,300,400,500,600}.png` (7 files, 618×618 px) | p. 9 | `fig:biotine_gen` | Qualitative generated Biotine video (`t = 0..6`, forward) | Compiled |
| **Figure 6** | `kth_actions_images/vidcell_000{0..4}.png` (5 files, 160×120 px) | p. 9 | `fig:kth_gen` | Qualitative generated KTH Actions video (`t = 0..4`, forward) | Compiled |
| **Figure 7** | `pot.png` (1 file, 788×776 px) | p. 16 | `fig:pot_exact_ot` | Empirical pairwise OT proxy coupling via POT (2D Gaussian mixtures) | Compiled |
| **Figure 8** | `moons_8gaussian_epoch_conv.png` (1 file, 1206×420 px) | p. 16 | `fig:moons_8gaussian` | 2D Moons & 8-Gaussians third-target marginal fitting & drift quiver | Compiled |

*Unused assets:* None (`34 / 34` PNG files under `src/figures/` are referenced in `main.tex` and compiled into the PDF).

---

## Figure 1: 2D Gaussian Mixture Crossing vs. Rectification (`epoch_crossing_total.png`)

* **PDF Location:** Section 4.1, p. 6 (`main.tex` L548–553, `\label{fig:crossing_mixture}`).
* **Layout & Axes:** 2 rows × 4 columns (no numeric axis ticks or axis labels). Top row = `epoch 0` (warmup / noisy flow matching); Bottom row = `epoch 5` (after MMtSBM training). Columns left-to-right = snapshots at times `t = (0, 0.5, 1, 1.3)` for true marginals at `(t_0, t_1, t_2) = (0, 1, 2)`.
* **Plotted Datasets / Models:** Synthetic 2D 3-marginal 2-component Gaussian mixture (`MMtSBM` epoch 0 vs epoch 5).
* **Caption & Text Claims:**
  * Caption (p. 6): Order of 3 true marginals is dark blue (`t_0`), red (`t_1`), light blue (`t_2`); generated samples in green; background quiver plot is *"the learned score network"*.
  * Section 4.1 (p. 5–6): After warmup only (top row), transport maps mix Gaussian components creating intersecting trajectories; after MMtSBM SB phase (bottom row), trajectories no longer intersect and recover pure translations between components.
* **Plot-Read Observations (`read_file` on `page-06.png` & raw `epoch_crossing_total.png`):**
  * True marginal geometry: `t_0` (dark blue) = two vertically stacked Gaussian modes on the left; `t_1` (brown/red) = two vertically stacked modes shifted right; `t_2` (light blue) = two modes further separated vertically (top and bottom, horizontally aligned with `t_1`).
  * **Top row (`epoch 0`):** At `t = 0.5`, green points collapse vertically into a single merged column spanning both modes; at `t = 1.0`, green points hit the two `t_1` clusters with residual points in the gap; at `t = 1.3`, green points form a wide vertically smeared band between the two `t_1` clusters rather than cleanly splitting toward top/bottom `t_2`.
  * **Bottom row (`epoch 5`):** At `t = 0.5`, the two green clouds remain cleanly separated while moving horizontally right; at `t = 1.0`, they align with the two `t_1` clusters; at `t = 1.3`, the upper cloud moves cleanly upward toward top `t_2` and the lower cloud moves cleanly downward toward bottom `t_2`.
  * **Notable Omissions / Terminology:** Terminal marginal `t = 2.0` is **never plotted** (snapshots stop at `t = 1.3`); axis coordinates and $\sigma$ are omitted; caption calls the background quiver *"the learned score network"* even though MMtSBM parameterizes a **drift** network $v_\theta$, not score $\nabla \log p_t$.
* **Scientific Claim:** Visual proof-of-concept that IMFF rectifies crossing warmup trajectories into non-crossing pairwise-optimal translations in 2D.

---

## Figure 2: 50D Multi-Marginal Gaussian Moment Evolution (`{mean,variance,covariance}_evolution_50d.png`)

* **PDF Location:** Section 4.3, p. 7 (`main.tex` L583–590, `\label{fig:gaussian-evolution}`).
* **Layout & Axes:** 3 side-by-side line plots, X-axis = `Iteration` (`0` to `29`, tick labels `0, 10, 20, 30`):
  1. Left (`mean_evolution_50d.png`): `Evolution of Mean E[X_t]`, Y-axis `[-0.5, 0.5]` (`E[X_0]` blue, `E[X_1]` green, `E[X_2]` red, `E[X_3]` purple; dashed theoretical lines at `+0.1` and `-0.1`).
  2. Center (`variance_evolution_50d.png`): `Evolution of Variance Var[X_t]`, Y-axis `[0.8, 1.2]` (`Var[X_0]` blue, `Var[X_1]` green, `Var[X_2]` red, `Var[X_3]` purple; dashed theoretical line at `1.0`).
  3. Right (`covariance_evolution_50d.png`): `Evolution of Covariance`, Y-axis `[0.5, 0.8]` (`Cov(X_0, X_1)` blue, `Cov(X_1, X_2)` green, `Cov(X_2, X_3)` red; dashed theoretical line).
* **Plotted Datasets / Models:** Synthetic 50D 4-marginal alternating Gaussian ($\mu_0 = \mathcal{N}(-0.1 \mathbf{1}_{50}, I_{50}), \mu_1 = \mathcal{N}(+0.1 \mathbf{1}_{50}, I_{50}), \mu_2 = \mathcal{N}(-0.1 \mathbf{1}_{50}, I_{50}), \mu_3 = \mathcal{N}(+0.1 \mathbf{1}_{50}, I_{50})$); `MMtSBM` only vs theoretical pairwise SB dashed lines.
* **Caption & Text Claims:**
  * Caption (p. 7): Evolution of mean, variance, and covariance in the multi-marginal 50d Gaussian case; dashed lines are theoretical values.
  * Section 4.3 (p. 7): Mean converges rapidly to `±0.1` across all 4 marginals; variance is slightly harder to match as interior marginals tend to overestimate standard deviation; covariance converges after warmup and remains stable across all three transitions.
* **Plot-Read Observations (`read_file` on raw PNGs + Pixel-Calibrated Curve Extraction):**
  * **Mean (`mean_evolution_50d.png`):**
    * `E[X_0]` (blue): flat at **`-0.102`** (`[-0.106, -0.094]`) across all iterations (prescribed `-0.10`).
    * `E[X_1]` (green) & `E[X_3]` (purple): track **`+0.099`** (`[0.082, 0.108]`) and **`+0.091`** (`[0.085, 0.106]`) (prescribed `+0.10`).
    * **`E[X_2]` (red) systematic bias:** Sits visibly *above* `-0.10` throughout all 30 iterations at mean **`-0.085`** (`[-0.089, -0.078]`, ending `-0.086` at iter 29), never converging onto the `-0.10` dashed line.
  * **Variance (`variance_evolution_50d.png`):**
    * `Var[X_0]` (blue): flat at **`1.009`** (finite-sample initial draw slightly above `1.000`).
    * `Var[X_3]` (purple): starts at **`0.982`** (iter 0), converges cleanly onto **`1.002`** (`[0.994, 1.009]`, iter 1–29).
    * **Persistent interior-marginal inflation:** `Var[X_1]` (green) starts at `1.005` (iter 0), jumps to `1.037` (iter 1) and stays elevated at **`1.036–1.061`** (mean **`1.049`**, iter 29 = `1.051`); `Var[X_2]` (red) starts at `1.009` (iter 0), jumps to `1.030` (iter 1) and stays elevated at **`1.029–1.055`** (mean **`1.040`**, iter 29 = `1.041`). Neither interior marginal shows downward convergence back to `1.000` over 30 outer iterations.
  * **Covariance (`covariance_evolution_50d.png`):**
    * Dashed theoretical horizontal line sits at **`0.619`** (matching exact Bunne et al. closed-form pairwise Gaussian SB covariance $(\sqrt{5}-1)/2 = 0.61803$ for $\Sigma_0 = \Sigma_1 = I, \sigma = 1, \Delta t = 1$ — implicitly identifying $\sigma = 1.0$, which is unstated in the text!).
    * At Iteration `0` (warmup), covariances start below theory: `Cov(X_0, X_1) ≈ 0.559`, `Cov(X_1, X_2) ≈ 0.591`, `Cov(X_2, X_3) ≈ 0.586`.
    * From Iteration `1` through `29`, all three transitions track the dashed theoretical line tightly: means **`0.618`, `0.620`, `0.619`** (range `[0.602, 0.625]`).
* **Scientific Claim:** Demonstrates 50D multi-marginal scalability of IMFF, recovering theoretical pairwise-SB covariances after 1–2 IMFF iterations while exhibiting ~4–6% variance inflation on interior marginals.

---

## Figure 3: MNIST Backward Digit-Morphing Video (`mnist_images/frame_{0..600}.png`)

* **PDF Location:** Section 4.5.1, p. 8 (`main.tex` L709–722, `\label{fig:mnist}`).
* **Layout & Axes:** 9 grayscale `28×28` digit frames arranged in 2 rows (5 top, 4 bottom), cropped from `600×600` matplotlib plots whose hidden titles read `MNIST Trajectoire - Step {0, 75, 150, 225, 300, 375, 450, 525, 600}/600` (`trim=2cm 2cm 2cm 2.4cm`).
* **Plotted Datasets / Models:** MNIST digits `4, 3, 2, 1, 0` (`d = 784`); `MMtSBM` only (no baselines, no quantitative metrics).
* **Caption & Text Claims:**
  * Section 4.5.1 (p. 8): Transporting digits in decreasing order `4 → 3 → 2 → 1 → 0`; claims clear digit morphing reusing pixel structures (e.g., top of `3` to form top of `2`).
  * Caption (p. 8): Backward direction starting from a test-set image, shown at `t = 4, 3.5, 3, 2.5, 2, 1.5, 1, 0.5, 0`.
* **Plot-Read Observations (`read_file` on `page-08.png` & raw `frame_{375,450,525,600}.png`):**
  * `Step 0` (`t=4`): Crisp digit **`4`**.
  * `Step 75` (`t=3.5`): Noisy transition between `4` and `3`.
  * `Step 150` (`t=3`): Crisp digit **`3`**.
  * `Step 225` (`t=2.5`): Noisy transition reusing upper curve of `3`.
  * `Step 300` (`t=2`): Crisp digit **`2`**.
  * `Step 375` (`t=1.5`): Upper hook of `2` fades into a curved stroke with a lower-right tail.
  * **CRITICAL VISUAL FAILURE AT `t = 1, 0.5, 0` (`Steps 450, 525, 600`):**
    * `Step 450` (`t=1`): Does not form a standard digit `1`; renders a slanted curved hook resembling an open `C` or lowercase `c`/`L`.
    * `Step 525` (`t=0.5`) and **`Step 600` (`t=0`)**: Visually almost unchanged from `Step 450` (`t=1`) — **fails to close into a digit `0`!** The final frame (`t=0`) remains an open `C`-shaped crescent with noisy background speckles, directly contradicting the claim of completing `4 → 3 → 2 → 1 → 0` morphing.
* **Scientific Claim:** Qualitative demonstration of pixel-space multi-marginal OT morphing on 784D MNIST (though visual inspection reveals the `2 → 1 → 0` tail stalls in an open crescent rather than reaching `0`).

---

## Figure 4: Ground-Truth Unpaired Biotine Cell Culture Examples (`biotine_images/true/*.png`)

* **PDF Location:** Section 4.5.2, p. 8 (`main.tex` L723–734, `\label{fig:biotine_true}`).
* **Layout & Axes:** 7 RGB `128×128` fluorescence microscopy patches (4 top, 3 bottom) from different cells/fields at marginal times `t = 0, 1, 2, 3, 4, 5, 6`. Source filenames reveal original time indices `time_1, time_4, time_7, time_10, time_13, time_16, time_19` across distinct fields/wells (`A_13_fld_1`, `A_13_fld_2`, `D_13_fld_3`, `E_13_fld_1`, `I_13_fld_1`, `A_13_fld_2`, `F_14_fld_2`).
* **Plotted Datasets / Models:** In-house proprietary Biotine A549 fluorescence microscopy dataset (ground truth only).
* **Caption & Text Claims:** Ground truth unpaired examples at training marginal times `t = 0..6`, exhibiting progressive cytoplasmic GFP (green) fluorescence loss over 90 minutes.
* **Plot-Read Observations (`read_file` on `page-08.png`):**
  * Each panel displays completely different cell layouts (confirming unpaired snapshots). Bright uniform green cytoplasm at `t=0, 1` visibly dims and becomes darker/punctate across `t=2..6`, leaving orange/red nuclei more prominent against darker backgrounds.
* **Scientific Claim:** Illustrates the real unpaired biological dynamic (cytoplasmic green fluorescence loss) that MMtSBM must recover without paired cell trajectories.

---

## Figure 5: Generated Biotine Cell Culture Video (`biotine_images/gen/frame_{0..600}.png`)

* **PDF Location:** Section 4.5.2, p. 9 (`main.tex` L735–746, `\label{fig:biotine_gen}`).
* **Layout & Axes:** 7 RGB patches (`frame_0, frame_100, frame_200, frame_300, frame_400, frame_500, frame_600`, 100 SDE/ODE steps per unit interval across 6 intervals) arranged 4 top, 3 bottom.
* **Plotted Datasets / Models:** In-house proprietary Biotine dataset (`3×128×128 = 49,152`); `MMtSBM` forward trajectory starting from a test-set image at `t = 0` (no baseline comparisons).
* **Caption & Text Claims:** Top-left is a true test starting image; remaining 6 frames are generated every `Δt = 1`. Claims cell positions remain mostly static (minimal pixel-space transport) while reproducing cytoplasmic green fluorescence loss.
* **Plot-Read Observations (`read_file` on `page-09.png` & raw `frame_0.png`, `frame_600.png`):**
  * Cell nuclei (orange/red blobs) remain fixed in the exact same spatial positions from `frame_0` through `frame_600`.
  * Cytoplasmic green fluorescence progressively dims across `frame_100..frame_600`, except the top-right cell which remains brightly green through `frame_600`, and mild coarse pixelation/noise accumulates at `frame_500–600` (consistent with Table 5 KID rising monotonically from `11.1` at `t=1` to `27.7` at `t=6`).
* **Scientific Claim:** Demonstrates pixel-space scaling to `d = 49,152` across 7 marginals, preserving cell identity while modeling biological fluorescence decay.

---

## Figure 6: Generated KTH Actions Video (`kth_actions_images/vidcell_000{0..4}.png`)

* **PDF Location:** Section 4.5.3, p. 9 (`main.tex` L768–777, `\label{fig:kth_gen}`).
* **Layout & Axes:** 5 grayscale `160×120` frames arranged 3 top, 2 bottom (`t = 0, 1, 2, 3, 4`).
* **Plotted Datasets / Models:** KTH Actions (`running`, `jogging`, `walking`, flipped right-to-left, `1×160×120 = 19,200`, `N = 5`); `MMtSBM` forward trajectory only (zero baselines, zero quantitative metrics).
* **Caption & Text Claims:** Top-left (`t=0`) is a true test starting image; remaining 4 frames generated every `Δt = 1`. Claims MMtSBM learns global right-to-left human motion from purely unpaired snapshots, noting limited visual quality due to small dataset size (`1,200` videos) and compute budget.
* **Plot-Read Observations (`read_file` on `page-09.png` & raw `vidcell_0000.png`, `vidcell_0004.png`):**
  * `vidcell_0000.png` (`t=0`, true starting frame): Nearly pure white/bright textured outdoor ground with only a tiny dark sliver at the far top-right edge (`x ≈ 158–160`).
  * `vidcell_0001.png` (`t=1`): Background suddenly shifts much darker medium-grey; a blurred dark silhouette enters from the right edge.
  * `vidcell_0002.png` (`t=2`): Blurry, distorted dark silhouette positioned right-of-center against uniform grey noise.
  * `vidcell_0003.png` (`t=3`): Blurry silhouette shifts left-of-center.
  * `vidcell_0004.png` (`t=4`): Person has exited frame, leaving a uniform flat-grey grainy empty background (starkly mismatched in luminance vs `t=0` white frame).
* **Scientific Claim:** Proof-of-concept that unpaired multi-marginal SB can capture coarse non-static right-to-left translation in `19,200`-dim video space, albeit with severe visual artifacts and luminance drift.

---

## Figure 7: Empirical Pairwise OT Proxy Plan via POT (`pot.png`)

* **PDF Location:** Appendix A.5.1, p. 16 (`main.tex` L1044–1049, `\label{fig:pot_exact_ot}`).
* **Layout & Axes:** Single 2D scatter + line-segment plot with axis ticks present on borders but **all numeric tick labels cropped/omitted**. Legend: `Mixture 1` (purple), `Mixture 2` (green), `Mixture 3` (red).
* **Plotted Datasets / Models:** Synthetic 2D 3-marginal 2-Gaussian mixtures; empirical pairwise exact OT computed with `POT` (black segments `Mixture 1 → Mixture 2`, red segments `Mixture 2 → Mixture 3`).
* **Caption & Text Claims:** Empirical OT plan between each pair of adjacent marginals; text claims *"Note that the true multi-marginal transport plan remains unknown even in this simple Gaussian mixture setting."*
* **Plot-Read Observations (`read_file` on `pot.png`):**
  * Shows upper purple cluster transporting horizontally (black lines) solely to upper green cluster, which then transports vertically upward (red lines) solely to top red cluster (with 1–2 rare empirical finite-sample outliers crossing vertically in red); lower purple cluster maps horizontally to lower green cluster and vertically downward to bottom red cluster.
  * *Theoretical note:* Because the paper's reference process $\mathbb{Q}$ is Markovian Brownian motion, the exact MMSB static coupling IS in fact the Markov gluing of pairwise SBs (contradicting the text's claim that the multi-marginal plan is fundamentally distinct/unknown).
* **Scientific Claim:** Visual reference showing non-crossing pairwise-OT cluster assignments matching Figure 1's epoch-5 MMtSBM transport.

---

## Figure 8: 2D Moons and 8-Gaussians Third-Target Marginal Fitting (`moons_8gaussian_epoch_conv.png`)

* **PDF Location:** Appendix A.5.2, p. 16 (`main.tex` L1056–1061, `\label{fig:moons_8gaussian}`).
* **Layout & Axes:** Two side-by-side 2D scatter + drift quiver panels without axis ticks or coordinates: Left = `Moons`, Right = `8-Gaussians`. Blue arrows = drift direction; background heatmap = vector field magnitude; green dots = generated moving samples; pink cloud = intermediate Gaussian marginal (`t = 2`).
* **Plotted Datasets / Models:** 2D `N = 4` alternating `Moons` (`N → Moons → N → Moons`) and `8-Gaussians` (`N → 8Gaussians → N → 8Gaussians`); `MMtSBM` only.
* **Caption & Text Claims:** *"Third marginal fitting for the moons and 8-Gaussian trajectories"* (referring to the 3rd *target* marginal `t_3 = 3`, i.e., the 4th marginal overall).
* **Plot-Read Observations (`read_file` on `moons_8gaussian_epoch_conv.png`):**
  * **Left (`Moons`):** Two dense green crescent clouds overlapping substantially in the middle with visible pink/red background samples underneath, making the inter-moon separation relatively noisy/blobby.
  * **Right (`8-Gaussians`):** Eight well-separated green circular clusters arranged symmetrically around the central pink Gaussian (`t = 2`), with radial blue drift arrows pointing cleanly outward into the 8 modes.
* **Scientific Claim:** Qualitative visual supplement to Table 1 showing MMtSBM recovers multi-modal target distributions after 3 sequential transitions.
