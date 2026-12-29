# Figures Inventory — Paper #21: PaD-TS (`arXiv:2501.00910v1`)

**Source:** Local arXiv `2501.00910v1.pdf` (15 pages) and `tex_src/pics/` (8 PDF figure assets total).  
**Epistemic boundary:** All captions, text claims, and plot-read observations are extracted strictly from the local paper files (`2501.00910v1.pdf`, `tex_src/PaD-TS-Arxiv.tex`, and `tex_src/pics/*.pdf`). No external repository or web resource was consulted.

---

## Summary Table of All 8 Image Files (8 Compiled Figures, 0 Unused Assets)

| Compiled Figure | Asset File (`tex_src/pics/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `CC_dist.pdf` | p. 1 | `Fig:CC_dist` | Empirical 2×2 histogram (Energy outside vs. kitchen temp CC) | Compiled |
| **Figure 2** | `Model2.pdf` | p. 5 | `Fig:model` | Architecture schematic (PaD-TS dual-channel diffusion model) | Compiled |
| **Figure 3** | `TSN_sine.pdf` | p. 6 | `figtsn-1` | Empirical 2×2 t-SNE scatter (CC values: Sines & Stocks) | Compiled |
| **Figure 4** | `TSN.pdf` | p. 6 | `figtsn` | Empirical 2×2 t-SNE scatter (CC values: Energy) | Compiled |
| **Figure 5** | `ablation.pdf` | p. 8 | `Fig:ablation` | Empirical dual-Y line chart ($\alpha$ ablation on Energy: VDS & FDDS) | Compiled |
| **Figure 6** | `DiT.pdf` | p. 12 (App. B) | `Fig:DiT` | Architecture schematic (single DiT block with adaLN-Zero) | Compiled |
| **Figure 7** | `TSN_VD.pdf` | p. 14 (App. D) | `Fig:TSN_VD` | Empirical 1×4 t-SNE scatter (per-dimension avg. values: Energy) | Compiled |
| **Figure 8** | `VD.pdf` | p. 14 (App. D) | `Fig:VD` | Empirical 1×4 1D KDE curves (per-dimension avg. values: Energy) | Compiled |

*(Every image file under `tex_src/pics/` is compiled into `2501.00910v1.pdf`; zero unused image assets exist.)*

---

## Figure 1: Cross-Correlation Distribution Histograms on Energy (`CC_dist.pdf`)

* **PDF Location:** Section 1 (Introduction), p. 1 (`PaD-TS-Arxiv.tex` L209–215, `\label{Fig:CC_dist}`).
* **Layout, Axes, Datasets & Models:** 2×2 overlaid histogram grid comparing `Original` (blue bars) vs. synthetic (orange bars; brown overlap) on the `Energy` dataset (outside temperature vs. kitchen temperature; sequence length not specified in caption, presumed 24).
  * Panels: Top-left `PaD-TS`, top-right `Diffusion-TS`, bottom-left `TimeVAE`, bottom-right `TimeGAN`.
  * X-axis: `CC Score`, range `[-1.00, 1.00]`, ticks every `0.25`.
  * Y-axis: `Density`, range `[0, 10]`, ticks every `2`.
* **Text & Caption Claims:**
  * Caption (p. 1): *"Histogram of CC distribution between the original and synthetic Energy datasets. The CC values are calculated between the outside temperature and kitchen temperature. PaD-TS (top left) best preserves such functional dependency distribution. Previous models tend to generate data points with a CC score close to 1 or -1, which leads to biases for downstream tasks."*
  * Main text (Section 1, p. 2): *"previous methods trust the model to estimate the CC distribution between them which fails to preserve the same distribution in generated TS."*
* **Plot-Read Observations (`read_file` on `CC_dist.pdf` & PDF p. 1):**
  * **Original (blue, identical across all 4 panels):** Strongly asymmetric U-shaped distribution with a primary peak near `CC ∈ [+0.95, +1.00]` reaching density `~3.2`, a modest secondary rise near `-0.95` reaching `~0.75`, and low flat density (`~0.2–0.3`) across `[-0.50, +0.50]`.
  * **PaD-TS (top-left):** Closely matches the `Original` histogram across the entire `[-1.0, +1.0]` interval, peaking at `~3.2` near `+0.95` (`~2.9` in the rightmost bin) and `~0.7` near `-0.95` with minimal mismatch.
  * **Diffusion-TS (top-right):** Exhibits an extreme spike at `+1.00` reaching density `~9.6` (~3× the original peak) and an elevated spike at `-1.00` reaching `~1.45` (~2× original), while under-representing the shoulder `[+0.50, +0.90]`.
  * **TimeVAE (bottom-left):** Exhibits a sharp spike at `+1.00` reaching `~8.0` and a spike at `-1.00` reaching `~1.9`, similarly under-representing `[+0.50, +0.90]`.
  * **TimeGAN (bottom-right):** **Contradicts the caption's blanket claim** that *"Previous models tend to generate data points with a CC score close to 1 or -1."* In the plot, `TimeGAN` actually **under-populates both extremes** (near-zero density below `-0.80`, and density drops to `~1.0` in the rightmost `+1.00` bin vs. `~2.5–3.2` for Original), while producing a **spurious broad hump across `[0.00, +0.60]` peaking near `+0.40` at density `~0.9–1.0`**. Only `Diffusion-TS` and `TimeVAE` exhibit the `±1` boundary spikes described by the caption.
* **Scientific Claim:** Visually motivates PaD-TS by illustrating pairwise cross-correlation distribution collapse/shift in baselines vs. faithful histogram alignment by PaD-TS on one selected feature pair of `Energy`.

---

## Figure 2: PaD-TS Model Architecture (`Model2.pdf`)

* **PDF Location:** Section 4 (Approach), p. 5 (`PaD-TS-Arxiv.tex` L393–398, `\label{Fig:model}`).
* **Layout & Components:** Non-empirical architecture schematic (no datasets or numeric axes).
* **Text & Caption Claims:**
  * Caption (p. 5): *"PaD-TS model architecture"*.
  * Main text (Section 4, p. 5): Input mini-batch $x \in \mathbb{R}^{b \times L \times F}$ is permuted into temporal-first $x_T \in \mathbb{R}^{b \times L \times F}$ and feature-first $x_D \in \mathbb{R}^{b \times F \times L}$. Each branch passes through a linear `Dense` layer (plus learned positional encoding `pos(x_T)` on the temporal branch only) → 1 vanilla Transformer `Encoder` → stacked `DiT` blocks conditioned on diffusion step embedding `t_emb` with residual skip connections (Eq. 15) → summed DiT outputs projected back by `Dense` layers and added to form $x_{\text{out}}$ (Eq. 16).
* **Plot-Read Observations (`read_file` on `Model2.pdf` & PDF p. 5):**
  * **Input & Output shape labels:** Input grid `X^t` is labeled `Dim: F x L` and output grid `X_out` is labeled `Dim: F x L` (not `L x F` as in Section 4 text $x \in \mathbb{R}^{b \times L \times F}$). No transpose/permute operations are drawn on either branch at input or output.
  * **Temporal Channel (top cyan block):** `X^t` → `Dense` → `+` (with `Positional Encoding` sine-wave icon) → `h_T` → `Encoder` → `H_T`.
  * **Cross-Dim Channel (middle lavender block):** `X^t` → `Dense` → `h_D` → `Encoder` → `H_D`.
  * **Diffusion Step Emb (bottom pink/lavender block):** Block `t` labeled **`Dim: 1 x H`** enters a schematic 2-layer fully connected network (3×3 green circular nodes) producing block `t_emb`, which splits into two curved lines feeding the temporal and cross-dim `DiTs` stacks. *(Note: labeling raw diffusion step `t` as `Dim: 1 x H` before the MLP implies an unshown initial sinusoidal/vector projection to dimension $H$, whereas prose only says `t_emb` is learned via dense layers.)*
  * **Generation (right blue block):** Two parallel stacks of **3 layered `DiTs` blocks** (matching Table 8 `Num of DiTs = 3`):
    * Temporal stack receives `H_T` and `t_emb`; three output arrows labeled `O^i_T` merge into a `+` node → `Dense`.
    * Cross-Dim stack receives `H_D` and `t_emb`; three output arrows labeled `O^i_D` merge into a `+` node → `Dense`.
    * Final `+` node sums both `Dense` outputs → `X_out`.
  * **Diagram-vs-Eq. (15) omission:** While the diagram explicitly draws the final sum across all DiT block outputs ($\sum_i O^i$, matching Eq. 16), it does **not** depict the inter-block residual skips (`O^0 + H` and `O^{i-1} + O^{i-2}`) written in Eq. (15).
* **Scientific Claim:** Illustrates the decoupled dual-channel (Temporal + Cross-Dim) Transformer-Encoder + DiT architecture designed to jointly capture temporal dynamics and cross-feature dependencies.

---

## Figure 3: t-SNE of Cross-Correlation Values on Sines and Stocks (`TSN_sine.pdf`)

* **PDF Location:** Section 5 (Experiments), p. 6 (`PaD-TS-Arxiv.tex` L498–504, `\label{figtsn-1}`).
* **Layout, Axes, Datasets & Models:** 2×2 t-SNE scatter grid (`Original` = red dots, synthetic = blue dots).
  * Rows: Top row `Sines`, bottom row `Stocks` (sequence length not stated in caption, presumed 24).
  * Columns: Left column `PaD-TS`, right column `Diffusion-TS` (`TimeGAN` and `TimeVAE` are **omitted**).
  * X- and Y-axes: Range `[-15, 15]` × `[-15, 15]`, ticks every `5`, no axis titles.
* **Text & Caption Claims:**
  * Caption (p. 6): *"t-SNE plots on the cross-correlation values between original data (red dots) and synthetic data (blue dots) on the Sines and Stocks dataset."*
  * Main text (Section 5, p. 7): *"As we can see in Figure 3 and 4, the t-SNE plot produced by PaD-TS shows the best alignment with that of the original data (red dots). This is consistent with Table 1, where the FDDS score of PaD-TS is significantly lower than the baselines."*
* **Plot-Read Observations (`read_file` on `TSN_sine.pdf` & PDF p. 6):**
  * **Independent t-SNE fits per panel:** Within the same dataset row, the red `Original` manifolds have distinct 2D geometries across left and right panels (e.g., `Sines` left vs. right are roughly mirrored horizontally; `Stocks` left forms an oval C-ring while `Stocks` right forms a pinched figure-8 / kidney shape). Thus, t-SNE was run separately per `(Original, Model)` pair rather than in a shared embedding space.
  * **Sines (top row):** Both `PaD-TS` and `Diffusion-TS` densely cover the red `Original` cloud within `X ∈ [-10, +10]`, `Y ∈ [-7, +8]`. `PaD-TS` exhibits slightly cleaner outer contours, whereas `Diffusion-TS` shows a handful of detached blue outlier dots above the upper boundary (e.g., near `(2, 8)` and `(-4, 7)`).
  * **Stocks (bottom row):** `PaD-TS` (bottom-left) shows fairly even intermixing of blue and red dots across the C-shaped manifold (with minor blue concentration along the outer rim and inner curl). `Diffusion-TS` (bottom-right) shows clear manifold segregation: dense blue bands concentrate along the outer right arc and lower-left lobe, leaving much of the central-left region predominantly red (`Original`) with sparse blue coverage — visually consistent with `Stocks` FDDS (`0.0588` vs. `0.1841` in Table 1).
  * **Typesetting clipping artifact:** In `2501.00910v1.pdf` (p. 6), the bottom-right panel overlaps the x-axis tick labels of the top-right panel (`-15` to `15`), leaving clipped upper fragments of tick digits visible along the horizontal border between the two right-hand panels (in `TSN_sine.pdf` itself, the top-right bottom tick labels are occluded by the lower-right frame).
* **Scientific Claim:** Qualitatively supports PaD-TS's lower FDDS scores over Diffusion-TS on `Sines` and `Stocks`.

---

## Figure 4: t-SNE of Cross-Correlation Values on Energy (`TSN.pdf`)

* **PDF Location:** Section 5 (Experiments), p. 6 (`PaD-TS-Arxiv.tex` L512–518, `\label{figtsn}`).
* **Layout, Axes, Datasets & Models:** 2×2 t-SNE scatter grid on `Energy` (`Original` = red dots, synthetic = blue dots; length presumed 24).
  * Panels: Top-left `PaD-TS`, top-right `Diffusion-TS`, bottom-left `TimeVAE`, bottom-right `TimeGAN`.
  * X- and Y-axes: Range `[-15, 15]` × `[-15, 15]`, ticks every `5`, no axis titles.
* **Text & Caption Claims:**
  * Caption (p. 6): *"t-SNE plots on the cross-correlation values between original data (red dots) and synthetic data (blue dots) on the Energy dataset."*
  * Main text (Section 5, p. 7) & Appendix D (p. 14): Claims PaD-TS shows the best alignment with original red dots, consistent with Table 1 FDDS.
* **Plot-Read Observations (`read_file` on `TSN.pdf` & PDF p. 6):**
  * **PaD-TS (top-left):** Dense, cohesive overlap of blue and red dots inside a roughly circular disk spanning `[-10, +10]` × `[-10, +10]`, with only narrow slivers of uncovered red along the extreme lower-left and right rims.
  * **Diffusion-TS (top-right):** Noticeably sparser, fragmented web of micro-clusters spanning roughly `[-12, +12]` × `[-12, +12]`, with many distinct exposed red patches across the interior and wider scatter.
  * **TimeVAE (bottom-left):** Red `Original` samples remain concentrated inside `[-8, +8]` × `[-8, +8]`, while blue `TimeVAE` samples spill outward into a wide peripheral halo extending to `[-12, +12]` × `[-12, +12]`.
  * **TimeGAN (bottom-right):** Severe distribution mismatch / mode separation — red `Original` samples occupy a dense central disk (`[-8, +8]` × `[-8, +8]`), while blue `TimeGAN` samples collapse into disconnected worm-like outer loops circling the exterior (`[-13, +13]` × `[-13, +13]`) with almost no interior overlap.
* **Scientific Claim:** Visually demonstrates that PaD-TS preserves the high-dimensional (28-feature, $\binom{28}{2} = 378$ pairs) cross-correlation manifold of `Energy` far more faithfully than Diffusion-TS, TimeVAE, and TimeGAN.

---

## Figure 5: Hyperparameter $\alpha$ Ablation on Energy (`ablation.pdf`)

* **PDF Location:** Section 5 (Ablation Study), p. 8 (`PaD-TS-Arxiv.tex` L646–651, `\label{Fig:ablation}`).
* **Layout, Axes, Datasets & Models:** Dual-Y-axis line plot for `PaD-TS` on `Energy` (sequence length presumed 24).
  * **X-axis (`Alpha`):** 6 discrete tick labels (`0.0`, `0.0005`, `0.001`, `0.005`, `0.01`, `0.05`) plotted at **uniform categorical horizontal spacing** (~83.6 px per step in the 640×480 raster), NOT a linear or logarithmic numerical axis!
  * **Left Y-axis (red, `VDS Value`):** Ticks `0.0020`, `0.0025`, `0.0030`, `0.0035`, `0.0040`, `0.0045` (visible span `~0.0017–0.0048`).
  * **Right Y-axis (blue, `FDDS Value`):** Ticks `0.02`, `0.03`, `0.04`, `0.05`, `0.06`, `0.07`, `0.08` (visible span `~0.020–0.084`).
* **Text & Caption Claims:**
  * Caption (p. 8): *"Ablation study on $\alpha$ and Energy dataset. The blue and red curves resp. depict the FDDS and VDS scores."*
  * Main text (Section 5, p. 8): *"In the second ablation study, we train different PaD-TS models with different $\alpha$ values ranging from 0 to 0.05. Intuitively, a larger $\alpha$ indicates more weight to the CC distribution loss $L_{pop}$ and less weight to the original loss $L_0$. In Figure 5, results show that when $\alpha$ increases, there is a general trend of increasing (worse) VDS score and decreasing (better) FDDS score. Once $\alpha$ goes too large ($\alpha=0.05$), the entire training collapses with large VDS and FDDS scores."*
* **Plot-Read Calibrated Curve Values (exact pixel-to-tick linear regression on the 640×480 FlateDecode image inside `ablation.pdf`; max tick-fit residual `< 5e-5`):**

| $\alpha$ (X-tick) | Plot-Read `VDS` (red, left axis) | Plot-Read `FDDS` (blue, right axis) | Cross-Check vs. Tables 1, 7 & 8 (`Energy`, L=24) |
| :---: | :---: | :---: | :--- |
| `0.0` | `0.00181` | `0.0813` | Closely matches Table 7 `w/o PAT` Energy `FDDS = 0.0816`. |
| `0.0005` | `0.00210` | `0.0468` | Table 8 selects `α = 0.0005` as best for Energy; Table 1 reports `VDS = 0.0019`, `FDDS = 0.0442` (slight run-to-run difference). |
| `0.001` | `0.00201` | `0.0308` | **Better than `α = 0.0005` on BOTH VDS and FDDS in this plot.** |
| `0.005` | `0.00251` | `0.0225` | Minimum FDDS (`~2×` lower than Table 1's `0.0442`). |
| `0.01` | `0.00272` | `0.0225` | Virtually flat FDDS plateau with modest VDS rise. |
| `0.05` | `0.00469` | `0.0317` | VDS rises to `~0.0047`; FDDS ticks up only modestly to `~0.032`. |

* **Plot-Read vs. Text Discrepancies:**
  1. **"Training collapse" overstatement at $\alpha = 0.05$:** Contrary to the text claim that *"the entire training collapses with large VDS and FDDS scores"* at $\alpha = 0.05$, the plotted values (`VDS ≈ 0.0047`, `FDDS ≈ 0.0317`) are **both still better than `Diffusion-TS` in Table 1** (`VDS = 0.0060`, `FDDS = 0.1837`), and `FDDS ≈ 0.0317` is **still better than PaD-TS's own reported main result (`0.0442` at $\alpha = 0.0005$)**! The apparent steep rise of the red curve is amplified by its tight Y-axis scale (`0.0017–0.0048`), while the blue FDDS uptick at `0.05` is small relative to its drop from `0.0813` at `0.0`.
  2. **Unexplained hyperparameter choice:** In this plot, `α = 0.001` dominates `α = 0.0005` on both VDS (`0.00201` vs. `0.00210`) and FDDS (`0.0308` vs. `0.0468`), yet Table 8 adopts `α = 0.0005` for Energy without reporting DA or Predictive Score across $\alpha$.
  3. **Non-metric X-axis:** Equal visual spacing between `0.0005→0.001` (2×) and `0.001→0.005` (5×) visually distorts the slope of the trade-off curve.
* **Scientific Claim:** Demonstrates a trade-off between value distribution fidelity (VDS, governed by $L_0$) and functional dependency fidelity (FDDS, governed by $\alpha L_{\text{pop}}$).

---

## Figure 6: Diffusion Transformer (DiT) Block Architecture (`DiT.pdf`)

* **PDF Location:** Appendix B, p. 12 (`PaD-TS-Arxiv.tex` L734–739, `\label{Fig:DiT}`).
* **Layout & Components:** Non-empirical architecture schematic (no datasets or numeric axes).
* **Text & Caption Claims:**
  * Caption (p. 12): *"DiT block architecture."*
  * Appendix B text (p. 12): Reviews Peebles & Xie (2023) `adaLN-Zero` DiT block: splits conditional hidden representation into 6 chunks, injecting 2 chunks each into `Cond Injection 1` and `Cond Injection 3` (scale and shift), and 1 chunk each into `Cond Injection 2` and `Cond Injection 4` (gating).
* **Plot-Read Observations (`read_file` on `DiT.pdf` & PDF p. 12):**
  * **Main residual tower (left gray panel, bottom-to-top):** `Input` (colored matrix grid) branches to residual `+` (after MHA) and enters `Layer Norm 1` → `Cond Injection 1` → `Multi-Head Attention` → `Cond Injection 2` → `+` → branches to residual `+` (after FFN) and enters `Layer Norm 2` → `Cond Injection 3` → `Feed Forward` → `Cond Injection 4` → `+` → upward output arrow.
  * **Conditioning branch (right pink/lavender panel, flowing right-to-left):** `Condition` (cyan vector block) → 2-layer MLP (3×3 gray circular nodes) → magenta/red output vector → 4 curved wires connecting into `Cond Injection 1`, `Cond Injection 2`, `Cond Injection 3`, and `Cond Injection 4`.
  * Schematic omits activation labels (`SiLU`, `GELU`), linear chunk split labels ($\gamma, \beta, \alpha$), and zero-initialization annotations.
* **Scientific Claim:** Illustrates how diffusion step conditioning is injected inside each DiT block via 4 conditioning injection points.

---

## Figure 7: t-SNE of Average Per-Dimension Values on Energy (`TSN_VD.pdf`)

* **PDF Location:** Appendix D, p. 14 (`PaD-TS-Arxiv.tex` L792–797, `\label{Fig:TSN_VD}`).
* **Layout, Axes, Datasets & Models:** 1×4 horizontal grid of t-SNE scatter plots on `Energy` (`Original` = red dots, synthetic = blue dots; sequence length presumed 24).
  * Panels (left to right): `PaD-TS`, `Diffusion-TS`, `TimeVAE`, `TimeGAN`.
  * X-axis (`Dimension 1`): roughly `[-15, 15]` across panels (`[-16, 15]` on `TimeVAE`).
  * **Y-axis (`Dimension 2`): DIFFERENT scales on every panel!**
    * `PaD-TS`: `[-4, 3.5]`
    * `Diffusion-TS`: `[-3.2, 3.2]`
    * `TimeVAE`: `[-10.0, 10.0]`
    * `TimeGAN`: `[-11, 13]`
* **Text & Caption Claims:**
  * Caption (p. 14): *"t-SNE plots on the average values for each dimension between original data (red dots) and synthetic data (blue dots) on the Energy dataset."*
  * Appendix D text (p. 14): *"Following Diffusion-TS (Yuan and Qiao 2024), we use t-SNE and data distribution plots to compare how well different methods maintain the value distribution. As shown in Figure 7, the results indicate that PaD-TS is more closely aligned with the original data set (red dots)."*
* **Plot-Read Observations (`read_file` on `TSN_VD.pdf` & PDF p. 14):**
  * **PaD-TS (panel 1) & Diffusion-TS (panel 2):** Both show tight visual overlap between red and blue clouds (each with an elongated bulbous central region and a distinctive narrow right tail curving near `X ∈ [10, 15]`). Visually, `PaD-TS` and `Diffusion-TS` look comparably well aligned in these t-SNE plots; the visual margin between them is far subtler than in Figure 4 (CC t-SNE).
  * **TimeVAE (panel 3):** Red and blue points form a thick winding S-shaped ribbon across `Y ∈ [-10, 10]` with substantial overlap, though blue points slightly spill outside red edges in several bends.
  * **TimeGAN (panel 4):** Severe separation — red `Original` points form a horizontal wavy band concentrated in `Y ∈ [-5, +5]`, while blue `TimeGAN` points scatter into detached loops spanning `Y ∈ [-11, +12]` with large regions of zero overlap.
  * **Note on independent embeddings:** Different 2D shapes and Y-axis scales across all 4 panels confirm that t-SNE was computed independently per `(Original, Model)` pair.
* **Scientific Claim:** Qualitatively supports value-distribution preservation on `Energy` alongside Table 1 VDS scores.

---

## Figure 8: Value Distribution (KDE) Plots on Energy (`VD.pdf`)

* **PDF Location:** Appendix D, p. 14 (`PaD-TS-Arxiv.tex` L805–810, `\label{Fig:VD}`).
* **Layout, Axes, Datasets & Models:** 1×4 horizontal grid of 1D density curves on `Energy` (`Original` = solid red curve, synthetic = dashed blue curve; sequence length presumed 24).
  * Panels (left to right): `PaD-TS`, `Diffusion-TS`, `TimeVAE`, `TimeGAN`.
  * X-axis (`Value`): range `~[0.23, 0.74]`, ticks `0.3, 0.4, 0.5, 0.6, 0.7`.
  * Y-axis (`Data Density Estimate`): range `[0, 9]`, ticks `0` to `9` by `1`.
* **Text & Caption Claims:**
  * Caption (p. 14): *"Value distribution plots on the average values for each dimension between original data (red line) and synthetic data (blue line) on the Energy dataset."*
  * Appendix D text (p. 14): *"For the value distribution plot Figure 8, we also see the PaD-TS best aligns with the original dataset (red line), which is consistent with results in Figure 7 and Table 1."*
* **Plot-Read Observations (`read_file` on `VD.pdf` & PDF p. 14):**
  * **Implicit normalization space observation:** All values lie strictly inside `[0.25, 0.73]` (mean `~0.44`), consistent with **`[0, 1]` min-max normalized space** rather than the `-1 to 1` training normalization listed in Table 8 — indicating that evaluation/plotting rescales data into `[0, 1]` (following TimeGAN/Diffusion-TS evaluation code).
  * **Original (solid red, identical across panels):** Asymmetric smooth density rising from `~0.28`, peaking broadly across `[0.41, 0.46]` at density `~5.4–5.5`, tapering down with a small secondary shoulder near `0.60–0.65` (density `~0.85–0.90`), reaching 0 near `0.72`.
  * **PaD-TS (panel 1):** Dashed blue curve tracks the solid red curve almost identically across the entire range, matching both the main peak (`~5.4`) and the `0.60–0.65` shoulder.
  * **Diffusion-TS (panel 2):** Very close match overall, with a minor leftward shift (`~0.01`) causing slight over-density on the rising flank `[0.32, 0.41]` and slight under-density on the falling flank `[0.45, 0.52]`.
  * **TimeVAE (panel 3):** Jagged multimodal oscillations over the peak (spiking to `~6.5` near `0.45`, dipping to `~4.5` near `0.43`, and an extra bump to `~1.2` near `0.63`).
  * **TimeGAN (panel 4):** Severe distortion — sharp narrow spike reaching `~9.0` (touching/clipping top border) at `0.39`, deep trough down to `~2.3` at `0.48`, secondary spike at `0.50` (`~4.6`), near-zero gap across `[0.55, 0.61]`, and an artificial sharp spike at `0.64` (`~4.3`).
* **Scientific Claim:** Visually corroborates PaD-TS's lowest VDS score on `Energy` (`0.0019` vs. Diffusion-TS `0.0060`, TimeGAN `0.0427`, TimeVAE `0.0882` in Table 1).
