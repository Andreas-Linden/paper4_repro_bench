# Figures Inventory — Paper #26: CSDI (`arXiv:2107.03502v2`)

**Source:** Local arXiv `2107.03502v2.pdf` (30 pages) and `tex_src/img_files/` (16 PNG image files total).  
**Epistemic boundary:** All captions, text claims, and plot-read observations are extracted strictly from the local paper files (`2107.03502v2.pdf`, `tex_src/arxiv_files/*.tex`, and `tex_src/img_files/*.png`). No external repository or web resource was consulted.

---

## Summary Table of All 16 Image Files (15 Compiled Figures, 0 Unused Assets)

| Compiled Figure | Image File (`tex_src/img_files/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `keyvisual_ta.png` | p. 2 | `fig:intro_keyvisual` | Conceptual schematic (conditional reverse diffusion) | Compiled |
| **Figure 2** | `training_ta.png` | p. 5 | `fig:training` | Method schematic (self-supervised training) | Compiled |
| **Figure 3** | `2Dattention2.png` | p. 6 | `fig:2Dattention` | Architecture schematic (2D temporal + feature attention) | Compiled |
| **Figure 4 (left)** | `sample_physio_3_21_rev.png` | p. 8 | `fig:exp_example_imputation` | Empirical imputation plot (Healthcare 50% missing: CSDI vs. GP-VAE) | Compiled |
| **Figure 4 (right)** | `sample_pm25_10_8_rev.png` | p. 8 | `fig:exp_example_imputation` | Empirical imputation plot (Air quality PM2.5: CSDI vs. GP-VAE) | Compiled |
| **Figure 5** | `training_extend3.png` | p. 15 | `fig:training_extend` | Method schematic (zero-padded / masked training implementation) | Compiled |
| **Figure 6** | `architecture_ta2.png` | p. 16 | `fig:architecture` | Full network architecture schematic ($\boldsymbol{\epsilon}_\theta$ residual blocks) | Compiled |
| **Figure 7** | `numsumples_change_rev.png` | p. 22 | `fig:exp_num_samples` | Empirical sensitivity curves (CRPS & MAE vs. number of samples) | Compiled |
| **Figure 8** | `example_rev_missing01_id3.png` | p. 23 | `fig:example_10percent` | Empirical 35-feature imputation grid (Healthcare 10%: CSDI vs. GP-VAE) | Compiled |
| **Figure 9** | `example_rev_missing05_id3.png` | p. 24 | `fig:example_50percent` | Empirical 35-feature imputation grid (Healthcare 50%: CSDI vs. GP-VAE) | Compiled |
| **Figure 10** | `example_rev_missing09_id03.png` | p. 25 | `fig:example_90percent` | Empirical 35-feature imputation grid (Healthcare 90%: CSDI vs. GP-VAE) | Compiled |
| **Figure 11** | `example_rev_pm25_id10.png` | p. 26 | `fig:example_airquality` | Empirical 36-feature imputation grid (Air quality: CSDI vs. GP-VAE) | Compiled |
| **Figure 12** | `example_rev_condVSuncond_01.png` | p. 27 | `fig:example_10percent_uncond` | Empirical 35-feature grid (Healthcare 10%: CSDI vs. Unconditional) | Compiled |
| **Figure 13** | `example_rev_condVSuncond_05.png` | p. 28 | `fig:example_50percent_uncond` | Empirical 35-feature grid (Healthcare 50%: CSDI vs. Unconditional) | Compiled |
| **Figure 14** | `example_rev_condVSuncond_09.png` | p. 29 | `fig:example_90percent_uncond` | Empirical 35-feature grid (Healthcare 90%: CSDI vs. Unconditional) | Compiled |
| **Figure 15** | `example_rev_condVSuncond_pm25.png` | p. 30 | `fig:example_airquality_uncond` | Empirical 36-feature grid (Air quality: CSDI vs. Unconditional) | Compiled |

All 16 image assets in `tex_src/img_files/` are compiled into `2107.03502v2.pdf`; no unused or commented-out image files exist.

---

## Figure 1: Reverse Diffusion Imputation Procedure (`keyvisual_ta.png`)

* **PDF Location:** Section 1, p. 2 (`tex_src/arxiv_files/1_introduction.tex` L11–18, `\label{fig:intro_keyvisual}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical conceptual diagram (synthetic 2-channel illustrative time series, no numeric axes).
* **Text & Caption Claims:**
  * Caption (p. 2): The reverse process $p_\theta$ gradually converts random noise into plausible time series, conditioned on observed values $\mathbf{x}_0^{\text{co}}$. Dashed lines in each box represent observed values, plotted to show their relationship with generated imputations and not included in each $\mathbf{x}_t^{\text{ta}}$.
  * Main text (Section 1, p. 2): Imputation begins from random noise on the left and removes noise step-by-step from $t+1$ to $t$ while taking clean observations $\mathbf{x}_0^{\text{co}}$ as conditional input at every reverse step, contrasting with unconditional diffusion approximations.
* **Plot-Read / Visual Observations (`read_file`):**
  * Top-left box (`Conditional observations x_0^co`) displays two partial trajectories (blue top trace with a central gap; red bottom trace with a right-side gap).
  * A horizontal conditioning bus routes $\mathbf{x}_0^{\text{co}}$ via downward arrows into every reverse transition along a chain of circular nodes: $\mathbf{x}_T^{\text{ta}} \to \cdots \to \mathbf{x}_t^{\text{ta}} \xrightarrow{p_\theta(\mathbf{x}_{t-1}^{\text{ta}} \mid \mathbf{x}_t^{\text{ta}}, \mathbf{x}_0^{\text{co}})} \mathbf{x}_{t-1}^{\text{ta}} \to \cdots \to \mathbf{x}_0^{\text{ta}}$.
  * Four rectangular panels beneath $\mathbf{x}_T^{\text{ta}}, \mathbf{x}_t^{\text{ta}}, \mathbf{x}_{t-1}^{\text{ta}}, \mathbf{x}_0^{\text{ta}}$ show dashed observed segments unchanged across all steps while solid target segments progressively transition from large-amplitude white noise (`Random noise x_T^ta`) to smooth imputed segments bridging the gaps (`Imputation targets x_0^ta`).

---

## Figure 2: Self-Supervised Training Procedure (`training_ta.png`)

* **PDF Location:** Section 4.1, p. 5 (`tex_src/arxiv_files/4_main_diffusion.tex` L27–35, `\label{fig:training}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical method diagram (no numeric axes).
* **Text & Caption Claims:**
  * Caption (p. 5): Self-supervised training procedure of CSDI. On the middle-left rectangle, green and white areas represent observed and missing values, respectively. Observed values are split into red imputation targets $\mathbf{x}_0^{\text{ta}}$ and blue conditional observations $\mathbf{x}_0^{\text{co}}$ to train $\boldsymbol{\epsilon}_\theta$. Colored areas indicate existence of values.
  * Main text (Section 4.2, p. 5): Inspired by masked language modeling (BERT), observed values are partitioned into targets $\mathbf{x}_0^{\text{ta}}$ (via a target choice strategy) and conditional inputs $\mathbf{x}_0^{\text{co}}$, noisy targets $\mathbf{x}_t^{\text{ta}}$ are generated, and $\boldsymbol{\epsilon}_\theta$ is trained via the denoising L2 loss (Eq. 7).
* **Plot-Read / Visual Observations (`read_file`):**
  * Left column: `Observed values` (rectangle with 3 green observed regions and white missing space) splits into a lower rectangle where two sub-regions are red-striped (`Imputation targets x_0^ta`) and three remain solid blue (`Conditional observations x_0^co`).
  * Top-middle `Noise ε` (gray stippled only on the two target sub-regions) merges with $\mathbf{x}_0^{\text{ta}}$ to form `Noisy targets x_t^ta` (green checkerboard on those two sub-regions).
  * Dashed rounded box `function ε_θ` receives $\mathbf{x}_t^{\text{ta}}$, diffusion step $t$, and $\mathbf{x}_0^{\text{co}}$, producing $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t^{\text{ta}}, t \mid \mathbf{x}_0^{\text{co}})$ (gray checkerboard on target sub-regions), which feeds into top-right loss box labeled `minimize ||ε - ε_θ(x_t^ta, t | x_0^co)||`.
  * **Visual/notation note:** The diagram omits the subscript `2` and exponent `2` from the squared L2 norm (`||·||_2^2` in Eq. 7) and shows only the variable-space formulation (deferred zero-padding and mask handling appear in Figure 5).

---

## Figure 3: 2D Attention Architecture (`2Dattention2.png`)

* **PDF Location:** Section 5, p. 6 (`tex_src/arxiv_files/5_main_timeseries.tex` L7–14, `\label{fig:2Dattention}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical architecture schematic (no numeric axes).
* **Text & Caption Claims:**
  * Caption (p. 6): Given a tensor with $K$ features, $L$ length, and $C$ channels, the temporal Transformer layer takes tensors of shape $(1, L, C)$ and learns temporal dependency; the feature Transformer layer takes tensors of shape $(K, 1, C)$ and learns feature dependency; output shape equals input shape.
  * Main text (Section 5, p. 6): Replaces DiffWave's 1D dilated convolutions with two sequential 1-layer Transformer encoders in each residual layer. *(Note: Section 5 prose contains a copy-paste typo stating the feature Transformer layer learns "temporal dependency", whereas Figure 3's caption correctly states "feature dependency".)*
* **Plot-Read / Visual Observations (`read_file`):**
  * Left-to-right data flow: `Input (K, L, C)` → `Split` → `(1, L, C) × K` → dashed box `Temporal Transformer layer` (depicting horizontal bidirectional blue arrows spanning length $L$ independently across each of the $K$ rows) → `Concat / split` → `(K, 1, C) × L` → dashed box `Feature Transformer layer` (depicting vertical bidirectional blue arrows spanning $K$ features independently at each of the $L$ columns) → `Concat` → `Output (K, L, C)`.
  * Visually confirms strictly sequential factorization (temporal self-attention first, feature self-attention second) with residual-compatible shape preservation.

---

## Figure 4: Representative Probabilistic Imputation Examples (`sample_physio_3_21_rev.png`, `sample_pm25_10_8_rev.png`)

* **PDF Location:** Section 6.1, p. 8 (`tex_src/arxiv_files/6_experiments.tex` L53–71, `\label{fig:exp_example_imputation}`).
* **Layout & Axes:** Two side-by-side single-feature time series panels (`healthcare(50% missing)` on left; `air quality` on right). Both panels share X-axis label `time` and Y-axis label `value`, with legend entries `GP-VAE` (gray dashed line) and `CSDI` (green solid line).
* **Text & Caption Claims:**
  * Caption (p. 8): Red crosses indicate observed values; blue circles indicate ground-truth imputation targets. For each method, the line shows the median of imputations and the shaded region shows the 5% and 95% quantiles.
  * Main text (Section 6.1, p. 8): On air quality, CSDI provides accurate imputations with high confidence whereas GP-VAE is far from ground truth; CSDI also gives reasonable imputations on healthcare, indicating effective use of temporal and feature dependencies.
* **Plot-Read / Visual Observations (`read_file`):**
  * **Left panel — `healthcare(50% missing)` (`sample_physio_3_21_rev.png`; patient sample `id3`, feature `21`, identical to row 6 col 2 of Figure 9):**
    * X-axis `time`: `0` to `47` (ticks `0, 10, 20, 30, 40`); Y-axis `value`: `-0.2` to `2.6` (standardized units; ticks `0.0, 0.5, 1.0, 1.5, 2.0, 2.5`).
    * Contains `6` observed red crosses (`t≈1, 6, 13, 20, 30, 44`, descending from `~2.46` to `~0.85` to `~0.33`) and `9` masked blue target circles (`t≈3, 10, 11, 15, 23, 26, 35, 39, 46`).
    * `GP-VAE` (gray dashed line + light-gray band) spikes to match the 6 observed crosses (observed entries are clamped/pinned to observations in the plotted trace) and immediately drops to a near-constant baseline `~0.15` (5–95% band `~[0.0, 0.35]`) at every unobserved step, failing to cover 7 of the 9 blue targets (`y≈2.47, 1.93, 1.93, 0.85, 0.85, 0.85, 0.85`).
    * `CSDI` (green solid line + green band) smoothly tracks the step-down curve: `~2.45` at `t=0..6`, transitioning downward over `t=7..12`, holding flat near `~0.84` over `t=13..30`, and tapering to `~0.35` by `t=47`. Its 5–95% band narrows to zero at each red cross and widens between observations; 7–8 of the 9 blue targets fall inside the band, while the target at `t≈11` (`y≈1.93`) sits slightly above the 95% upper boundary (`~1.88`) and `t≈35` (`y≈0.85`) lies near the upper edge.
  * **Right panel — `air quality` (`sample_pm25_10_8_rev.png`; test sample `id10`, station `8`, identical to row 3 col 1 of Figure 11):**
    * X-axis `time`: `0` to `35` (ticks `0, 10, 20, 30`); Y-axis `value`: `~40` to `425` (unnormalized PM2.5 scale; ticks `100, 200, 300, 400`).
    * Red crosses appear continuously at `t=0..10`, singly at `t=21` (`~320`), and at `t=34..35` (`~250, 295`). Two multi-hour missing blocks of blue targets span `t=11..20` (rising smoothly from `~135` to `~335`) and `t=22..33` (plateauing at `~292–313`).
    * During `t=11..20`, `CSDI` tightly tracks the steep upward ramp with narrow 5–95% bands (`±15–20` units), whereas `GP-VAE` underpredicts the ramp (peaking near `~255` vs. true `335`).
    * During `t=22..33`, `GP-VAE` collapses down to `~75–100` (error `>200` units with a falsely tight band `~[50, 115]`), whereas `CSDI` stays near `~330–340` median with wider uncertainty (`~[255, 405]`) enclosing all 12 blue targets (`~292–313`), albeit with a slight positive median bias (`+25` to `+35` units above the blue dots).

---

## Figure 5: Zero-Padded & Masked Training Implementation (`training_extend3.png`)

* **PDF Location:** Appendix D, p. 15 (`tex_src/arxiv_files/9_appendix.tex` L165–172, `\label{fig:training_extend}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical implementation diagram (no numeric axes).
* **Text & Caption Claims:**
  * Caption (p. 15): Self-supervised training procedure of CSDI as implemented for time series imputation. Green = observed values; white = missing values (zero-padded to fix tensor shape). Observed values split into red targets $\mathbf{x}_0^{\text{ta}}$ and blue conditional observations $\mathbf{x}_0^{\text{co}}$. Extended targets $\mathbf{x}_0^{\widehat{\text{ta}}}$ place dummy value `0` in originally missing locations.
  * Appendix D text (pp. 14–15): Because truly missing indices cannot be distinguished from targets at training without leaking missingness, truly missing entries are filled with dummy `0`s inside $\mathbf{x}_0^{\widehat{\text{ta}}}$, perturbed with masked noise $\boldsymbol{\epsilon}^{\widehat{\text{ta}}} = (1 - \mathbf{m}^{\text{co}}) \odot \boldsymbol{\epsilon}$, and excluded from the loss by multiplying residuals with $\mathbf{m}^{\text{ta}}$ (Eq. 12).
* **Plot-Read / Visual Observations (`read_file`):**
  * Top row: Full `Noise ε` → `Apply mask 1 - m^co` → `Masked noise ε^{\widehat{ta}}` (zeroed out at the 3 blue conditional blocks, stippled everywhere else including originally missing areas).
  * Middle row: `Imputation targets x_0^ta` → `Extended targets x_0^{\widehat{ta}}` (red-striped at target slots, beige `0`-labeled region at originally missing slots, white at conditional slots) combines with $\boldsymbol{\epsilon}^{\widehat{\text{ta}}}$ → `Noisy targets x_t^{\widehat{ta}}` (green checkerboard on all non-conditional slots).
  * Bottom inputs to dashed `function ε_θ`: $\mathbf{x}_t^{\widehat{\text{ta}}}$, $t$, $\mathbf{x}_0^{\text{co}}$, and `Conditional mask m^co` (yellow `1` at conditional slots, `0` elsewhere).
  * Right-side loss computation: $\boldsymbol{\epsilon}^{\widehat{\text{ta}}} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t^{\widehat{\text{ta}}}, t \mid \mathbf{x}_0^{\text{co}}, \mathbf{m}^{\text{co}})$ → `Apply mask m^ta` (yellow `1` strictly on the 2 red target slots, `0` everywhere else) → final box `minimize` containing only the 2 target regions.

---

## Figure 6: Full Denoising Network Architecture $\boldsymbol{\epsilon}_\theta$ (`architecture_ta2.png`)

* **PDF Location:** Appendix E.1, p. 16 (`tex_src/arxiv_files/9_appendix.tex` L204–211, `\label{fig:architecture}`).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical neural network diagram (no numeric axes).
* **Text & Caption Claims:**
  * Caption (p. 16): Architecture of $\boldsymbol{\epsilon}_\theta$ in CSDI for multivariate time series imputation.
  * Appendix E.1 text (pp. 15–16): Adapted from DiffWave with 128-d sinusoidal diffusion embedding (Eq. 13), 128-d sinusoidal timestamp embedding (Eq. 14), 16-d feature embedding, conditional mask $\mathbf{m}^{\text{co}}$ concatenated as side information, PyTorch 1-layer `TransformerEncoder` blocks (or `linear-attention-transformer` global attention for forecasting), and final multiplication by $(1 - \mathbf{m}^{\text{co}})$.
* **Plot-Read / Visual Observations (`read_file`):**
  * **Input branch (top-left):** `Input (x_0^co, x_t^ta)` shape `(K, L, 2)` → `Conv1x1 and ReLU` → `(K, L, C)`.
  * **Diffusion step branch (top-center):** `Diffusion embedding of t` `(1, 1, 128)` → `Fully-connected and SiLU` → `(1, 1, 128)` → inside each residual layer, `Conv1x1 and expand` → `(K, L, C)` added element-wise to residual stream.
  * **Side-information branch (top-right):** `Side info.` enumerates `Time embedding (1, L, 128)`, `Feature embedding (K, 1, 16)`, `conditional mask m^co (K, L, 1)` → `Expand and Concatenate` → `(K, L, 128 + 16 + 1)` → inside each residual layer, `Conv1x1` → `(K, L, 2C)` added element-wise before gating.
  * **Stacked residual layers (`Residual layer 0`, `Residual layer 1`, ...):**
    1. `(+)` adds diffusion embedding `(K, L, C)`.
    2. `Temporal Transformer layer` → `(K, L, C)` (left callout shows horizontal arrows across `Length L` for each of `K feature`).
    3. `Feature Transformer layer` → `(K, L, C)` (left callout shows vertical arrows across `K feature` at each `Length L`).
    4. `Conv1x1` → `(K, L, 2C)` → `(+)` adds projected side info `(K, L, 2C)` → `Gated activation unit` → `(K, L, C)`.
    5. Branches into two parallel `Conv1x1` layers: left `(K, L, C)` adds to layer input (`Input to the next layer`); right `(K, L, C)` routes to `Skip connections`.
  * **Output head (bottom-right):** Sum of all skip connections `(+)` → `Conv1x1 and ReLU` `(K, L, C)` → `Conv1x1` `(K, L, 1)` → `Multiply (1 - m^co) to mask conditional indices` → `(K, L, 1)` `output`.

---

## Figure 7: Performance vs. Number of Generated Samples (`numsumples_change_rev.png`)

* **PDF Location:** Appendix F.4, p. 22 (`tex_src/arxiv_files/9_appendix.tex` L522–530, `\label{fig:exp_num_samples}`).
* **Layout & Axes:** 2×4 grid of single blue line plots (no error bars, no horizontal baseline lines).
  * **Columns (left to right):** `healthcare (10% missing)`, `healthcare (50% missing)`, `healthcare (90% missing)`, `air quality`.
  * **Row 1 Y-axis:** `CRPS` (labeled on left-most panel only; panel ranges roughly `[0.236, 0.276]`, `[0.328, 0.382]`, `[0.520, 0.605]`, `[0.107, 0.122]`).
  * **Row 2 Y-axis:** `MAE` (labeled on left-most panel AND repeated on right-most `air quality` panel; panel ranges roughly `[0.216, 0.242]`, `[0.300, 0.334]`, `[0.479, 0.536]`, `[9.58, 10.38]`).
  * **X-axis:** `the number of samples` (labeled along bottom row), ticks at `5, 10, 20, 50, 100` (`5` and `10` labels slightly overlap visually as `510`).
* **Text & Caption Claims:**
  * Caption (p. 22): First row shows the effect on probabilistic imputation (Table 2); second row shows the effect on deterministic imputation (Table 3).
  * Appendix F.4 text (p. 20): *"We can see that five or ten samples are enough to estimate good distributions and outperform the baselines. Increasing the number of samples further improves the performance, and the improvement becomes marginal over 50 samples."*
* **Plot-Read Observations (Pixel-Calibrated Curve Values — NOT Tabulated Elsewhere):**
  * *Calibration check:* Linear pixel-to-value calibration on each panel's Y-axis and X-axis ticks reproduces all eight `N=100` endpoints from Tables 2 & 3 within `≤ 0.0008` on CRPS/healthcare MAE and `0.002` on PM2.5 MAE.

| Metric & Dataset | `N = 5` (plot-read) | `N = 10` (plot-read) | `N = 20` (plot-read) | `N = 30` (plot-read) | `N = 50` (plot-read) | `N = 100` (plot-read / Table 2–3 exact) | Best Non-CSDI Baseline (Table 2–3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRPS — healthcare (10%)** | `~0.273` | `~0.256` | `~0.246` | `~0.243` | `~0.240` | `~0.238` / `0.238` | `0.489` (Multitask GP; `0.360` uncond.) |
| **CRPS — healthcare (50%)** | `~0.377` | `~0.354` | `~0.341` | `~0.336` | `~0.333` | `~0.330` / `0.330` | `0.581` (Multitask GP; `0.458` uncond.) |
| **CRPS — healthcare (90%)** | `~0.599` | `~0.562` | `~0.540` | `~0.533` | `~0.527` | `~0.523` / `0.522` | `0.922` (V-RIN; `0.671` uncond.) |
| **CRPS — air quality** | `~0.121` | `~0.116` | `~0.111` | `~0.110` | `~0.109` | `~0.108` / `0.108` | `0.301` (Multitask GP; `0.135` uncond.) |
| **MAE — healthcare (10%)** | `~0.240` | `~0.230` | `~0.223` | `~0.221` | `~0.219` | `~0.217` / `0.217` | `0.265` (GLIMA (*); `0.271` V-RIN) |
| **MAE — healthcare (50%)** | `~0.332` | `~0.318` | `~0.309` | `~0.306` | `~0.304` | `~0.302` / `0.301` | `0.365` (V-RIN) |
| **MAE — healthcare (90%)** | **`~0.533`** | `~0.511` | `~0.494` | `~0.489` | `~0.484` | `~0.481` / `0.481` | **`0.517` (BRITS)** |
| **MAE — air quality** | `~10.34` | `~10.07` | `~9.80` | `~9.72` | `~9.66` | `~9.60` / `9.60` | `10.54` (GLIMA (*); `11.56` BRITS (*)) |

* **Key Plot-Read Discrepancy Flag:** Contrary to the general wording that *"five or ten samples are enough... to outperform the baselines"*, at **`N = 5`**, CSDI's **Healthcare 90% MAE (`~0.533`)** is **worse** than `BRITS` (`0.517(0.002)` in Table 3); at least **`N = 10`** (`~0.511`) is needed to beat BRITS on Healthcare 90% MAE. On the other 7 curves, `N = 5` already beats all baselines. Across all 8 panels, curves decrease monotonically with diminishing returns after `N = 50` (gains from `50` to `100` are `≤ 0.004` CRPS and `≤ 0.003` / `0.05` MAE).

---

## Figure 8: All-Feature Healthcare Imputation (10% Missing) — CSDI vs. GP-VAE (`example_rev_missing01_id3.png`)

* **PDF Location:** Appendix G, p. 23 (`tex_src/arxiv_files/9_appendix.tex` L576–584, `\label{fig:example_10percent}`).
* **Layout & Axes:** 9×4 grid showing all 35 features (bottom-right cell blank) of one healthcare test sample (`id3`, 10% missing). X-axis `0..47` (unlabeled ticks `0, 10, 20, 30, 40`), Y-axis labeled `value` along left column only (per-feature standardized scale; no feature names or legends displayed on panels).
* **Text & Caption Claims:**
  * Caption (p. 23): Red crosses = observed values, blue circles = ground-truth targets, green = CSDI, gray = GP-VAE, lines = medians, shaded areas = 5–95% quantiles.
  * Appendix G text (p. 22): Illustrates imputation behavior across all 35 features; Y-axis scales depend on feature.
* **Plot-Read / Visual Observations (`read_file`):**
  * Visually illustrates PhysioNet 2012's extreme natural sparsity (~80%): `4` of the 35 features (row 3 col 4, row 5 col 2, row 7 col 1, row 8 col 1) contain **zero** observed points and zero targets for this patient; on these unobserved channels, CSDI generates wide green uncertainty envelopes (~3–4 units wide) while GP-VAE collapses near a narrow flat gray band around `0`.
  * On features with sparse observations (e.g., row 3 col 1–3, row 4 col 3, row 5 col 4, row 6 col 2, row 7 col 3, row 9 col 2–3), GP-VAE repeatedly snaps toward `~0` between red crosses, creating pronounced sawtooth spikes and wide gray uncertainty bands (e.g., row 2 col 4, row 3 col 2, row 4 col 3), whereas CSDI interpolates smoothly with much tighter, well-aligned green bands.
  * Most blue targets lie inside CSDI's 5–95% band, with isolated misses on spike points (e.g., row 4 col 4 near `t≈12`, row 8 col 2 near `t≈24, 36`).

---

## Figure 9: All-Feature Healthcare Imputation (50% Missing) — CSDI vs. GP-VAE (`example_rev_missing05_id3.png`)

* **PDF Location:** Appendix G, p. 24 (`tex_src/arxiv_files/9_appendix.tex` L586–594, `\label{fig:example_50percent}`).
* **Layout & Axes:** 9×4 grid (35 populated panels) for the same patient (`id3`) at 50% missing. Same axis styling and color coding as Figure 8.
* **Text & Caption Claims:**
  * Caption (p. 24): Comparison of GP-VAE (gray) vs. CSDI (green) across all 35 features at 50% missing.
* **Plot-Read / Visual Observations (`read_file`):**
  * Row 6 col 2 is the exact panel enlarged as Figure 4 (left).
  * With half of observed entries masked as blue dots, CSDI expands its green 5–95% bands naturally over longer gaps while maintaining coherent levels across non-zero baselines (e.g., row 4 col 3 near `-0.4`, row 5 col 4 descending `2.5 → 1.5`, row 6 col 4 near `-1.1`, row 9 col 2 rising `0.0 → 1.5`).
  * GP-VAE continues to collapse to `~0` between every pair of red crosses across virtually all channels, systematically missing targets on non-zero channels.
  * A few abrupt early outliers in sparsely observed channels fall outside CSDI's 5–95% interval (e.g., row 3 col 3 at `t≈6, 10` where targets reach `y≈2.2, 3.6`; row 4 col 1 at `t≈12–18`).

---

## Figure 10: All-Feature Healthcare Imputation (90% Missing) — CSDI vs. GP-VAE (`example_rev_missing09_id03.png`)

* **PDF Location:** Appendix G, p. 25 (`tex_src/arxiv_files/9_appendix.tex` L596–604, `\label{fig:example_90percent}`).
* **Layout & Axes:** 9×4 grid (35 populated panels) for the same patient (`id03`) at 90% missing. Same axis styling and color coding as Figure 8.
* **Text & Caption Claims:**
  * Caption (p. 25): Comparison of GP-VAE (gray) vs. CSDI (green) across all 35 features at 90% missing.
  * Appendix G text (p. 22): *"while GP-VAE fails to learn the distribution, CSDI gives reasonable probabilistic imputation for most of the features."*
* **Plot-Read / Visual Observations (`read_file`):**
  * **Confirms GP-VAE collapse:** Across nearly all 35 features, GP-VAE degenerates into a flat horizontal dashed line at `y = 0.0` with **essentially zero visible shaded uncertainty** (only spiking to match the few surviving red crosses).
  * **Nuanced observation on CSDI:** CSDI preserves wide, non-degenerate green uncertainty intervals and shifts its median away from zero via cross-feature dependencies even on features with zero red crosses (e.g., row 3 col 1 median `~-1.2` matching targets near `-1.3`; row 6 col 4 median `~-1.1` matching targets near `-1.0`). However, several completely unobserved features exhibit clear miscalibration — most notably row 5 col 1 (CSDI predicts median `~2.8`, 5–95% band `~[0.5, 5.2]`, while all 7 blue targets lie near `~0.0`, entirely below the 5% quantile) and row 5 col 4 (CSDI predicts median `~0.3` while all 5 targets sit near `~1.5–2.1`) and row 9 col 2 (CSDI predicts `~1.8` while early targets sit near `0.0–0.8`).

---

## Figure 11: All-Station Air Quality Imputation — CSDI vs. GP-VAE (`example_rev_pm25_id10.png`)

* **PDF Location:** Appendix G, p. 26 (`tex_src/arxiv_files/9_appendix.tex` L606–615, `\label{fig:example_airquality}`).
* **Layout & Axes:** 9×4 grid with all **36** panels populated (one per Beijing monitoring station, sample `id10`). X-axis `0..35` hours, Y-axis raw PM2.5 scale (`~50–500` per station).
* **Text & Caption Claims:**
  * Caption (p. 26): Comparison of GP-VAE (gray) vs. CSDI (green) for all 36 features of one air quality sample.
  * Appendix G text (p. 22): CSDI learns cross-feature dependencies and provides more accurate imputation than GP-VAE.
* **Plot-Read / Visual Observations (`read_file`):**
  * Row 3 col 1 is the exact station enlarged as Figure 4 (right).
  * Reveals a synchronized multi-station missing block during `t≈21..33` across nearly all 36 stations, while PM2.5 stays high (`~250–350`) on most stations and drops precipitously (`300 → 30`) on a subset of stations (row 1 col 2, row 2 col 2, row 6 col 4, row 7 col 1, row 8 col 1–3).
  * GP-VAE plunges to `~60–100` across all 36 stations during `t≈21..33` with narrow, overconfident bands, missing almost all targets except the few stations whose PM2.5 genuinely falls near the very end (`t≈32–33`).
  * CSDI accurately tracks both the sustained high-PM2.5 plateau across the majority of stations AND the sharp late drop on most dropping stations (e.g., row 6 col 4, row 7 col 1, row 8 col 2–3), though in row 8 col 1 CSDI drops too early (blue targets stay near `~330` through `t=30` before falling). Overall, the vast majority of blue targets lie inside CSDI's green 5–95% bands.

---

## Figure 12: All-Feature Healthcare Imputation (10% Missing) — CSDI vs. Unconditional (`example_rev_condVSuncond_01.png`)

* **PDF Location:** Appendix G, p. 27 (`tex_src/arxiv_files/9_appendix.tex` L617–625, `\label{fig:example_10percent_uncond}`).
* **Layout & Axes:** 9×4 grid (35 populated panels) for the same patient (`id3`, 10% missing). Green = CSDI, gray = unconditional diffusion model (dashed median + gray 5–95% shade).
* **Text & Caption Claims:**
  * Caption (p. 27): Comparison of the unconditional diffusion model (gray) vs. CSDI (green) on all 35 features (10% missing).
  * Appendix G text (p. 22): Across Figures 12–15, CSDI provides tighter uncertainty than the unconditional model, hypothesized to arise because the unconditional approximation adds noise to conditional observations during reverse sampling.
* **Plot-Read / Visual Observations (`read_file`):**
  * Directly confirms the text claim: unlike GP-VAE (which collapsed toward zero), the unconditional diffusion model produces **substantially wider gray 5–95% intervals** (frequently 2×–5× wider than CSDI, e.g., row 3 col 2 spanning `[-0.2, 4.0]`, row 4 col 2–3 spanning `[0, 3.8]`, row 5 col 1 spanning `[-0.4, 3.0]`, row 9 col 2–3 spanning `[-0.5, 4.5]`).
  * Between observed red crosses, the unconditional median systematically drifts away from the observed level (often upward toward `+0.5..+1.0`), producing sharp vertical notches at observed timestamps, whereas CSDI smoothly bridges consecutive observations with narrow green intervals.

---

## Figure 13: All-Feature Healthcare Imputation (50% Missing) — CSDI vs. Unconditional (`example_rev_condVSuncond_05.png`)

* **PDF Location:** Appendix G, p. 28 (`tex_src/arxiv_files/9_appendix.tex` L627–635, `\label{fig:example_50percent_uncond}`).
* **Layout & Axes:** 9×4 grid (35 populated panels) for patient `id3` at 50% missing. Green = CSDI, gray = unconditional diffusion model.
* **Text & Caption Claims:**
  * Caption (p. 28): Unconditional diffusion model vs. CSDI across all 35 features (50% missing).
* **Plot-Read / Visual Observations (`read_file`):**
  * Same qualitative gap as Figure 12, amplified by sparser observations: the unconditional model exhibits huge gray uncertainty envelopes (e.g., row 4 col 2–3, row 5 col 1, row 6 col 2, row 9 col 2–3 spanning 3–5 standardized units) and snaps abruptly at observed red crosses (e.g., row 4 col 3, row 5 col 4, row 6 col 2), whereas CSDI maintains tighter, smoothly interpolated green trajectories around the blue target dots.

---

## Figure 14: All-Feature Healthcare Imputation (90% Missing) — CSDI vs. Unconditional (`example_rev_condVSuncond_09.png`)

* **PDF Location:** Appendix G, p. 29 (`tex_src/arxiv_files/9_appendix.tex` L637–645, `\label{fig:example_90percent_uncond}`).
* **Layout & Axes:** 9×4 grid (35 populated panels) for patient `id3` at 90% missing. Green = CSDI, gray = unconditional diffusion model.
* **Text & Caption Claims:**
  * Caption (p. 29): Unconditional diffusion model vs. CSDI across all 35 features (90% missing).
* **Plot-Read / Visual Observations (`read_file`):**
  * Both models exhibit broad uncertainty at 90% missing, yet the unconditional model remains visibly wider across almost every channel and loses local trajectory tracking on channels with few observations (e.g., row 6 col 2: unconditional median drops to `~-0.5` while blue targets sit at `~0.85` and CSDI median tracks `~1.0–1.5`; row 6 col 4: unconditional median rises to `+0.5` while targets stay around `-1.0` and CSDI stays around `-1.1`).
  * Edge-case observation: on row 5 col 1 (a channel with zero observed points), the unconditional model's wider gray lower tail (`~0.0`) reaches closer to the `y≈0` blue targets than CSDI's shifted green band (`~[0.5, 5.2]`).

---

## Figure 15: All-Station Air Quality Imputation — CSDI vs. Unconditional (`example_rev_condVSuncond_pm25.png`)

* **PDF Location:** Appendix G, p. 30 (`tex_src/arxiv_files/9_appendix.tex` L647–655, `\label{fig:example_airquality_uncond}`).
* **Layout & Axes:** 9×4 grid (all 36 stations) for air quality sample `id10`. Green = CSDI, gray = unconditional diffusion model.
* **Text & Caption Claims:**
  * Caption (p. 30): Comparison of the unconditional diffusion model (gray) vs. CSDI (green) across all 36 air quality features.
  * Appendix G text (p. 22): CSDI provides tighter uncertainty than the unconditional diffusion model due to avoiding noisy conditioning approximation.
* **Plot-Read / Visual Observations (`read_file`):**
  * Visually confirms a dramatic calibration contrast: during the `t≈21..33` multi-station blackout, the unconditional diffusion model's median (plotted here as a **dark dotted line**, vs. dashed gray in Figs. 12–14) sags to `~180–210` across almost all plateau stations (underpredicting true `~300–330` targets by `~100` units) and its 5–95% gray shade extends downward all the way to `~20–50` (a band width of `~300+` PM2.5 units!).
  * CSDI keeps its median tightly around `~320–360` with a substantially narrower green uncertainty band (`~[250, 420]`, roughly half the width of the unconditional band) while still adapting to the sharp downward drops in stations such as row 6 col 4, row 7 col 1, and row 8 col 2–3.
