# Figures Inventory — Paper #28: TimeGAN (`28_timegan`, NeurIPS 2019)

**Source:** Local PDFs `neurips2019_timegan.pdf` (11 pages, main manuscript) and `NeurIPS_TimeGAN_Appendix_equal_contrib.pdf` (7 pages, supplementary materials unpacked from `neurips2019_timegan_supp.zip`).  
**Epistemic boundary:** All captions, text claims, and visual/plot-read observations are extracted strictly from the two local PDFs (inspected directly via `read_file` on every page plus zoomed crops of Main Figure 3 and Appendix Figure 2). No external repository or web resource was consulted.

---

## Summary Table of All 5 Compiled Figures (3 Main Paper + 2 Appendix)

| Compiled Figure | PDF Source & Page | Subfigures / Panels | Type | Datasets / Models Shown |
| :--- | :--- | :--- | :--- | :--- |
| **Main Figure 1** | `neurips2019_timegan.pdf`, p. 4 | `(a)` Block Diagram; `(b)` Training Scheme | Architecture & gradient-flow schematic | Non-empirical (TimeGAN components $e, r, g, d$ and losses $\mathcal{L}_R, \mathcal{L}_S, \mathcal{L}_U$) |
| **Main Figure 2** | `neurips2019_timegan.pdf`, p. 5 | `(a)` TimeGAN; `(b)` C-RNN-GAN; `(c)` RCGAN | RNN instantiation comparison schematic | Non-empirical (TimeGAN vs. C-RNN-GAN vs. RCGAN) |
| **Main Figure 3** | `neurips2019_timegan.pdf`, p. 8 | 2×7 grid (`(a)`–`(g)` × 2 rows) | Empirical t-SNE scatter plots | `Sines` (row 1), `Stocks` (row 2) × 7 models (`TimeGAN`, `RCGAN`, `CRNNGAN`, `T-Forcing`, `P-Forcing`, `WaveNet`, `WaveGAN`) |
| **Appendix Figure 1** | `NeurIPS_TimeGAN_Appendix_equal_contrib.pdf`, p. 2 | `(a)` Training Time; `(b)` Sampling Time | Architecture & sampling-flow schematic | Non-empirical (`TimeGAN` vs. `C-RNN-GAN & RCGAN`) |
| **Appendix Figure 2** | `NeurIPS_TimeGAN_Appendix_equal_contrib.pdf`, p. 5 | 7×4 grid (7 models × 4 cols) | Empirical t-SNE & PCA scatter plots | `Sines` (t-SNE col 1, PCA col 2), `Stocks` (t-SNE col 3, PCA col 4) × 7 models (same 7 methods) |

*(Note: No figures are provided for the `AR Gaussian`, `Energy`, or `Events` datasets, nor for the Section 5.3 source-of-gain ablations, in either the main paper or the appendix.)*

---

## Main Figure 1: Block Diagram & Training Scheme (`neurips2019_timegan.pdf`, p. 4)

* **PDF Location:** Section 4.2, p. 4 (referenced in Section 2 p. 3 and Section 4.3 p. 6).
* **Subfigures:** `(a) Block Diagram` (left) and `(b) Training Scheme` (right).
* **Axes / Empirical Data:** Non-empirical conceptual schematic (no numeric axes or datasets).

### Caption & Text Claims
* **Caption (p. 4):** *(a) Block diagram of component functions and objectives. (b) Training scheme; solid lines indicate forward propagation of data, and dashed lines indicate backpropagation of gradients.*
* **Text Claims (pp. 3, 6):** Figure 1(a) gives a high-level block diagram of TimeGAN's four components (embedding, recovery, generator, discriminator) and three objectives; Figure 1(b) illustrates the optimization mechanics of Eqs. (10)–(11) showing how $\mathcal{L}_R, \mathcal{L}_S, \mathcal{L}_U$ update parameters $\theta_e, \theta_r, \theta_g, \theta_d$.

### Visual / Diagram-Read Observations
* **Panel (a) — Block Diagram:**
  * Displays five rounded nodes: `Real Sequences` ($\in \mathcal{S} \times \prod_t \mathcal{X}$, red tint), `Reconstructions` ($\in \mathcal{S} \times \prod_t \mathcal{X}$, red tint), `Latent Codes` ($\in \mathcal{H}_{\mathcal{S}} \times \prod_t \mathcal{H}_t$, gray tint), `Random Vectors` ($\in \mathcal{Z}_{\mathcal{S}} \times \prod_t \mathcal{Z}_t$, blue tint), and `Classifications` ($\in [0, 1] \times \dots$, blue tint).
  * Four directed edges connect them: `Embedding` (red, Real → Latent), `Recovery` (red, Latent → Reconstructions), `Generate` (blue, Random Vectors → Latent), and `Discriminate` (blue, Latent → Classifications).
  * Three yellow objective cards on the right map losses to conceptual roles:
    1. `Unsupervised Loss` — *Learn distribution $\hat{p}(\mathbf{S}, \mathbf{X}_{1:T})$ directly* (linked via blue dashed brace to Discriminate/Classifications).
    2. `Supervised Loss` — *Learn conditionals $\hat{p}(\mathbf{X}_t \mid \mathbf{S}, \mathbf{X}_{1:t-1})$* (linked via dashed brace into `Latent Codes`).
    3. `Reconstruction Loss` — *Provide Latent Embedding Space* (linked via red dashed line connecting `Real Sequences` and `Reconstructions`).
  * **Notation mismatch observed:** `Latent Codes` writes $\prod_t \mathcal{H}_t$ and `Random Vectors` writes $\prod_t \mathcal{Z}_t$, whereas Sections 4.1–4.2 define these spaces as $\prod_t \mathcal{H}_{\mathcal{X}}$ and $\prod_t \mathcal{Z}_{\mathcal{X}}$.
* **Panel (b) — Training Scheme:**
  * Red autoencoder column: $\mathbf{s}, \mathbf{x}_{1:T} \to e \to \mathbf{h}_{\mathcal{S}}, \mathbf{h}_{1:T} \to r \to \tilde{\mathbf{s}}, \tilde{\mathbf{x}}_{1:T}$.
  * Blue adversarial column: $\mathbf{z}_{\mathcal{S}}, \mathbf{z}_{1:T} \to g \to \hat{\mathbf{h}}_{\mathcal{S}}, \hat{\mathbf{h}}_{1:T} \to d \to \tilde{y}_{\mathcal{S}}, \tilde{y}_{1:T}$.
  * Real codes $\mathbf{h}_{\mathcal{S}}, \mathbf{h}_{1:T}$ also route horizontally rightward into $d$.
  * Six dashed gradient backpropagation paths are drawn: $\frac{\partial \mathcal{L}_R}{\partial \theta_r} \to r$, $\frac{\partial \mathcal{L}_R}{\partial \theta_e} \to e$, $\frac{\partial \mathcal{L}_S}{\partial \theta_e} \to e$, $\frac{\partial \mathcal{L}_S}{\partial \theta_g} \to g$, $\frac{\partial \mathcal{L}_U}{\partial \theta_d} \to d$, and $\frac{\partial \mathcal{L}_U}{\partial \theta_g} \to g$.
  * **Key diagram vs. text/algorithm observations:**
    1. Panel (b) correctly **omits** any $\frac{\partial \mathcal{L}_S}{\partial \theta_r}$ gradient into $r$ (since $\mathcal{L}_S$ does not depend on $\theta_r$), matching the actual computational graph of Eq. (10) while contrasting with Appendix Algorithm 1 line 27 which writes $\nabla_{\theta_r}[\lambda \hat{\mathcal{L}}_S + \hat{\mathcal{L}}_R]$.
    2. Panel (b) omits the closed-loop forward arrow feeding real latent sequences $\mathbf{h}_{\mathcal{S}}, \mathbf{h}_{1:T}$ into $g$ (required to compute $g_{\mathcal{X}}(\mathbf{h}_{\mathcal{S}}, \mathbf{h}_{t-1}, \mathbf{z}_t)$ in Eq. 9); instead, the $\mathcal{L}_S$ gradient arrows originate from the horizontal wire between $\mathbf{h}_{\mathcal{S}}, \mathbf{h}_{1:T}$ and $\hat{\mathbf{h}}_{\mathcal{S}}, \hat{\mathbf{h}}_{1:T}$.

---

## Main Figure 2: RNN Instantiations — TimeGAN vs. C-RNN-GAN vs. RCGAN (`neurips2019_timegan.pdf`, p. 5)

* **PDF Location:** Section 4.3, p. 5 (referenced in Section 2 p. 3).
* **Subfigures:** `(a) TimeGAN`, `(b) C-RNN-GAN`, `(c) RCGAN`.
* **Axes / Empirical Data:** Non-empirical architecture diagram.

### Caption & Text Claims
* **Caption (p. 5):** *(a) TimeGAN instantiated with RNNs, (b) C-RNN-GAN, and (c) RCGAN. Solid lines denote function application, dashed lines denote recurrence, and orange lines indicate loss computation.*
* **Text Claims (p. 3):** Provides an illustrative standard-RNN parameterization of TimeGAN alongside C-RNN-GAN and RCGAN for architectural comparison.

### Visual / Diagram-Read Observations
* **Panel (a) — TimeGAN:**
  * Left red block (`Embedding` / `Recovery`): Static branch $\mathbf{s} \xrightarrow{e_{\mathcal{S}}} \mathbf{h}_{\mathcal{S}} \xrightarrow{r_{\mathcal{S}}} \tilde{\mathbf{s}}$; temporal branch $\mathbf{x}_t \xrightarrow{e_{\mathcal{X}}} \mathbf{h}_t \xrightarrow{r_{\mathcal{X}}} \tilde{\mathbf{x}}_t$ with $\mathbf{h}_{\mathcal{S}} \to \mathbf{h}_t$ and a dashed recurrent self-loop on $\mathbf{h}_t$. Orange $\mathcal{L}_R$ compares $(\mathbf{s}, \mathbf{x}_t)$ with $(\tilde{\mathbf{s}}, \tilde{\mathbf{x}}_t)$.
  * Orange $\mathcal{L}_S$ bridges $\mathbf{h}_t$ and $\hat{\mathbf{h}}_t$ only (temporal codes only, matching Eq. 9).
  * Right blue block (`Generate` / `Discriminate`): Static branch $\mathbf{z}_{\mathcal{S}} \xrightarrow{g_{\mathcal{S}}} \hat{\mathbf{h}}_{\mathcal{S}}$; temporal branch $\mathbf{z}_t \xrightarrow{g_{\mathcal{X}}} \hat{\mathbf{h}}_t$ with $\hat{\mathbf{h}}_{\mathcal{S}} \to \hat{\mathbf{h}}_t$ and dashed recurrent self-loop on $\hat{\mathbf{h}}_t$. Discriminator shows a **bidirectional** RNN ($\overrightarrow{c}_{\mathcal{X}} \to \overrightarrow{\mathbf{u}}_t$ and $\overleftarrow{c}_{\mathcal{X}} \to \overleftarrow{\mathbf{u}}_t$, both with dashed recurrent loops) feeding $d_{\mathcal{X}} \to \tilde{y}_t$, plus static head $\hat{\mathbf{h}}_{\mathcal{S}} \xrightarrow{d_{\mathcal{S}}} \tilde{y}_{\mathcal{S}}$, topped by orange $\mathcal{L}_U$.
  * **Diagram simplifications observed:** Only synthetic codes $(\hat{\mathbf{h}}_{\mathcal{S}}, \hat{\mathbf{h}}_t)$ are wired into the discriminator (the real-code path from $\mathbf{h}_{\mathcal{S}}, \mathbf{h}_t$ into $d$ is omitted for visual clarity), and the sampling-time recovery path $(\hat{\mathbf{h}}_{\mathcal{S}}, \hat{\mathbf{h}}_t) \to r$ is deferred to Appendix Figure 1(b).
* **Panel (b) — C-RNN-GAN:**
  * `Generate`: $\mathbf{z}_t \xrightarrow{g_{\mathcal{X}}} \hat{\mathbf{h}}_t$ (dashed self-loop) $\xrightarrow{r_{\mathcal{X}}} \hat{\mathbf{x}}_t$, with a **dashed feedback arrow from $\hat{\mathbf{x}}_t$ back into $\hat{\mathbf{h}}_t / g_{\mathcal{X}}$** depicting open-loop conditioning on the previous generated feature vector.
  * `Discriminate`: Bidirectional RNN ($\overrightarrow{c}_{\mathcal{X}}, \overleftarrow{c}_{\mathcal{X}}$) directly in feature space ($\hat{\mathbf{x}}_t \to \overrightarrow{\mathbf{u}}_t, \overleftarrow{\mathbf{u}}_t \xrightarrow{d_{\mathcal{X}}} \tilde{y}_t \to \mathcal{L}_U$). No static branch, no embedding space, no $\mathcal{L}_R$, no $\mathcal{L}_S$.
* **Panel (c) — RCGAN:**
  * `Generate`: Both $\mathbf{z}_t$ and static conditioning input $\mathbf{s}$ enter $g_{\mathcal{X}} \to \hat{\mathbf{h}}_t$ (dashed self-loop, **no** feedback arrow from $\hat{\mathbf{x}}_t$ back to $g_{\mathcal{X}}$) $\xrightarrow{r_{\mathcal{X}}} \hat{\mathbf{x}}_t$.
  * `Discriminate`: **Unidirectional** RNN ($\hat{\mathbf{x}}_t, \mathbf{s} \xrightarrow{c_{\mathcal{X}}} \mathbf{u}_t \xrightarrow{d_{\mathcal{X}}} \tilde{y}_t \to \mathcal{L}_U$). Note that although $\mathbf{s}$ is drawn as a conditioning input here, Appendix Table 1 leaves `Mixed-variables` unchecked for RCGAN because RCGAN conditions on observed $\mathbf{s}$ rather than jointly generating static and temporal variables.

---

## Main Figure 3: t-SNE Visualization on Sines and Stocks (`neurips2019_timegan.pdf`, p. 8)

* **PDF Location:** Section 5.2, p. 8.
* **Layout & Panels:** 2 rows × 7 columns:
  * **Row 1:** `Sines` (t-SNE).
  * **Row 2:** `Stocks` (t-SNE).
  * **Columns `(a)`–`(g)` (verbatim labels):** `(a) TimeGAN`, `(b) RCGAN`, `(c) CRNNGAN` *(hyphens omitted vs. `C-RNN-GAN` in text/tables)*, `(d) T-Forcing`, `(e) P-Forcing`, `(f) WaveNet`, `(g) WaveGAN`.
* **Axes / Legend:** Every subplot has title `t-SNE plot`, x-axis `x-tsne`, y-axis `y_tsne`, red dots = `Original`, blue dots = `Synthetic`.

### Caption & Text Claims
* **Caption (p. 8):** *t-SNE visualization on Sines ($1^{\text{st}}$ row) and Stocks ($2^{\text{nd}}$ row). Each column provides the visualization for each of the 7 benchmarks. Red denotes original data, and blue denotes synthetic. Additional and larger t-SNE and PCA visualizations can be found in the Supplementary Materials.*
* **Main-Text Claims (p. 8):** *"In Figure 3, we observe that synthetic datasets generated by TimeGAN show markedly better overlap with the original data than other benchmarks using t-SNE for visualization (PCA analysis can be found in the Supplementary Materials). In fact, we [sic: missing verb 'see'] (in the first column) that the blue (generated) samples and red (original) samples are almost perfectly in sync."*

### Plot-Read Observations (Verified via High-Res Crop)
* **Direct correspondence with Appendix Figure 2:** All 14 subplots in Main Figure 3 are **exact duplicates** (transposed and scaled down) of Column 1 (`Sines` t-SNE, rows 1–7) and Column 3 (`Stocks` t-SNE, rows 1–7) in Appendix Figure 2. Detailed per-model t-SNE + PCA observations are consolidated in the Appendix Figure 2 section below.
* **Readability note:** At native page scale in Main Figure 3, axis tick numbers and legends are tiny (~2–3 pt); high-resolution cropping confirms identical data points and axis limits to Appendix Figure 2.
* **Visual check against "almost perfectly in sync":**
  * On `Sines` (Row 1), `(a) TimeGAN` indeed exhibits the densest red–blue intermingling across the entire crescent manifold, with `(b) RCGAN` a close visual second (matching Table 2 Discriminative Scores `.011` vs. `.022`), while `(c) CRNNGAN`, `(d) T-Forcing`, `(e) P-Forcing`, `(f) WaveNet`, and `(g) WaveGAN` all exhibit stark spatial separation or concentrated rings/clusters.
  * On `Stocks` (Row 2), `(a) TimeGAN` tracks the winding red filaments much better than all baselines, though in zoomed inspection blue still condenses slightly along narrower centerlines of several red bands and misses a few small red islands (e.g., far-left around `(-16, 8)` and bottom `(5, -15)`).

---

## Appendix Figure 1: Training-Time & Sampling-Time Block Diagrams (`NeurIPS_TimeGAN_Appendix_equal_contrib.pdf`, p. 2)

* **PDF Location:** Appendix, "Additional Illustrations", p. 2.
* **Subfigures:** `(a) Training Time` (left: `TimeGAN`; right: `C-RNN-GAN & RCGAN`) and `(b) Sampling Time` (left: `TimeGAN`; right: `C-RNN-GAN & RCGAN`).
* **Axes / Empirical Data:** Non-empirical architecture & data-flow schematic.

### Caption & Text Claims
* **Caption (Appendix p. 2):** *Block diagram of our proposed method (TimeGAN), shown here in comparison with existing methods (C-RNN-GAN and RCGAN) during (a) training time, as well as (b) sampling time. Solid lines indicate forward propagation of data, and dashed lines indicate backpropagation of gradients.*
* **Text Claims (Appendix p. 2):** Contrasts TimeGAN's latent-space training and sampling data flow against standard feature-space GAN training and sampling in C-RNN-GAN and RCGAN.

### Visual / Diagram-Read Observations
* **Panel (a) — Training Time:**
  * Left side (`TimeGAN`) duplicates Main Figure 1(b) verbatim.
  * Right side (`C-RNN-GAN & RCGAN`) shows $\mathbf{z}_{\mathcal{S}}, \mathbf{z}_{1:T} \to g \to \hat{\mathbf{s}}, \hat{\mathbf{x}}_{1:T} \to d \to \tilde{y}_{\mathcal{S}}, \tilde{y}_{1:T}$, with real $\mathbf{s}, \mathbf{x}_{1:T} \to d$, and only two gradient paths ($\frac{\partial \mathcal{L}_U}{\partial \theta_d}$ and $\frac{\partial \mathcal{L}_U}{\partial \theta_g}$).
  * **Inconsistency with Appendix Table 1:** Panel (a) and Panel (b) depict `C-RNN-GAN & RCGAN` taking static noise $\mathbf{z}_{\mathcal{S}}$ and generating static outputs $\hat{\mathbf{s}}$, even though Appendix Table 1 leaves `Mixed-variables` unchecked for both C-RNN-GAN and RCGAN (and Main Fig. 2(b) omits $\mathbf{s}$ entirely for C-RNN-GAN).
* **Panel (b) — Sampling Time:**
  * `TimeGAN`: $\mathbf{z}_{\mathcal{S}}, \mathbf{z}_{1:T} \to g \to \hat{\mathbf{h}}_{\mathcal{S}}, \hat{\mathbf{h}}_{1:T} \to r \to \hat{\mathbf{s}}, \hat{\mathbf{x}}_{1:T}$. Note that this diagram **correctly** feeds synthetic codes $\hat{\mathbf{h}}_{\mathcal{S}}, \hat{\mathbf{h}}_{1:T}$ into recovery network $r$, exposing the missing-hat typo in Appendix Algorithm 1 line 38 (which erroneously writes $r_{\mathcal{S}}(\mathbf{h}_{n,\mathcal{S}}), r_{\mathcal{X}}(\mathbf{h}_{n,t})$).
  * `C-RNN-GAN & RCGAN`: $\mathbf{z}_{\mathcal{S}}, \mathbf{z}_{1:T} \to g \to \hat{\mathbf{s}}, \hat{\mathbf{x}}_{1:T}$ directly without a recovery network.

---

## Appendix Figure 2: Larger t-SNE and PCA Visualizations on Sines and Stocks (`NeurIPS_TimeGAN_Appendix_equal_contrib.pdf`, p. 5)

* **PDF Location:** Appendix, "Additional Visualizations with t-SNE and PCA", p. 5.
* **Layout & Panels:** 7 rows × 4 columns (28 scatter plots total):
  * **Column 1:** `Sines` — `t-SNE plot` (`x-tsne`, `y_tsne`) *(identical to Main Fig. 3 Row 1)*.
  * **Column 2:** `Sines` — `PCA plot` (`x-pca`, `y_pca`).
  * **Column 3:** `Stocks` — `t-SNE plot` (`x-tsne`, `y_tsne`) *(identical to Main Fig. 3 Row 2)*.
  * **Column 4:** `Stocks` — `PCA plot` (`x-pca`, `y_pca`).
  * **Row order (given only in caption; no printed row headers on the figure):** (1) `TimeGAN`, (2) `RCGAN`, (3) `C-RNN-GAN`, (4) `T-Forcing`, (5) `P-Forcing`, (6) `WaveNet`, (7) `WaveGAN`.
  * **Legend (all 28 panels):** Red translucent dots = `Original`, blue translucent dots = `Synthetic`.

### Caption & Text Claims
* **Caption (Appendix p. 5):** *t-SNE ($1^{\text{st}}$ column) and PCA ($2^{\text{nd}}$ column) visualizations on Sines, and t-SNE ($3^{\text{rd}}$ column) and PCA ($4^{\text{th}}$ column) visualizations on Stocks. Each row provides the visualization for each of the 7 benchmarks, ordered as follows: (1) TimeGAN, (2) RCGAN, (3) C-RNN-GAN, (4) T-Forcing, (5) P-Forcing, (6) WaveNet, and (7) WaveGAN. Red denotes original data, and blue denotes synthetic.*
* **Text Claims (Main p. 6 & p. 8):** Applied to original and synthetic datasets after *"flattening the temporal dimension"* to provide a qualitative assessment of diversity (desideratum 1). No t-SNE hyperparameters (perplexity, iterations, subsample size) or PCA flattening details are given.

### Plot-Read Observations (Verified via High-Res Crops of Rows 1–4 and Rows 5–7)

| Row / Model | Col 1: `Sines` t-SNE (Axes & Overlap) | Col 2: `Sines` PCA (Axes & Overlap) | Col 3: `Stocks` t-SNE (Axes & Overlap) | Col 4: `Stocks` PCA (Axes & Overlap) |
| :--- | :--- | :--- | :--- | :--- |
| **1. `TimeGAN`** | `x∈[-20,20]`, `y∈[-20,16]`. Dense red–blue intermingling across the full crescent manifold; best visual overlap of all 7 models. | `x∈[-0.6,1.0]`, `y∈[-0.12,0.22]`. Blue covers the red core (`x∈[-0.45,0.65]`, `y∈[-0.10,0.12]`) well; slight under-coverage of far-right/upper-left tails (`x>0.65`, `x<-0.45`) and a few blue upward outliers near `(-0.25, 0.20)`. | `x∈[-18,20]`, `y∈[-17,22]`. Blue closely tracks the winding multi-segment red trajectories, though forming slightly tighter centerlines in places and missing a few small isolated red clusters (`(-16,8)`, `(5,-15)`). | `x∈[-1.5,2.6]`, `y∈[-0.20,0.21]`. **Ribbon collapse observed:** blue spans `x∈[-1.2,2.1]` along a narrow wavy ribbon (`y∈[-0.10,0.06]`), under-covering the red cloud's full vertical spread (`y∈[-0.18,0.18]`) and right tail (`x∈[2.1,2.5]`). |
| **2. `RCGAN`** | `x∈[-18,20]`, `y∈[-16,20]`. Very strong overlap across the manifold, visually close to TimeGAN (consistent with Table 2 `.022` vs. `.011`), with slightly more patchy red/blue clusters. | `x∈[-0.6,1.0]`, `y∈[-0.15,0.23]`. Good core coverage; slightly more blue vertical scatter/overshoot at top-left (`y≈0.20`) and bottom (`y≈-0.14`) than TimeGAN. | `x∈[-20,18]`, `y∈[-18,20]`. Moderate-to-good overlap along main lobes and lower-right tail, visibly noisier/more separated than TimeGAN (matching `.196` vs. `.102`). | `x∈[-1.5,2.6]`, `y∈[-0.20,0.21]`. Spans `x∈[-1.2,2.2]` with wider vertical spread (`y∈[-0.10,0.12]`) than TimeGAN, but exhibits heavy blue mode concentration in a dense blob at `x∈[-1.0,-0.4]`, `y∈[-0.04,0.06]`. |
| **3. `C-RNN-GAN`** | `x∈[-20,24]`, `y∈[-22,20]`. Strong separation: large blue-only region on left (`x<0`) and red-only region on right/bottom (`x>0`); partial overlap only at upper-right. | `x∈[-0.6,1.0]`, `y∈[-0.21,0.20]`. Severe shape distortion: blue forms a sharp U-shaped/looped band dropping to `y=-0.20` (well below red support `y≥-0.10`). | `x∈[-20,22]`, `y∈[-16,25]`. Blue collapses into thin 1D snake-like arcs that drift off the red distribution (long disjoint blue arc across bottom `y∈[-15,-5]`). | `x∈[-1.3,2.6]`, `y∈[-0.19,0.20]`. Extreme 1D manifold collapse: blue lies on a single smooth S-curve from `(-1.2,0.0)` to `(1.8,0.05)`, capturing almost zero vertical variance and missing `x>1.8`. |
| **4. `T-Forcing`** | `x∈[-23,18]`, `y∈[-16,24]`. Total separation (matching `.495`): blue triangular blob upper-left/center vs. disjoint red crescent lower-right. | `x∈[-0.6,0.9]`, `y∈[-0.12,0.21]`. Catastrophic mode collapse: all blue points concentrate in a tiny V-shaped speck near `(0.40, 0.12)`, covering <2% of the red cloud. | `x∈[-18,18]`, `y∈[-20,20]`. Thin blue 1D loops trace some outer red arcs while cutting across empty interior regions. | `x∈[-1.4,2.6]`, `y∈[-0.32,0.32]`. Expanded y-axis due to blue vertical spikes up to `±0.30` around `x∈[-1.1,0.5]`, collapsing into a thin line for `x∈[0.5,2.1]`. |
| **5. `P-Forcing`** | `x∈[-17,21]`, `y∈[-21,18]`. Near-total separation (matching `.430`): diagonal blue strip cleanly split from red clusters at top-center and bottom-left. | `x∈[-0.6,0.7]`, `y∈[-0.12,0.16]`. Severe mode collapse: all blue points collapse into a tiny vertical pill at `x∈[-0.12,-0.05]`, `y∈[0.00,0.08]`. | `x∈[-22,20]`, `y∈[-17,20]`. Disjoint blue loops separated from broad red bands. | `x∈[-1.5,2.6]`, `y∈[-0.19,0.22]`. Blue collapses onto a thin wavy 1D curve over `x∈[-1.0,1.7]`, missing vertical dispersion and `x>1.7`. |
| **6. `WaveNet`** | `x∈[-18,19]`, `y∈[-18,18]`. Dense concentric blue center encircled by separated red outer arcs. | **`x∈[-1.6,1.3]`, `y∈[-0.75,1.05]` — SCALE ANOMALY!** Red `Original` cloud itself spans `y∈[-0.75,0.90]` (5–8× wider vertically than all other 6 `Sines` PCA rows `[-0.12,0.20]`), and blue spills far left to `x=-1.5`. | `x∈[-17,21]`, `y∈[-18,19]`. Broad disjoint red zones (upper-left) and blue zones (lower/right). | `x∈[-1.5,2.6]`, `y∈[-0.20,0.21]`. Fragmented diagonal/vertical blue clumps missing `x>1.7` and `x∈[-0.5,0.3]`. |
| **7. `WaveGAN`** | `x∈[-18,22]`, `y∈[-19,19]`. Poor overlap: thin blue arcs ring the perimeter/bottom while red fills the upper-left interior. | `x∈[-0.6,0.9]`, `y∈[-0.15,0.21]`. Severe 1D closed-loop/figure-8 ribbon extending outside the red core to `(0.85, 0.14)` and `(0.4, -0.12)`. | `x∈[-17,22]`, `y∈[-20,21]`. Partial center-right overlap, but long disjoint blue arcs along perimeter and bottom-left. | `x∈[-1.5,2.6]`, `y∈[-0.21,0.20]`. Sweeping blue arch peaking near `(0.2, 0.08)` and plunging to `(-0.7, -0.19)`, failing to match vertical red bands and missing `x>2.0`. |

### Key Cross-Panel Findings (Plot-Read vs. Paper Claims)
1. **PCA Reveals Under-Dispersed Ribbon on `Stocks` Even for `TimeGAN`:** While Main p. 8 emphasizes that TimeGAN's t-SNE overlap on `Sines` and `Stocks` is *"almost perfectly in sync"*, inspecting Appendix Fig. 2 Row 1 Col 4 (`Stocks` PCA) shows TimeGAN's generated samples form a visibly narrower wavy ribbon (`y_pca ∈ [-0.10, 0.06]`) than the broader vertically banded `Original` cloud (`y_pca ∈ [-0.18, 0.18]`), and under-cover `x_pca ∈ [2.1, 2.5]`. Notably, all 6 baseline models collapse even more severely on `Stocks` PCA (thin 1D curves for C-RNN-GAN/P-Forcing/WaveGAN, dense blob concentration for RCGAN, erratic spikes for T-Forcing, fragmented bands for WaveNet).
2. **`WaveNet` `Sines` PCA Axis-Scale Anomaly (Row 6, Col 2):** In Rows 1–5 and 7, the `Original` `Sines` PCA cloud consistently sits within `x-pca ∈ [-0.6, 0.9]`, `y_pca ∈ [-0.12, 0.20]`. In Row 6 (`WaveNet`), however, the exact same `Original` `Sines` dataset spans `x-pca ∈ [-0.6, 1.1]`, `y_pca ∈ [-0.75, 0.90]` (with synthetic points reaching `x-pca = -1.5, y_pca = 1.0`). This indicates an inconsistent data scale (e.g., unnormalized `[-1, 1]` vs. `[0, 1]`), different flattening, or joint-fit PCA perturbation unique to the WaveNet `Sines` plot.
3. **Axis-Label Formatting & Missing Datasets:** Every subplot mixes hyphen and underscore axis labels (`x-tsne` vs. `y_tsne`; `x-pca` vs. `y_pca`), lacks printed row titles on Appendix Fig. 2, and omits both `Energy` (29-dim) and `Events` (54-dim) entirely from visual evaluation.
