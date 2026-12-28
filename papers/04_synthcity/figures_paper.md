# Figures Extracted from Paper: SynthCity (`arXiv:2301.07573v1`)

**Total Figures in Paper:** 2 (both conceptual/architectural diagrams; **0 empirical plots**; **0 inline TikZ figures**; **0 appendix figures**).
All figures were verified against both `tex_src/main.tex` and visual inspection of `tex_src/fig/synthcity_Fig1.pdf`, `tex_src/fig/synthcity_Fig2.pdf`, and rendered pages 2 and 4 of `2301.07573v1.pdf`.

---

## Figure 1 — Problem Settings to Algorithms Mapping (`fig/synthcity_Fig1.pdf`)

* **LaTeX Label / Location:** `\label{fig:1}` (`tex_src/main.tex` lines 66–71; rendered on page 2 of `2301.07573v1.pdf`).
* **Referenced in Text:** Section 2 ("The software challenge for synthetic data", p. 2, line 77).
* **Exact Caption:**
  > "Synthcity covers diverse problem settings by mapping different data modalities and use cases to a host of deep learning and traditional data generation algorithms."
* **Figure Type:** Conceptual architecture / capability-mapping diagram (non-empirical).
* **Axes / Plotted Datasets / Plotted Models / Numeric Values:** N/A (schematic diagram with no axes, datasets, or quantitative measurements).
* **Exact Visual Content (Left → Center → Right):**
  * **Left column — `Problem settings`** (two sub-panels feeding arrows into the central Synthcity block):
    * **`Data Modality`** (orange header box + orange right arrow):
      * `Static data`
      * `Regular time series`
      * `Irregular time series`
      * `Censored data`
      * `Composite data`
    * **`Use cases`** (coral/red header box + coral right arrow):
      * `ML Fairness`
      * `Privacy`
      * `Data augmentation`
  * **Center pillar:** Vertical lavender block labeled **`Synthcity`**.
  * **Right column — `Algorithms`** (five right-pointing arrows exiting `Synthcity` into two algorithm families):
    * **`Deep Learning`** (teal header box, 4 arrows):
      * `Architecture: ResNet, CNN, Transformer, etc.`
      * `Loss function: ELBO, likelihood, Wasserstein dist., etc.`
      * `Regularizer: re-identifiability, causal DAG, etc.`
      * `Training paradigm: noisy gradient, training-by-sampling, etc.`
    * **`Traditional`** (light blue header box, 1 arrow):
      * `Bayesian Networks, mixture models, etc.`
* **Scientific / Software Claim:** Visualizes the two interlinked software-engineering challenges motivating Synthcity (Section 2): (1) diverse problem settings formed by crossing data modalities with use cases, and (2) contextual model choice requiring a modular, composable collection of deep-learning building blocks and traditional probabilistic models rather than isolated single-paper repositories.

---

## Figure 2 — Standard SynthCity Workflow (`fig/synthcity_Fig2.pdf`)

* **LaTeX Label / Location:** `\label{fig:2}` (`tex_src/main.tex` lines 155–160; rendered on page 4 of `2301.07573v1.pdf`).
* **Referenced in Text:** Section 3.1 ("Overview of the synthcity workflow", pp. 3–4, line 143).
* **Exact Caption:**
  > "Standard workflow of generating and evaluating synthetic data with synthcity."
* **Figure Type:** Software architecture / pipeline flowchart (non-empirical).
* **Axes / Plotted Datasets / Plotted Models / Numeric Values:** N/A (workflow diagram with no axes, datasets, or numeric values).
* **Exact Visual Content (Left → Right):**
  * **Inputs (left):**
    * Database cylinder: `Input real data`
    * Document shape: `Metadata`
  * **Stage 1 (`1. Loading data`):** Both `Input real data` and `Metadata` connect into an orange box:
    * Box text: `DataLoader (static, time series, survival, etc.)`
    * Monospace package path below box: `synthcity.plugins.core.dataloader`
  * **Stage 2 (`2. Training a generator plugin`):** Upper output arrow from `DataLoader` enters a blue box:
    * Box text: `PlugIn (generative models)` *(capitalized `PlugIn` in diagram vs. `Plugin` in Section 3.1 prose)*
    * Monospace package path below box: `synthcity.plugins`
  * **Stage 3 (`3. Generate synthetic data`):** Output arrow from `PlugIn` enters a dashed cylinder:
    * Cylinder text: `Synthetic Data`
  * **Stage 4 (`4. Evaluate synthetic data`):** Two inputs enter a green box:
    * Upper arrow from `Synthetic Data`
    * Lower direct arrow from `DataLoader` (passing real data + metadata directly to evaluation)
    * Box text: `Metrics (fidelity, utility, privacy, etc.)`
    * Monospace package path below box: `synthcity.metrics`
* **Scientific / Software Claim & Audit Note:** Depicts the four-step API workflow (`DataLoader` → `PlugIn` → `Synthetic Data` → `Metrics`), wrapped by a `Benchmark` class in Section 3.1 prose. **Key Stage-1 audit observation:** Figure 2 depicts a single `DataLoader` feeding both `PlugIn` training and `Metrics` evaluation with no train/test holdout split box shown; whether `Metrics` or `Benchmark` internally performs a holdout/CV split (and how temporal/entity ordering is handled) is unspecified in the paper and must be audited in Stage 2.
