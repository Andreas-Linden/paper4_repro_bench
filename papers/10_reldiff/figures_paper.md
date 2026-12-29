# RelDiff (`arXiv:2506.00710v1`) — Complete Figure Extraction (Stage 1: Paper-Only)

This document inventories **all 4 compiled figures** spanning **all 10 source figure files** in the local arXiv v1 bundle (`tex_src/main.tex`, `tex_src/appendix.tex`, `tex_src/figures/**/*`, and `2506.00710v1.pdf`, 21 pages). Every source image/PDF file and its compiled rendering inside `2506.00710v1.pdf` was visually inspected directly via `read_file`. For empirical plots, **caption/text claims** are strictly separated from **plot-read values** (and vector-stream coordinates where directly encoded in matplotlib PDFs).

> **Inventory Summary:**
> - **Compiled Figures:** **4** (`Figure 1`, `Figure 2(a–d)`, `Figure 3`, `Figure 4(a–d)`).
> - **Source Figure Files:** **10** (`1` flowchart PDF + `4` F1 hierarchical blockmodel PNGs + `1` relational-$\Delta$ error-bar PDF + `4` DCR histogram PDFs).
> - **Formal Algorithms:** **1** (`Algorithm 1: Training`, Sec. 4.4, p. 6; documented in [audit.md](audit.md) Sections 1.2 & 1.3).

| Compiled Figure | Subfigures / Source Files (10 Total) | LaTeX Label & Page | Category |
| :---: | :--- | :--- | :--- |
| **Figure 1** | `figures/reldiff_flowchart.pdf` (1 file) | `fig:architecture` (Sec. 4, p. 4) | Conceptual architecture flowchart |
| **Figure 2** | `figures/graph_structure/f1_blockmodel.png` **(a)**<br>`figures/graph_structure/f1_blockmodel_sbm.png` **(b)**<br>`figures/graph_structure/f1_blockmodel_bjdd.png` **(c)**<br>`figures/graph_structure/f1_blockmodel_clava.png` **(d)** (4 files) | `fig:structures` (`subfig:structures-{original,sbm,bjdd,clava}`, Sec. 4.2, p. 5) | Empirical graph-topology visualization (F1 dataset) |
| **Figure 3** | `figures/relational-delta.pdf` (1 file) | `fig:relational-delta` (Sec. 5.2 `wrapfigure`, rendered on p. 9 next to Sec. 6) | Empirical quantitative error-bar plot (SyntheRela C2ST vs. C2ST-Agg) |
| **Figure 4** | `figures/dcr/household_dcr.pdf` **(a)**<br>`figures/dcr/individual_dcr.pdf` **(b)**<br>`figures/dcr/transaction_dcr.pdf` **(c)**<br>`figures/dcr/order_dcr.pdf` **(d)** (4 files) | `fig:dcr` (`subfig:dcr-{household,individual,transaction,order}`, App. D.2, p. 21) | Empirical privacy distribution histograms (California & Berka DCR) |

---

## Figure 1 — RelDiff Framework Overview (1 Source File)
- **LaTeX label / Source file / Compiled page:** `fig:architecture` | `tex_src/figures/reldiff_flowchart.pdf` | Section 4 (Method), p. 4.
- **Type:** Conceptual architecture and training/generation pipeline flowchart (non-empirical).
- **Caption (verbatim):** *"**RelDiff framework overview**. RelDiff applies forward diffusion to mixed-type attributes within each relational table and performs joint reverse denoising across tables, conditioned on the relational entity graph and node neighborhoods. Learnable embeddings handle dimension tables (e.g., Products), and a sampled synthetic entity graph guides the generation process."*
- **Axes / Plotted Datasets / Plotted Models:** None (illustrative 3-table e-commerce schema: `Transactions`, `Products`, `Customer`).
- **Visual Elements (read directly from `reldiff_flowchart.pdf` and compiled p. 4):**
  - Divided into a white left background (`Learning`) and a light-gray right background (`Generation`), joined by a central dashed rounded box labeled `Network`.
  - **Top Branch — Graph Structure Learning & Sampling:**
    - Left (`\mathcal{E}`): Tripartite foreign-key entity graph connecting 3 brown `Products` box icons (labeled `1, 2, 3`), 6 blue `Transactions` double-arrow nodes, and 4 green `Customer` person icons via directed arrows.
    - Arrow `Non-parametric Structural Learning` $\to$ `Bayesian SBM` box (`b^*`): Nodes partitioned into rectangular color-coded blocks (brown blocks for products, blue blocks for transactions, green blocks for customers) with bundled block-to-block edges.
    - Arrow `Sample new Graph` $\to$ generated synthetic entity graph (`\mathcal{E}' \sim p(\mathcal{E} \mid b^*)`, dashed edges connecting the same typed node sets), which feeds downward into `Network` and curves rightward into the generated table links (`Transactions` $\leftrightarrow$ `Products` and `Transactions` $\leftrightarrow$ `Customer`).
  - **Bottom Branch — Attribute Diffusion (`Learning` $\to$ `Network` $\to$ `Generation`):**
    - Left (`\mathcal{V}_0`): Three tables (`Transactions` in blue, `Products` in yellow, `Customer` in green) with foreign-key connectors from a highlighted `Transactions` row to one `Products` row and one `Customer` row.
    - **Dimension Table Path (`Products`, yellow):** Bypasses forward diffusion completely via a yellow arrow labeled `Lookup Embedding` directly into the top encoder trapezoid (`TRAN`, yellow). Crucially, `Products` has **no** corresponding `TRF.` decoder on the output side and appears unchanged on the right (`Generation`).
    - **Fact / Entity Table Path (`Transactions`, `Customer`):** Passes through `Forward Diffusion` (`q(\mathcal{V}_t \mid \mathcal{V}_0)`) into noisy state `\mathcal{V}_1` containing circular `x_1^{\text{num}}` and rectangular `x_1^{\text{cat}}` inputs, which enter the blue (`SFOR`) and green (`MERS`) encoder trapezoids.
    - **Central `Network` Box:** Vertically stacked per-table transformer encoders (`TRAN` yellow, `SFOR` blue, `MERS` green, spelling `TRANSFORMERS`) $\to$ shared vertical `GNN` block (conditioned on graph `\mathcal{E}'`) $\to$ vertical `MLP` block $\to$ two per-table decoder trapezoids (`TRF.` blue for `Transactions`, `TRF.` green for `Customer`).
    - **Output & Reverse Diffusion (`\mathcal{V}_t` $\to$ `\mathcal{V}' \sim p(\mathcal{V})`):** Decoders emit denoised numerical/categorical pairs `(\hat{x}_t^{\text{num}}, \hat{x}_t^{\text{cat}})` (blue for `Transactions`, green for `Customer`), which feed through `Reverse Diffusion` to reconstruct the synthetic `Transactions` and `Customer` tables alongside the fixed `Products` table and reconstructed foreign keys from `\mathcal{E}'`.
- **Numeric Values (Caption / Text vs. Plot):** None (toy schematic depicts 3 `Products`, 6 `Transactions`, 4 `Customer` entities).
- **Exact Scientific Claim:** RelDiff decouples relational database synthesis into (1) nonparametric Bayesian SBM foreign-key structure generation (`\mathcal{E}' \sim p(\mathcal{E} \mid b^*)`), (2) fixed-vocabulary learnable lookup embeddings for dimension tables (`Products`), and (3) joint mixed-type (numerical + categorical) reverse diffusion over all non-dimension tables conditioned on the entity graph via a per-table Transformer + shared GNN + MLP architecture.

---

## Figure 2 — Hierarchical Structure of the F1 Dataset (4 Source Files: Panels a–d)
- **LaTeX label / Source files / Compiled page:** `fig:structures` | Sec. 4.2 (Graph Structure Generation), p. 5:
  - **Figure 2(a)** (`subfig:structures-original`): `tex_src/figures/graph_structure/f1_blockmodel.png` — *Original dataset*
  - **Figure 2(b)** (`subfig:structures-sbm`): `tex_src/figures/graph_structure/f1_blockmodel_sbm.png` — *$2K+$SBM (Ours)*
  - **Figure 2(c)** (`subfig:structures-bjdd`): `tex_src/figures/graph_structure/f1_blockmodel_bjdd.png` — *Bipartite $2K$*
  - **Figure 2(d)** (`subfig:structures-clava`): `tex_src/figures/graph_structure/f1_blockmodel_clava.png` — *ClavaDDPM*
- **Type:** Empirical qualitative visualization of relational entity graph topology using circular hierarchical edge-bundling radial tree layouts (nested SBM community/hierarchy plots, characteristic of `graph-tool` hierarchical blockmodel rendering).
- **Caption (verbatim):** *"**Hierarchical structure** of the F1 dataset. Our SBM-based method preserves the F1 dataset's foreign key graph's joint degree distribution and hierarchy. In contrast, the bipartite $2K$-graph approach (Xu et al., 2023) loses this structure despite matching degree distributions, and ClavaDDPM, by implicitly modeling the structure, retains some hierarchy but not the degrees."*
- **Axes / Plotted Dataset / Plotted Models:**
  - **Axes:** None (circular perimeter represents graph nodes ordered by table and nested SBM block membership; interior bundled radial curves represent foreign-key edges routed through inferred hierarchical block levels).
  - **Dataset:** **F1** (`9` tables, `74,063` rows, `13` FK relationships, max depth `3` per Table 5).
  - **Methods compared (4):** `Original dataset`, `$2K+$SBM (Ours)`, `Bipartite 2K` (Xu et al., 2023), `ClavaDDPM` (Pang et al., 2024).
- **Visual Inspection of All 4 Source PNGs (Plot-Read Qualitative Findings):**
  - **Color-coded peripheral sectors** correspond to F1 tables around the unit circle: pale blue/lavender (left, largest sector), light green (upper-left), salmon/coral pink (upper-right, second-largest sector), narrow steel-blue/red/orange slices (right ~3 o'clock), dark green (lower-right), and purple (bottom).
  - **Panel (a) — `f1_blockmodel.png` (`Original dataset`):** Displays rich, multi-level nested tree branching (`3–4` hierarchy levels) inside every major sector, subdividing into dozens of fine leaf bundles along the circumference (especially dense branching in the salmon/pink top-right, pale-blue left, purple bottom, light-green top-left, and dark-green lower-right sectors).
  - **Panel (b) — `f1_blockmodel_sbm.png` (`2K+SBM (Ours)`):** Preserves the exact outer sector arc lengths (reflecting identical row counts and degree sequences) AND reproduces deep, multi-level hierarchical branching across all major colored sectors (salmon, light green, pale blue, purple, dark green, and right-side slices), visually closely mirroring Panel (a) with slightly smoothed secondary sub-branches and one thin orange cross-chord between the right orange slice and the top light-green/salmon boundary.
  - **Panel (c) — `f1_blockmodel_bjdd.png` (`Bipartite 2K`):** Preserves the exact outer sector arc lengths (matching table sizes/degrees), but **completely destroys internal hierarchical modularity**: every major sector collapses into a single flat fan/spoke radiating directly from the center with zero intermediate tree branching (except minimal splitting inside the narrow red/orange right slices).
  - **Panel (d) — `f1_blockmodel_clava.png` (`ClavaDDPM`):** Recovers partial coarse hierarchy (`2–3` coarse branches in the salmon top-right and pale-blue left sectors), but loses fine-grained leaf sub-clusters, collapses the purple, light-green, and dark-green sectors into flat single fans, and visibly alters outer arc proportions (e.g., expanded dark-green/salmon/pale-blue arc widths relative to Panel (a)), consistent with non-exact cardinality/degree preservation (cf. Table 1 F1 Cardinality = `88.45 ± 3.05` for ClavaDDPM vs. `100.0` for RelDiff).
- **Caption/Text vs. Plot-Read Numeric Values:** No numeric values are printed on Figure 2 or in its caption; quantitative F1 graph fidelity is reported in Table 1 (`Cardinality`: ClavaDDPM `88.45 ± 3.05`, RelDiff `100.0`; `1-HOP`: `79.35` vs. `93.46`; `2-HOP`: `84.18` vs. `95.91`).
- **Exact Scientific Claim:** Conditioning microcanonical degree-corrected edge sampling on a nested hierarchical SBM partition (`2K+SBM`) preserves both exact joint degree distributions and higher-order hierarchical/modular database structure, whereas bipartite `2K` random graphs discard hierarchical organization and ClavaDDPM loses exact degree distributions and fine-grained hierarchy.

---

## Figure 3 — Comparing Single and Multi-Table C2ST Performance (1 Source File)
- **LaTeX label / Source file / Compiled page:** `fig:relational-delta` | `tex_src/figures/relational-delta.pdf` | Section 5.2 (`wrapfigure` in `main.tex:369`, rendered on p. 9 alongside Section 6 Conclusion).
- **Type:** Empirical quantitative grouped error-bar chart comparing average single-table C2ST accuracy vs. average multi-table C2ST-Agg accuracy and their gap (`Relational Δ`).
- **Caption (verbatim):** *"**Comparing single and multi-table C2ST performance**. As opposed to previous methods our approach incurs only a slight degradation between average multi-table (C2ST-Agg) and single-table (C2ST) performance indicated by the relational $\Delta$ = Acc(C2ST-Agg) - Acc(C2ST)."*
- **Axes, Reference Line, & Plotted Series:**
  - **X-axis:** 6 generative models ordered chronologically: `SDV 2016`, `REALTABF. 2023`, `RCTGAN 2023`, `ClavaDDPM 2024`, `TabARGN 2025`, `RelDiff Ours` (bolded).
  - **Y-axis:** `Detection Accuracy` from `0.5` to `1.0` (gridlines at `0.5, 0.6, 0.7, 0.8, 0.9, 1.0`, scale `[0, 1]` rather than `[0, 100]` as in Tables 1 & 6).
  - **Horizontal reference line:** Dashed red line at `y = 0.5` labeled `Perfect Fidelity`.
  - **Series:**
    - `Avg. Multi Table` (green circle markers with symmetric vertical error bars — C2ST-Agg).
    - `Avg. Single Table` (purple circle markers with symmetric vertical error bars — C2ST).
    - `Relational Δ` (gray dashed vertical brackets connecting each method's Single-Table and Multi-Table means, with printed numeric `Δ = ...` labels).
  - **Plotted Datasets:** SyntheRela benchmark datasets (exact subset varies per model; see cross-check below!).

### Separated Values: Caption/Text Claims vs. Plot-Read Coordinates vs. Tables 1 & 6

| Method (X-Axis Label) | Annotated Plot Text (`Relational Δ`) | Plot-Read `Avg. Single Table` (Vector Exact) | Plot-Read `Avg. Multi Table` (Vector Exact) | Plot-Read Exact `Δ = Multi - Single` | Unweighted Dataset Mean from Tables 6 & 1 (`n` DBs) | Table-Weighted Single Mean (using Table 5 attr tables: `Biodeg=4, Cora=2`) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **SDV 2016** | `Δ = 0.06` | `0.8491 ± 0.0176` | `0.9123 ± 0.0143` | `0.0632` | Single `0.8571`, Multi `0.9377`, `Δ = 0.0807` (`n=7`, IMDB `DNC`) | `0.8491` *(exact match)* |
| **REALTABF. 2023** | `Δ = 0.16` | `0.7571 ± 0.0425` | `0.9168 ± 0.0126` | `0.1597` | Single `0.7651`, Multi `0.9168`, `Δ = 0.1516` (`n=3`, 5 DBs `-`) | `0.7571` *(exact match)* |
| **RCTGAN 2023** | `Δ = 0.15` | `0.6951 ± 0.0183` | `0.8436 ± 0.0138` | `0.1486` | Single `0.7052`, Multi `0.8579`, `Δ = 0.1527` (`n=8`) | `0.6950` *(±0.0001)* |
| **ClavaDDPM 2024** | `Δ = 0.14` | `0.6057 ± 0.0197` | `0.7504 ± 0.0226` | `0.1447` | Single `0.6235`, Multi `0.7929`, `Δ = 0.1694` (`n=6`, 2 DBs `-`) | `0.6057` *(exact match)* |
| **TabARGN 2025** | `Δ = 0.14` | `0.6758 ± 0.0168` | `0.8184 ± 0.0158` | `0.1426` | Single `0.6484`, Multi `0.7832`, `Δ = 0.1348` (`n=8`) | `0.6758` *(exact match)* |
| **RelDiff Ours** | `Δ = 0.02` | `0.5473 ± 0.0156` | `0.5686 ± 0.0148` | `0.0213` | Single `0.5437`, Multi `0.5790`, `Δ = 0.0353` (`n=8`) | `0.5495` *(diff `-0.0022`)* |

- **Additional Text Claim (Sec. 5.2, p. 8):** *"Figure 3 illustrates that this degradation is $7\times$ lower than that of the closest competitor, ClavaDDPM"*.
- **Forensic Observations (Paper-Only Cross-Check):**
  1. **Table-Level Pooling & Non-Matched Subsets:** Exact vector coordinate extraction from `relational-delta.pdf` proves Figure 3 averages **per individual attribute table** across each model's **supported** SyntheRela datasets (not unweighted dataset averages and not a common dataset subset): `REALTABF.` averages only 3 simple DBs (`7` attribute tables, `3` parent tables), `ClavaDDPM` averages 6 DBs (`31` tables), `SDV` averages 7 DBs (`30` tables), and `RCTGAN`/`TabARGN`/`RelDiff` average all 8 DBs (`37` attribute tables, where `Biodeg.` has `4` and `Cora` has `2` attribute tables excluding FK-only join tables).
  2. **Sensitivity of the `7×` Headline Ratio:** The `7×` claim uses rounded plot annotations `0.14 / 0.02 = 7.0` (exact vector ratio `0.1447 / 0.0213 = 6.79×`). Under unweighted dataset-level averaging of Tables 1 & 6, `RelDiff` has `Δ = 0.0353` vs. `ClavaDDPM` `Δ = 0.1694` (`4.80×`), and `SDV` actually has a smaller raw `Δ = 0.06` (`0.0632`, `3.0×` RelDiff) only because its single-table accuracy (`0.8491`) is already near the `1.0` ceiling.
  3. **Slight `RelDiff` Single-Table Offset:** While all 5 baseline single-table means match table-weighted Table 6 to `0.0000–0.0001`, `RelDiff`'s plotted Single-Table point (`0.5473`) is `0.0022` lower than the table-weighted Table 6 average (`0.5495`).
  4. **Unspecified Error Bars:** Neither the caption nor text states whether the plotted `±` error bars (`0.0126–0.0425`) represent standard error across tables, standard deviation across 3 samples, or 95% confidence intervals.
- **Exact Scientific Claim:** Prior relational generators suffer a large fidelity drop (`Δ = 0.14–0.16` for neural baselines) when evaluated on cross-table aggregations (`C2ST-Agg`) relative to single tables (`C2ST`), whereas RelDiff maintains near-random detection accuracy across both regimes with minimal degradation (`Δ = 0.02`).

---

## Figure 4 — DCR Distributions on the California and Berka Datasets (4 Source Files: Panels a–d)
- **LaTeX label / Source files / Compiled page:** `fig:dcr` | Appendix D.2 (Privacy Sanity Check), p. 21:
  - **Figure 4(a)** (`subfig:dcr-household`): `tex_src/figures/dcr/household_dcr.pdf` — *Household* (`California`)
  - **Figure 4(b)** (`subfig:dcr-individual`): `tex_src/figures/dcr/individual_dcr.pdf` — *Individual* (`California`)
  - **Figure 4(c)** (`subfig:dcr-transaction`): `tex_src/figures/dcr/transaction_dcr.pdf` — *Transaction* (`Berka`)
  - **Figure 4(d)** (`subfig:dcr-order`): `tex_src/figures/dcr/order_dcr.pdf` — *Order* (`Berka`)
- **Type:** Four empirical overlapping log-scale probability-density histograms comparing Distance to Closest Record (DCR) distributions for synthetic data against training and holdout sets.
- **Caption (verbatim):** *"**DCR distributions** on the California and Berka datasets (log-transformed y-axis). RelDiff exhibits DCR values for the training set that are significantly higher than SMOTE, indicating enhanced privacy protection. The distribution of DCR values for the held-out data remains consistent with that of the training data."*
- **Shared Axes & Legend (all 4 panels):**
  - **X-axis:** `DCR` (linear scale, range varies per table).
  - **Y-axis:** `Frequency (log)` (logarithmic scale; values exceed `10^1`–`10^2`, confirming probability density normalization `density=True` rather than raw probabilities or counts).
  - **Plotted Series (3):** `RelDiff - Holdout` (blue solid bars), `RelDiff - Train` (amber/yellow solid bars; where blue and yellow overlap, bars render olive-brown), `SMOTE - Train` (hollow black-outlined bars).
  - **Plotted Datasets / Tables:** `California` (`Household`, `Individual`) and `Berka` (`Transaction`, `Order`).

### Separated Values: Caption/Text (Table 7) vs. Visual Plot-Read Measurements

| Subfigure & File | Dataset / Table | Table 7 DCR Score (Text/Table Claim; ideal = `50%`) | Plot-Read X-Axis Range (`DCR`) | Plot-Read Y-Axis Range (`Frequency (log)`) | Plot-Read `SMOTE - Train` Distribution | Plot-Read `RelDiff - Train` vs. `RelDiff - Holdout` Distribution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Fig. 4(a)**<br>`household_dcr.pdf` | California / `Household` | SMOTE: `77.22 ± 0.0%`<br>RelDiff: `50.54 ± 0.0%` | `[0, ~4.6]`<br>(ticks `0, 1, 2, 3, 4`) | `[~4×10⁻⁵, ~3×10¹]`<br>(ticks `10⁻⁴`–`10¹`) | Sharp spike at `DCR ≈ 0` (~`20`); tiny residual bins only up to `DCR ≈ 0.3` (`~1.6×10⁻⁴`). | `Train` and `Holdout` closely overlap across full support; **discrete modes at exact even integers `DCR = 0` (~`16`), `2` (~`5×10⁻²`), and `4` (~`2×10⁻⁴`)**, with exponentially decaying right tails (`0→2.4`, sparse tail hits at `2.9–3.1`, `4.0`, `4.3–4.5`). |
| **Fig. 4(b)**<br>`individual_dcr.pdf` | California / `Individual` | SMOTE: `76.25 ± 0.0%`<br>RelDiff: `50.45 ± 0.0%` | `[0, ~8.4]`<br>(ticks `0, 2, 4, 6, 8`) | `[10⁻⁵, ~1.5×10¹]`<br>(ticks `10⁻⁵`–`10¹`) | Sharp spike at `DCR ≈ 0` (~`12`); tiny tail to `~0.4` plus one isolated bar at `DCR ≈ 2` (`~8×10⁻⁵`). | `Train` and `Holdout` closely overlap across **five discrete bands beginning at exact even integers `DCR = 0` (~`9`), `2` (~`0.65`), `4` (~`5.5×10⁻²`), `6` (~`2.2×10⁻³`), and `8` (~`4.5×10⁻⁵`)**, each with an exponential right tail. |
| **Fig. 4(c)**<br>`transaction_dcr.pdf` | Berka / `Transaction` | SMOTE: `99.94 ± 0.0%`<br>RelDiff: `50.71 ± 0.0%` | `[0, ~4.3]`<br>(ticks `0, 1, 2, 3, 4`) | `[~3×10⁻⁵, ~3×10¹]`<br>(ticks `10⁻⁴`–`10¹`) | Extreme spike at `DCR ≈ 0` (~`23`); entire support collapses below `DCR ≈ 0.15`. | `Train` and `Holdout` closely overlap across **three discrete bands beginning at exact even integers `DCR = 0` (~`17`), `2` (~`0.18`), and `4` (~`1.5×10⁻³`)**, with continuous right tails (`0→1.3`, `2→3.5`, `4→4.2`). |
| **Fig. 4(d)**<br>`order_dcr.pdf` | Berka / `Order` | SMOTE: `99.40 ± 0.0%`<br>RelDiff: `52.38 ± 0.0%` | `[0.0, ~0.53]`<br>(ticks `0.0, 0.1, ..., 0.5`) | `[~5×10⁻², ~3×10²]`<br>(ticks `10⁻¹`–`10²`) | Extreme spike at `DCR ≈ 0.0` (~`200`); small residual bars up to `DCR ≈ 0.16` (`~0.06–0.4`). | `Train` and `Holdout` closely overlap as a smooth unimodal continuous distribution: rises from `~2.5` at `DCR = 0` to a peak of `~15` at `DCR ≈ 0.03–0.04`, then decays smoothly to `~0.06` near `DCR ≈ 0.52` (no `+2` jumps observed). |

- **Forensic Observations (Paper-Only Visual Audit):**
  1. **Metric Formula Contradiction ($L_2$ Text vs. $L_1$ Plots):** Appendix B.2.7 (p. 19) explicitly defines nearest-neighbor distances using the **$l^2$ norm** ($\|\text{syn}_i - \text{trn}_j\|_2$). However, Figures 4(a), 4(b), and 4(c) exhibit razor-sharp discrete peaks at exact **even integers `0, 2, 4, 6, 8`** (`Individual` hits all five!). Because two one-hot encoded categorical columns that disagree contribute `|1 - 0| + |0 - 1| = 2` under **$L_1$** distance (giving discrete jumps at `2k = 0, 2, 4, 6, 8`), whereas **$L_2$** would produce square-root jumps at $\sqrt{2k} = 0, 1.414, 2.0, 2.449, 2.828$, the plotted histograms visually reveal that the DCR computation used **$L_1$ distance** (matching TabSyn/ClavaDDPM) rather than the paper's stated $l^2$ norm!
  2. **Zero `SMOTE - Holdout` Curve & Missing Split Spec:** Only `SMOTE - Train` is plotted (no `SMOTE - Holdout`), and the holdout split ratio, split key (parent-entity vs. row-level), and random seed are omitted from both text and captions.
  3. **Density-Normalized Y-Axis:** Y-axis is labeled `Frequency (log)` but peaks at `~20–200`, indicating histogram probability density (`area = 1`), not raw counts or bin probabilities.
- **Exact Scientific Claim:** RelDiff synthetic records are approximately equidistant from training and held-out records (`DCR score ≈ 50%`, matching train and holdout histograms across the entire support) and lie substantially further from training records than interpolation-based SMOTE, providing empirical evidence against verbatim training-set memorization (while Appendix E notes this does not constitute a formal differential privacy guarantee).
