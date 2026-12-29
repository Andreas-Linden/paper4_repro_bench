# RDBDiff / GRDM (`arXiv:2505.16527v3`) — Complete Figure Extraction (Stage 1: Paper-Only)

This document inventories **all 2 compiled figures** from the NeurIPS 2025 camera-ready arXiv version (`tex_src/neurips_2025.tex` / `2505.16527v3.pdf`, 29 pages). Every figure was inspected directly via both its source PDF file (`tex_src/figures/*.pdf`) and its compiled rendering inside `2505.16527v3.pdf`.

> **Note on Empirical Figures & Algorithms:** This paper contains **zero empirical data plots/charts**—all quantitative results are presented in Tables 1–9 (extracted verbatim in `tables_paper/table_01.csv` through `table_09.csv`). The 2 compiled figures are conceptual/schematic diagrams. The paper also contains **2 formal algorithms** (`Algorithm 1: Training` and `Algorithm 2: Sampling`, Appendix C.3, p. 17), which are documented in [audit.md](audit.md) (Sections 1.2 & 1.3).

---

## Figure 1 — Comparison of Autoregressive and Joint Relational Database Generation
- **LaTeX label / Source file / Page:** `fig:figure1` | `tex_src/figures/figure_1_amine.pdf` | Section 1 (Introduction), p. 1 (`wrapfigure`, `trim={8.8cm 9.cm 16.4cm 1.3cm}, clip`)
- **Type:** Conceptual side-by-side comparison diagram (non-empirical).
- **Caption (verbatim):** *"Comparison of autoregressive and joint relational database generation."*
- **Axes / Plotted Datasets / Plotted Models:** None (schematic diagram with abstract placeholder tables `Table A`, `Table B`, `Table C`).
- **Visual Elements (read directly from `figure_1_amine.pdf` and compiled p. 1):**
  - **Left Panel — `Autoregressive`:**
    - Depicts a 3-step sequential chain: `Step 1` (`Table A`, 3×3 grid) $\to$ downward arrow $\to$ `Step 2` (`Table B`, 4×3 grid) $\to$ downward arrow $\to$ `Step 3` (`Table C`, 3×3 grid).
    - Bottom red-bordered callout box lists three limitations with red `×` markers:
      1. `Limiting table order`
      2. `Sequential generation`
      3. `Simplifying assumptions`
  - **Right Panel — `Joint (Ours)`:**
    - Depicts `Table A`, `Table B`, and `Table C` arranged in a triangle connected by bidirectional arrows (`Table A` $\leftrightarrow$ `Table B`, `Table A` $\leftrightarrow$ `Table C`, `Table B` $\leftrightarrow$ `Table C`).
    - Bottom green-bordered callout box lists three advantages with green `+` markers:
      1. `No table order`
      2. `Parallel generation`
      3. `Joint modeling of all rows`
  - **Source-File Artifact (cropped out in compiled PDF):** The unclipped source file `tex_src/figures/figure_1_amine.pdf` contains an unused vertical 3-table sketch on the right (`Table A` $\leftrightarrow$ `Table B` $\leftrightarrow$ `Table C` with a curved bidirectional edge `Table A` $\leftrightarrow$ `Table C`), removed by the LaTeX `trim` + `clip` options in `sections/introduction.tex`.
- **Numeric Values Read from Plot / Caption:** None.
- **Exact Scientific Claim:** Prior RDB generators impose an arbitrary table ordering, generate tables sequentially (preventing parallelization and restricting downstream tasks like arbitrary-direction imputation), and rely on simplifying Markov-like conditional independence assumptions; GRDM replaces this with order-free, parallel, joint modeling of all tables and rows.

---

## Figure 2 — Tabular and Graph Representations of Relational Databases
- **LaTeX label / Source file / Page:** `fig:figure2` | `tex_src/figures/figure_2.pdf` | Section 3.1 (Relational Databases as Attributed Heterogeneous Directed Graphs), p. 3 (`wrapfigure`, `trim={2.95cm 1.1cm 16.2cm 1.1cm}, clip`)
- **Type:** Concrete worked-example schematic diagram illustrating the invertible bijection between tabular and heterogeneous directed graph representations of an RDB (non-empirical).
- **Caption (verbatim):** *"Tabular and graph representations of relational databases. We use different colours and different arrow shapes to depict different node and edge types, respectively."*
- **Axes / Plotted Datasets / Plotted Models:** None (illustrative toy e-commerce RDB with 3 tables: `Customers`, `Products`, `Transactions`).
- **Visual Elements & Exact Toy Data (read directly from `figure_2.pdf` and compiled p. 3):**
  - Outer container labeled `Relational Database`, split into top panel (`Tabular`) and bottom panel (`Graph`) connected by two thick vertical arrows pointing both downward (RDB $\to$ Graph) and upward (Graph $\to$ RDB), symbolizing faithful invertibility up to PK permutations.
  - **Top Panel (`Tabular`) — 3 color-coded tables and FK links:**
    1. **`Customers` (orange, 3 rows, PK = `ID`, attributes = `Age`, `Income`, `City`):**
       - `(ID=1, Age=27, Income=33K, City=A)`
       - `(ID=2, Age=56, Income=60K, City=C)`
       - `(ID=3, Age=32, Income=40K, City=B)`
    2. **`Products` (green, 2 rows, PK = `ID`, attributes = `Brand`, `Category`):**
       - `(ID=1, Brand=X, Category=Food)`
       - `(ID=2, Brand=Y, Category=Clothing)`
    3. **`Transactions` (blue, 4 rows, PK = `ID`, FKs = `CustomerID`, `ProductID`, attributes = `Price`, `Time`):**
       - `(ID=1, CustomerID=1, ProductID=2, Price=30.0, Time=09:35)`
       - `(ID=2, CustomerID=2, ProductID=1, Price=15.7, Time=12:45)`
       - `(ID=3, CustomerID=2, ProductID=2, Price=35.4, Time=15:34)`
       - `(ID=4, CustomerID=3, ProductID=2, Price=17.5, Time=19:03)`
    - Schema foreign-key arrows: solid black arrow from `Transactions.CustomerID` $\to$ `Customers.ID`; dashed black arrow from `Transactions.ProductID` $\to$ `Products.ID`.
  - **Bottom Panel (`Graph`) — Attributed Heterogeneous Directed Graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{X})$:**
    - **Nodes (9 total, colored by table type, each attached to a stacked attribute vector block excluding PK/FK):**
      - 3 orange `Customers` nodes (each with a 3-cell vertical orange feature vector).
      - 4 blue `Transactions` nodes in the center (each with a 2-cell vertical blue feature vector).
      - 2 green `Products` nodes on the right (each with a 2-cell vertical green feature vector).
    - **Directed Typed Edges (8 total, pointing from child FK row to parent PK row):**
      - 4 solid arrows (`Transactions` $\to$ `Customers`): `T1 -> C1`, `T2 -> C2`, `T3 -> C2`, `T4 -> C3` (indegrees on `Customers`: `1, 2, 1`).
      - 4 dashed arrows (`Transactions` $\to$ `Products`): `T1 -> P2`, `T2 -> P1`, `T3 -> P2`, `T4 -> P2` (indegrees on `Products`: `1, 3`).
- **Numeric Values Read from Plot / Caption:** Only the illustrative toy table entries listed above (no benchmark measurements).
- **Exact Scientific Claim:** Any relational database $(\mathcal{R}, \mathcal{L})$ can be faithfully and invertibly mapped to a directed, heterogeneous, $m$-partite attributed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{X})$ where PKs and FKs are completely absorbed into the featureless graph topology $(\mathcal{V}, \mathcal{E})$ and non-key columns become typed node feature vectors $\mathcal{X}$.
