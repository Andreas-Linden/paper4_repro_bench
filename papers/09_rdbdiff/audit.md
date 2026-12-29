# Paper Audit: `09_rdbdiff` — RDBDiff / GRDM

---

## Stage 1: Paper-Only Extraction (Strict Paper-First; Zero Repo / Web Access)

> **Epistemic Boundary:** Everything in Stage 1 is extracted **exclusively** from the local arXiv v3 source bundle (`arxiv_meta.xml`, `2505.16527v3.pdf`, and `tex_src/*`). No external web requests, GitHub clones, `curl` calls, or repository code inspections were performed. All URLs, dataset descriptions, preprocessing details, split protocols, and performance numbers below represent **paper claims only** to be forensically audited against the official codebase in Stage 2.

---

### 1.1 Exact Citation & Provenance (Paper-Claimed)

| Field | Paper-Claimed Value |
| :--- | :--- |
| **Paper ID** | `09_rdbdiff` |
| **Canonical Method Name** | **GRDM** (*Graph-Conditional Relational Diffusion Model*) in compiled text; LaTeX macro comment in `tex_src/own_commands.tex` (`\def\ours{\textsc{GRDM}} % RDBDiff`) and `tex_src/neurips_2025.tex` (`% RDBDiff, RGDM`) plus repo slug `rdb-diffusion` explain why downstream benchmarks (e.g., Seq2Synth) refer to this work as **RDBDiff**. |
| **Exact Title** | *Joint Relational Database Generation via Graph-Conditional Diffusion Models* |
| **Authors** | Mohamed Amine Ketata, David Lüdke, Leo Schwinn, Stephan Günnemann |
| **Affiliation** | School of Computation, Information and Technology & Munich Data Science Institute, Technical University of Munich, Germany (`a.ketata@tum.de`) |
| **arXiv Identifier & Version** | `arXiv:2505.16527v3` (initial submission `2025-05-22T11:12:56Z`; v3 updated `2026-05-06T07:31:23Z`; primary category `cs.LG`) |
| **Venue & Year** | **NeurIPS 2025** — *39th Conference on Neural Information Processing Systems (NeurIPS 2025)* (Page 1 footer & `arxiv_meta.xml` comment) |
| **Document Scope** | 29 pages total: Main text + Broader Impact + Acknowledgments (pp. 1–10), References (pp. 11–13, 50 refs), Appendices A–E (pp. 14–22), NeurIPS Paper Checklist (pp. 23–29). Contains **2 figures**, **9 tables**, and **2 algorithms**. |
| **Funding / Acknowledgments** | Funded by SAP SE; supported by the DAAD programme Konrad Zuse Schools of Excellence in Artificial Intelligence (sponsored by the Federal Ministry of Education and Research). |
| **Paper-Claimed Code URL** | `https://github.com/ketatam/rdb-diffusion` (Abstract p. 1, `arxiv_meta.xml`, and NeurIPS Checklist Item 5 p. 25; **unverified in Stage 1**). |
| **Other URLs Cited in Paper** | Instacart Kaggle competition (`https://kaggle.com/competitions/instacart-market-basket-analysis`, ref [36]); Open Source Formula 1 Database (`https://github.com/f1db/f1db`, ref [40]); SDMetrics v0.18.0 (`https://docs.sdv.dev/sdmetrics/`, ref [42]). |
| **License (Paper Text)** | Not stated in the paper text or `arxiv_meta.xml` (NeurIPS Checklist Item 12–13 answers `[Yes]` without specifying a license name). |
| **BibTeX File** | [citation.bib](citation.bib) |

---

### 1.2 Model & Paradigm Summary

- **Core Paradigm (Non-Autoregressive Joint RDB Generation):** Replaces table-ordered autoregressive factorizations $p(\mathcal{R}) = \prod_{i=1}^m p(R^{(i)} \mid \{R^{(i')} \mid i' < i\})$ used by prior RDB generators (SDV, PrivLava, ClavaDDPM, Xu et al., Hudovernik) with a **two-step edges-then-features factorization** over a heterogeneous graph representation of the entire database (Eq. 1–2, Sec. 3.1–3.2):
  $$p(\mathcal{R}) = p(\mathcal{G}) = p(\mathcal{V}, \mathcal{E}) \, p(\mathcal{X} \mid \mathcal{V}, \mathcal{E})$$
  Factorization (C) (*edges-then-features*) is explicitly chosen over (A) one-shot $p(\mathcal{V},\mathcal{E},\mathcal{X})$ and (B) features-then-edges $p(\mathcal{V},\mathcal{X})p(\mathcal{E}\mid\mathcal{V},\mathcal{X})$ to avoid $\mathcal{O}(n \times m)$ pairwise edge scoring on large tables by exploiting node exchangeability before features exist.
- **Transported Object & Faithfulness (Sec. 3.1, App. C.1, Fig. 2):**
  - Maps RDB $(\mathcal{R}, \mathcal{L})$ to a directed, heterogeneous, $m$-partite attributed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{X})$ following Fey et al. [17]:
    - Rows $r \in R^{(i)}$ $\to$ typed nodes $v \in \mathcal{V}^{(i)}$, $\mathcal{V} = \bigcup_{i=1}^m \mathcal{V}^{(i)}$.
    - Foreign-key references $p_{v_2} \in \mathcal{K}_{v_1}$ $\to$ directed typed edges $(v_1, v_2) \in \mathcal{E}$ of type $(i, j)$.
    - Non-key attributes $\mathbf{x}_{r(v)}$ $\to$ node feature set $\mathcal{X} = \{\mathbf{x}_v \mid v \in \mathcal{V}\}$.
  - Invertible reconstruction up to PK/FK permutations (App. C.1): assign unique PKs $p_v \in \{1,\dots,n_i\}$ per node type, populate FK columns from directed edges, and stack $(p_v, \mathcal{K}_v, \mathbf{x}_v)$.
- **Step 1 — Graph Structure Generator $p(\mathcal{V}, \mathcal{E})$ (Sec. 3.3):**
  - Degree-preserving random $m$-partite graph model inspired by Molloy & Reed [22].
  - Outdegrees are fixed per edge type by schema FK columns; the model computes empirical **indegree distributions** per edge type from the real graph.
  - Sampling starts from root tables (zero outgoing edges) with node count equal to the real graph (or scaled by a user multiplier for size extrapolation), recursively samples child counts per parent from empirical indegree distributions, and resolves multi-parent child tables (where top-down sampling initially creates duplicate copies per parent edge) via **random matching** to merge copies while preserving marginal indegree distributions before sampling their downstream indegree sequences.
- **Step 2 — Graph-Conditional Relational Diffusion Model (GRDM) $p(\mathcal{X} \mid \mathcal{V}, \mathcal{E})$ (Sec. 3.4, App. B–C):**
  - **Undirected Diffusion Graph:** Reverse edges are added to $\mathcal{G}$ during attribute diffusion so each node exchanges messages with both parents and children (Sec. 3.4.2).
  - **Mixed-Type Attribute Handling (Sec. 3.4.1, App. C.2):** Explicitly rejects multinomial diffusion [28, 8] due to overhead and instability on high-cardinality categorical columns. Follows ClavaDDPM [15] by applying **integer label encoding** $E: \{c_1, \dots, c_n\} \to \{0, \dots, n-1\}$ to categorical columns and applying **unified Gaussian DDPM** over all features simultaneously. *(Note: exact continuous feature scaling/quantile normalization and post-sampling inverse rounding/clamping are NOT described in the paper.)*
  - **Forward Process (Eq. 3–4):** Independent node-wise Gaussian DDPM $q(\mathcal{X}^{(t)} \mid \mathcal{X}^{(t-1)}, \mathcal{V}, \mathcal{E}) = \prod_{v \in \mathcal{V}} \mathcal{N}(\mathbf{x}_v^{(t)}; \sqrt{1-\beta_t}\mathbf{x}_v^{(t-1)}, \beta_t \mathbf{I})$ with **cosine noise schedule** and $T = 2000$ timesteps (App. D.2.1), enabling closed-form single-step noising $q(\mathbf{x}_v^{(t)} \mid \mathbf{x}_v^{(0)}) = \mathcal{N}(\sqrt{\bar\alpha_t}\mathbf{x}_v^{(0)}, (1-\bar\alpha_t)\mathbf{I})$.
  - **Reverse Process & Multi-Hop Receptive Field (Eq. 5–6, Sec. 3.4.2):** Factorizes each denoising transition across nodes conditioned on the local $K$-hop undirected noisy subgraph $\mathcal{G}_{v,K}^{(t)}$ at the same timestep $t$:
    $$p_\theta(\mathcal{X}^{(t-1)} \mid \mathcal{X}^{(t)}, \mathcal{V}, \mathcal{E}) = \prod_{v \in \mathcal{V}} p_\theta(\mathbf{x}_v^{(t-1)} \mid \mathcal{G}_{v,K}^{(t)}), \quad p_\theta(\mathbf{x}_v^{(t-1)} \mid \mathcal{G}_{v,K}^{(t)}) = \mathcal{N}\!\left(\mathbf{x}_v^{(t-1)}; \boldsymbol{\mu}_\theta(\mathcal{G}_{v,K}^{(t)}, t), \sigma_t^2 \mathbf{I}\right).$$
    By induction across $N$ reverse steps, $\mathbf{x}_v^{(t)}$ is influenced by $\mathcal{G}_{v, NK}^{(t+N)}$, giving an effective $\mathcal{O}(TK)$-hop receptive field over the full $T$-step reverse chain even when $K=1$. All experiments use **$K = 1$**.
  - **Backbone Architecture (Sec. 3.4.4, App. C.4, App. D.2.1):**
    - Initial node input: $\mathbf{h}_v^0 = (\mathbf{x}_v^{(t)}, t)$, with timestep $t$ encoded via **sinusoidal embeddings** added to the model input.
    - **Heterogeneous GraphSAGE** [29, 32] (PyTorch Geometric) with $L = K = 1$ message-passing layer, **sum-based** neighbor aggregation, and hidden dimension `256`.
    - **Node-type-specific MLP head** $\hat{\boldsymbol{\epsilon}}_v = \mathrm{MLP}^{(i)}(\mathbf{h}_v^L)$ (TabDDPM-style [8, 33]):
      - Tables with $> 10{,}000$ rows: 6 hidden layers `[512, 1024, 1024, 1024, 1024, 512]`.
      - Tables with $\le 10{,}000$ rows: 4 hidden layers `[512, 1024, 1024, 512]`.
    - *(For Database Size Extrapolation in App. E.4, unspecified "smaller MLPs" are used for efficiency.)*
  - **Training Objective & Procedure (Eq. 7–8, App. B, Algorithm 1):**
    - Variational bound simplified à la Ho et al. [23] to unweighted $\epsilon$-prediction MSE:
      $$L_{\mathrm{simple}}(\theta) = \mathbb{E}_{v \sim U(\mathcal{V}),\, t \sim U(\{1,\dots,T\}),\, \{\boldsymbol{\epsilon}_{v'} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \mid v' \in \mathcal{V}_{v,K}\}} \left[ \left\| \boldsymbol{\epsilon}_v - \boldsymbol{\epsilon}_\theta(\mathcal{G}_{v,K}^{(t)}, t) \right\|^2 \right].$$
    - **Algorithm 1 (`Training`, App. C.3, p. 17):** Samples a node $v \sim \mathrm{Uniform}(\mathcal{V})$, extracts its $K$-hop subgraph via `SELECT_K`, samples $t \sim \mathrm{Uniform}(\{1,\dots,T\})$, noises all nodes in $\mathcal{V}_{v,K}$ to the same $t$, predicts noise **only** for the target center node $v$, and updates $\theta$ on $\|\boldsymbol{\epsilon}_v - \hat{\boldsymbol{\epsilon}}_v\|^2$.
    - Optimizer: `AdamW`, lr `6e-4`, weight decay `1e-5`, batch size `4096`, `100,000` training steps on California and `200,000` steps on all other 5 databases (App. D.2.1).
  - **Sampling Procedure & NFE (Eq. 9, Algorithm 2):**
    - **Algorithm 2 (`Sampling`, App. C.3, p. 17):** Initializes $\mathbf{x}_v^{(T)} \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ for all $v \in \mathcal{V}$; for $t = T, \dots, 1$, synchronously denoises all nodes in parallel using $\mathcal{G}_{v,K}^{(t)}$ with Gaussian noise $\sigma_t \mathbf{z}_v$ ($\mathbf{z}_v = \mathbf{0}$ at $t=1$).
    - **NFE:** $T = 2{,}000$ full-graph denoising passes per synthetic RDB.
  - **Dimension Table Conditioning (Sec. 3.5):**
    - Defines a **dimension table** operationally as any table with at least one categorical column where each unique category appears **only once**.
    - Dimension tables are treated as immutable metadata: **no noise is added** to their rows, and their real attributes are held fixed at $t = 0$ during both training and sampling (while edges connecting fact/other tables to dimension tables are still stochastically sampled).
  - **Conditional Generation / Missing Value Imputation (App. E.2):**
    - Zero-shot RePaint [50] inpainting on arbitrary masked tables (entire parent or child table), masked rows (`50%`, `75%`), or masked cells (`50%`, `75%`) using the unconditionally trained GRDM checkpoint without retraining.
  - **Size Extrapolation Contract (Sec. 3.3, App. E.4):**
    - Scales root-table node counts by arbitrary multipliers (`0.5x`, `1x`, `2x`, `5x`, `10x` — up to `20.755M` rows on California and `12.414M` rows on Movie Lens) while running the exact same local-$K$-hop GNN diffusion model; fidelity remains flat across `0.5x–10x`, and every extrapolated DB finishes in `< 2 hours` on a single NVIDIA A100-PCIE-40GB GPU.
  - **Parameter Count:** **Not reported numerically** anywhere in the paper. App. D.2.1–D.2.2 claim GRDM uses *fewer* total parameters than ClavaDDPM and diffusion baselines because smaller tables ($\le 10{,}000$ rows) use 4-layer MLPs instead of 6-layer MLPs.

---

### 1.3 Complete Inventory of Tables, Figures, & Algorithms

#### A. All 9 Compiled Tables (Verbatim CSVs in `tables_paper/`)

> **Variance & Seed Reporting Summary:** Tables **1, 2, 6, 7** report `mean ± SD` across **3 random seeds** (unspecified seed IDs and unspecified `ddof`; see Section 1.4.F for evidence pointing to `ddof=0`). Tables **4, 5, 8, 9** report single point estimates with **zero SDs** and unstated seed count. Table **3** is dataset metadata.

| Table # | CSV File | LaTeX Label & Location | Caption Summary | Datasets | Models / Conditions | Metrics & Direction |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Table 1** | [table_01.csv](tables_paper/table_01.csv) | `table:end2end` (Sec. 4.2, p. 9; `tables/clava_benchmark.tex`) | Main end-to-end fidelity benchmark across 6 RDBs ordered by complexity, with relative improvement (%) over best baseline (`mean ± SD`, 3 seeds) | Berka, Instacart 05, RelBench-F1, Movie Lens, CCS, California | SDV (`> 5 tables` on 4 DBs), SingleTable, Denorm, ClavaDDPM, GRDM (Ours) | Cardinality, Column Shapes, Intra-Table Trends, Inter-Table Trends (1/2/3-hop) — all `↑`, `[0, 100]` |
| **Table 2** | [table_02.csv](tables_paper/table_02.csv) | `table:ours_grdm` (Sec. 4.3, p. 9; `tables/ablation.tex`) | Ablation comparing default GRDM vs. oracle ground-truth graph structure (`Real Graph`) vs. autoregressive `Sequential` variant (`mean ± SD`, 3 seeds) | Berka, Instacart 05, RelBench-F1 | GRDM, Real Graph, Sequential | Cardinality, Column Shapes, Intra-Table Trends, Inter-Table Trends (1/2/3-hop) — all `↑`, `[0, 100]` |
| **Table 3** | [table_03.csv](tables_paper/table_03.csv) | `table:specifics` (App. D.1, p. 18; inline in `appendix/experimental_details.tex`) | Structural statistics of all 6 benchmark databases (note verbatim typo `Intacart 05`) | Berka, `Intacart 05`, RelBench-F1, Movie Lens, CCS, California | — (Dataset metadata) | `# Tables`, `# Foreign Key Pairs`, `Depth`, `Total # Attributes`, `# Rows in Largest Table`, `# Dimension Tables` |
| **Table 4** | [table_04.csv](tables_paper/table_04.csv) | `tab:mean_dcr_comparison` (App. E.1, p. 20; `appendix/tables/privacy.tex`) | Privacy sanity check: mean L1 Distance to Closest Record (DCR) vs. training set (point estimates, no SD) | California (Household), California (Individual), Berka (Transaction), Instacart 05 (Order) | Holdout Set (reference), ClavaDDPM, GRDM (Ours) | Mean L1 DCR (`↑` higher = further from train; reference = Holdout Set) |
| **Table 5** | [table_05.csv](tables_paper/table_05.csv) | `tab:conditional_generation` (App. E.2, p. 20; `appendix/tables/conditional_generation.tex`) | Zero-shot missing value imputation via RePaint on California holdout set (point estimates, no SD) | California (holdout split) | GRDM across 7 settings: Unconditional, Parent/Child Table Missing, 50%/75% Rows Missing, 50%/75% Cells Missing | Cardinality, Column Shapes, Intra-Table Trends, 1-Hop — all `↑`, `[0, 100]` |
| **Table 6** | [table_06.csv](tables_paper/table_06.csv) | `tab:graph_comparison` (App. E.2/E.3, p. 21; `appendix/tables/gt_graph.tex`) | Continuation of Table 2 `Real Graph` ablation on the 3 simpler databases (`mean ± SD`, 3 seeds) | Movie Lens, CCS, California | GRDM, Real Graph | Cardinality, Column Shapes, Intra-Table Trends, 1-Hop — all `↑`, `[0, 100]` |
| **Table 7** | [table_07.csv](tables_paper/table_07.csv) | `tab:graph_metrics` (App. E.3, p. 21; `appendix/tables/graph_metrics.tex`) | Higher-order structural graph evaluation: multi-edge indegree correlations and 1/2-hop inter-table indegree correlations (`mean ± SD`, 3 seeds) | Berka, Instacart 05, Movie Lens, CCS *(RelBench-F1 & California omitted)* | ClavaDDPM, GRDM (Ours) | Cardinality, Correlations, 1-Hop, 2-Hop — all `↑`, `[0, 100]` |
| **Table 8** | [table_08.csv](tables_paper/table_08.csv) | `tab:scalability_comparison` (App. E.4, p. 22; `appendix/tables/size_extrapolation_california.tex`) | Database size extrapolation on California across `0.5x–10x` (`1.037M` to `20.755M` rows) with smaller MLPs (point estimates, no SD) | California | GRDM (`0.5x, 1x, 2x, 5x, 10x`) | Cardinality, Column Shapes, Intra-Table Trends, 1-Hop — all `↑`, `[0, 100]` |
| **Table 9** | [table_09.csv](tables_paper/table_09.csv) | `tab:scalability_movielens` (App. E.4, p. 22; `appendix/tables/size_extrapolation_movielens.tex`) | Database size extrapolation on MovieLens across `0.5x–10x` (`0.588M` to `12.414M` rows) with smaller MLPs (point estimates, no SD) | Movie Lens | GRDM (`0.5x, 1x, 2x, 5x, 10x`) | Cardinality, Column Shapes, Intra-Table Trends, 1-Hop — all `↑`, `[0, 100]` |

#### B. All 2 Compiled Figures (Full Extraction in [figures_paper.md](figures_paper.md))

| Figure # | Source File | LaTeX Label & Location | Type | Summary & Scientific Claim |
| :---: | :--- | :--- | :--- | :--- |
| **Figure 1** | `tex_src/figures/figure_1_amine.pdf` | `fig:figure1` (Sec. 1, p. 1) | Conceptual comparison | Contrasts 3-step `Autoregressive` (`Table A -> B -> C`: limiting order, sequential, simplifying assumptions) vs. `Joint (Ours)` (bidirectional triangle: no order, parallel, joint row modeling). *(Raw PDF has an unused 3rd sketch trimmed out.)* |
| **Figure 2** | `tex_src/figures/figure_2.pdf` | `fig:figure2` (Sec. 3.1, p. 3) | Worked-example schematic | Concrete 3-table e-commerce RDB (`Customers` 3 rows, `Products` 2 rows, `Transactions` 4 rows) bidirectionally mapped to a 9-node, 8-edge colored heterogeneous directed graph. |

#### C. All 2 Compiled Algorithms (Appendix C.3, p. 17)

| Algorithm # | Source File | LaTeX Label & Location | Summary & Key Paper-Claimed Contract |
| :---: | :--- | :--- | :--- |
| **Algorithm 1** | `tex_src/algorithms/training.tex` | `alg:training` (App. C.3, p. 17) | **Training:** Repeat until converged: (1) sample $v \sim \mathrm{Uniform}(\mathcal{V})$; (2) extract $K$-hop subgraph $(\mathcal{V}_{v,K}, \mathcal{E}_{v,K}, \mathcal{X}_{v,K}^{(0)}) \leftarrow \mathrm{SELECT}_K(v; \mathcal{V}, \mathcal{E}, \mathcal{X}^{(0)})$; (3) sample $t \sim \mathrm{Uniform}(\{1,\dots,T\})$; (4) sample i.i.d. $\boldsymbol{\epsilon}_{v'} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ for all $v' \in \mathcal{V}_{v,K}$ and noise every neighbor to the *same* $t$; (5) predict $\hat{\boldsymbol{\epsilon}}_v = \boldsymbol{\epsilon}_\theta(\mathcal{G}_{v,K}^{(t)}, t)$ for the center node only; (6) SGD step on $\nabla_\theta \|\boldsymbol{\epsilon}_v - \hat{\boldsymbol{\epsilon}}_v\|^2$. *(Batched at size `4096` in App. D.2.1; neighbor fanout cap for `SELECT_K` not specified.)* |
| **Algorithm 2** | `tex_src/algorithms/sampling.tex` | `alg:sampling` (App. C.3, p. 17) | **Sampling:** Initialize $\mathbf{x}_v^{(T)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ for all $v \in \mathcal{V}$; for $t = T, \dots, 1$, sample $\mathbf{z}_v \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ (or $\mathbf{0}$ if $t=1$) and synchronously update all nodes in parallel via Eq. 9; return $\mathcal{X}^{(0)}$. *(Dimension tables kept fixed at $t=0$ per Sec. 3.5, though omitted from pseudocode.)* |

---

### 1.4 Claimed Experimental Pipeline (Paper Text)

#### A. Datasets & Raw Sources (Sec. 4.1, Table 3, Tables 4, 8, 9, `citations.bib`)

Five of the six databases are adopted directly from the **ClavaDDPM** [15] benchmark (`Berka`, `Instacart 05`, `Movie Lens`, `CCS`, `California`), plus one newly added multi-table benchmark database from **RelBench** [41] (`RelBench-F1`). *(Note: Paper #9 does **not** evaluate on Biodegradability, Walmart, Rossmann, or Airbnb.)*

| # | Database | Benchmark Origin | Raw Source Cited in Paper | # Tables | # FK Pairs | Depth | Total # Attributes | # Rows in Largest Table | Total Rows (if disclosed) | # Dimension Tables | Tables Explicitly Named in Paper | Max Hop Evaluated in Table 1 |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :-: | --: | --: | :-: | :--- | :-: |
| 1 | **Berka** | ClavaDDPM [15] | PKDD2000 Financial Dataset (Berka et al., 2000 [35]) | 8 | 8 | 4 | 41 | `1,056,320` | *Not stated* | 1 | `Transaction` (Table 4) | 3-hop |
| 2 | **Instacart 05** *(typo `Intacart 05` in Table 3)* | ClavaDDPM [15] | Kaggle Instacart Market Basket Analysis (2017 [36], 5% subsample per ClavaDDPM) | 6 | 6 | 3 | 12 | `1,616,315` | *Not stated* | 3 | `Order` (Table 4) | 2-hop |
| 3 | **RelBench-F1** | RelBench [41] (added by authors) | Open Source Formula 1 Database (`github.com/f1db/f1db` [40]) via RelBench [41] | 9 | 13 | 3 | 21 | `28,115` | *Not stated* | 3 | *None named* | 2-hop |
| 4 | **Movie Lens** | ClavaDDPM [15] | CTU Prague Relational Learning Repository (Motl & Schulte 2015 [37]; Schulte et al. 2016 [38]) | 7 | 6 | 2 | 14 | `996,159` | `~1.221M` (Table 9, `1x`) | 0 | *None named* (prose mentions movies/actors/ratings in App. E.3) | 1-hop |
| 5 | **CCS** | ClavaDDPM [15] | CTU Prague Relational Learning Repository (Motl & Schulte 2015 [37]) | 5 | 4 | 2 | 11 | `383,282` | *Not stated* | 1 | *None named* | 1-hop |
| 6 | **California** | ClavaDDPM [15] | IPUMS International v7.3 (MP Center, 2020 [39]) | 2 | 1 | 2 | 15 | `1,690,642` | `~2.076M` (Table 8, `1x`) | 0 | `Household` (parent), `Individual` (child) (Table 4 & App. E.2) | 1-hop |

**Schema Details Omitted from Paper Text (to verify in Stage 2):** Full table names, per-table row counts, exact FK DAG/cycle topology (especially RelBench-F1's 13 FK pairs across 9 tables), exact numerical vs. categorical vs. datetime column splits, category cardinalities, and exactly which tables trigger the Section 3.5 dimension-table rule (1 in Berka, 3 in Instacart 05, 3 in RelBench-F1, 1 in CCS).

#### B. Data Preprocessing, Scaling, Missingness & Post-Processing (Paper Claims vs. Omissions)

- **Explicitly Claimed:**
  - Primary keys and foreign keys are stripped from attribute vectors $\mathbf{x}_v$ and encoded purely in graph topology $(\mathcal{V}, \mathcal{E})$ (Sec. 3.1).
  - Categorical columns are mapped to integer space $\{0, \dots, n-1\}$ via invertible **label encoding** $E: \{c_1, \dots, c_n\} \to \{0, \dots, n-1\}$, following ClavaDDPM [15], and diffused jointly with numerical columns using Gaussian DDPM (Sec. 3.4.1, App. C.2).
  - Dimension tables (any table having $\ge 1$ categorical column whose categories each appear exactly once) are excluded from noising and pinned to their clean real values at $t=0$ during training and sampling (Sec. 3.5).
  - Sec. 2 states attributes include *"ordinal, date, time, discrete, and continuous data"*.
- **Completely Omitted from Paper Text (CRITICAL Stage 2 Audit Targets):**
  - **Numerical Scaling / Normalization:** No mention of `QuantileTransformer`, `MinMaxScaler`, `StandardScaler`, or Gaussian quantile mapping prior to $\mathcal{N}(0, I)$ diffusion (despite Table 4 L1 DCR values of `0.007–0.259` clearly proving features are scaled to a small range!).
  - **Categorical De-Quantization / Inverse Mapping:** App. C.2 asserts label encoding is *"invertible, allowing us to map generated values back to the categorical space"*, without specifying rounding, clipping to $[0, n-1]$, or inverse quantile transform.
  - **Missing-Value (`NaN`) Handling:** Zero discussion of how real `NaN`s (common in Berka, RelBench-F1, CCS) are imputed, encoded as a sentinel category/mask, or dropped during preprocessing.
  - **Date / Time Encoding:** No description of how date/time columns are converted to numerical values and decoded back.
  - **Rare-Category Grouping / Row Filtering:** None mentioned (including how `Instacart 05` 5% subsampling is constructed—inherited from ClavaDDPM).
  - **Graph Neighbor Sampling Cap (`SELECT_K`):** Sec. 3.4.2 notes *"we can also bound the worst-case space and time complexity by sampling a fixed-size set of neighbors as proposed by Hamilton et al. [29]"*, without stating whether or what fanout limit is actually used.

#### C. Split Topology & Authors' Exact Motivation

Paper #9 uses **two distinct split topologies** across its experiments—without flagging the shift in the main paper:

1. **Primary Fidelity Benchmark (Tables 1, 2, 6, 7) & Size Extrapolation (Tables 8, 9):**
   - **Classification:** **`RELATIONAL_RDB` + `NO_HOLDOUT_POPULATION`**
   - **Evidence in Paper Text:** No train/val/test split is mentioned anywhere in Section 4 or Appendix D. Direct confirmation appears in Appendix E.2 (p. 20): *"Note that the first column of Table 5 (Unconditional) is obtained by evaluating against the real test set, which explains the minor differences to the results reported in Table 1."* Thus, all main benchmark models (Tables 1, 2, 6, 7) and size-extrapolation models (Tables 8, 9) are trained on the **entire real database** and evaluated against the **entire real database**.
   - **Authors' Exact Motivation:**
     - Follows the standard multi-table RDB synthesis benchmark established by ClavaDDPM [15] (Sec. 4.1), where the generative task is defined as learning $p_\theta \approx p(\mathcal{R})$ from a single real RDB $(\mathcal{R}, \mathcal{L})$ to synthesize an entire replacement database $\tilde{\mathcal{R}}$ preserving global column shapes, intra-table correlations, parent-child cardinalities, and $k$-hop inter-table trends (Sec. 2).
     - For **dimension tables** (Sec. 3.5), authors explicitly motivate conditioning on the exact real rows without generation: *"Since rows of dimension tables represent unique entities in the real world, there is no clear notion of generalization, and it is unclear how to generate synthetic dimension tables. Therefore, we propose to view dimension tables as metadata, on which we condition the generation of all other tables."*

2. **Privacy Sanity Check (App. E.1, Table 4) & Missing Value Imputation (App. E.2, Table 5):**
   - **Classification:** **`RELATIONAL_RDB` + `ENTITY_HOLDOUT`**
   - **Evidence in Paper Text:**
     - App. E.2 (p. 20) explicitly states for California: *"First, we split the database into a training set and a holdout set based on the parent table, and use the training set to train the diffusion model in the same way as presented in the main text."*
     - App. E.1 (p. 20) uses a training/holdout split across California (`Household`, `Individual`), Berka (`Transaction`), and Instacart 05 (`Order`) so that *"DCR values from the holdout set to the training set... serve as 'ground-truth generalizations'"*.
     - **Missing Details:** Neither App. E.1 nor App. E.2 discloses the **split ratio** (e.g., 80/20 vs. 90/10), the **random seed**, or which parent/root entity key was used to split multi-table Berka and Instacart 05 without leaking shared parent entities in Table 4.
   - **Authors' Exact Motivation:**
     - In App. E.1, holdout-to-training DCR provides a scale-calibrated generalization baseline to verify that GRDM does not merely memorize training records.
     - In App. E.2, holding out disjoint parent entities (households and their associated individuals in California) allows evaluating zero-shot conditional inpainting on unseen entities against the real holdout test set.

#### D. Baselines, Ablations, & Compute Contract (Sec. 4.1, 4.3, App. D.2)

- **Baselines (Table 1):**
  1. **SDV** (`HMASynthesizer`, Gaussian Copula [13]): default settings from ClavaDDPM [15]. **Not supported** on RDBs with `> 5 tables` (reported as `> 5 tables` on Berka, Instacart 05, RelBench-F1, Movie Lens; evaluated only on CCS and California).
  2. **SingleTable** (from ClavaDDPM [15]): samples FKs from real group-size distributions (similar to GRDM's Step 1) and trains independent per-table TabDDPM models (conceptually GRDM with $K=0$).
  3. **Denorm** (from ClavaDDPM [15]): joins connected table pairs, learns/generates the joined table via TabDDPM, then splits back into tables.
  4. **ClavaDDPM** [15]: cluster-based latent variables + classifier-guided TabDDPM generating child tables sequentially conditioned on parent tables.
- **Ablations (Tables 2 & 6):**
  - **Real Graph:** replaces GRDM's Step 1 random graph generator with the oracle real graph $(\mathcal{V}, \mathcal{E})$, running the exact same trained GRDM diffusion model for $\mathcal{X}$.
  - **Sequential:** autoregressive variant keeping GRDM's graph representation and GNN architecture, factorizing $\prod_{i=1}^m p(\mathcal{X}^{(i)} \mid \{\mathcal{X}^{(i')} \mid i' < i\})$. Exact table order and masking/conditioning mechanics are not specified; reported `> 2.5×` slower than joint GRDM on Berka.
- **Hardware & Runtime Claims:** Single **NVIDIA A100-PCIE-40GB GPU** for all experiments (App. D.2.3). No wall-clock training/sampling table is provided; only two prose notes appear: (i) Sequential is `> 2.5×` slower than joint GRDM on Berka (Sec. 4.3), and (ii) all size-extrapolated RDBs up to `20.755M` rows (`10x`) generated in `< 2 hours` on a single GPU using smaller MLPs (App. E.4).

#### E. Evaluation Protocol & Exact Metric Formulas (Sec. 4.1, App. D.3, App. E)

- **Software Package:** `SDMetrics` **Version 0.18.0** (DataCebo, Dec 2024 [42]). All fidelity metrics are scaled to `[0, 100]` (`↑` higher is better).
- **Exact Fidelity Formulas (App. D.3):**
  1. **Cardinality (`↑`):** For each parent-child FK pair, compute child-count distribution per parent row in real vs. synthetic data; score $= (1 - \mathrm{KS}) \times 100$ where $\mathrm{KS} = \sup_x |F_{\mathrm{real}}(x) - F_{\mathrm{syn}}(x)|$; average across all parent-child pairs.
  2. **Column Shapes (`↑`):** Marginal distribution similarity per column: $(1 - \mathrm{KS}) \times 100$ for numerical columns, $(1 - \mathrm{TV}) \times 100$ for categorical columns ($\mathrm{TV} = \frac{1}{2}\sum_{\omega \in \Omega}|R_\omega - S_\omega|$); average across all columns of all tables.
  3. **Intra-Table Trends (`↑`):** Column-pair correlation similarity averaged across all intra-table column pairs:
     - Num–Num: Pearson $\rho_{A,B} = \mathrm{Cov}(A,B)/(\sigma_A \sigma_B)$, score $= \left(1 - \frac{|S_{A,B} - R_{A,B}|}{2}\right) \times 100$.
     - Cat–Cat: normalized joint contingency table TV distance $\mathrm{score} = \frac{1}{2}\sum_{\alpha,\beta}|S_{A,B}(\alpha,\beta) - R_{A,B}(\alpha,\beta)|$, reported as $(1 - \mathrm{score}) \times 100$.
     - Num–Cat: discretize numerical column into bins (bin count/rule not stated in paper; inherited from SDMetrics), then compute Cat–Cat contingency TV score.
  4. **Inter-Table Trends ($k$-hop, `↑`):** Same Column Pair Trends applied to column pairs from tables at graph distance $k \ge 1$ by denormalizing the table pair into a single table; averaged across all $k$-hop column pairs for each $k$. *(Exact join path selection when multiple paths or cycles exist—e.g. RelBench-F1—is not stated.)*
- **Higher-Order Graph Structure Metrics (App. E.3, Table 7):**
  - `Cardinality`: first-order per-edge-type node indegree distribution similarity.
  - `Correlations`: similarity of correlation between node indegrees of *different* edge types incident to the same table (e.g., actors per movie vs. ratings per movie).
  - `1-Hop`, `2-Hop`: inter-table indegree correlations across 1-hop / 2-hop neighbors (e.g., stores in region vs. purchases per store).
  - *(Exact normalization formulas not written out; assumed SDMetrics `[0, 100]` scale.)*
- **Privacy Metric (App. E.1, Table 4):**
  - **Mean DCR:** For each synthetic (or holdout) record, compute minimum L1 distance to training records; report mean across all evaluated records. *(Feature scaling prior to L1 and whether categorical columns are one-hot/label/excluded are not specified.)*
- **Metrics NOT Evaluated in Paper #9:** Zero classifier-two-sample tests (C2ST / XGBoost / GRU detection / MLD-TS), zero downstream ML utility (TSTR / MLE), zero temporal/sequential ordering or autocorrelation metrics (even though Berka, Instacart, CCS, and RelBench-F1 contain transactional/event timestamps).
- **Random Seeds & Variance Protocol:** Tables 1, 2, 6, 7 report `mean ± SD` across **3 random seeds** (Checklist Item 7, p. 25; Sec. 4.2, p. 8). The compiled text does **not** specify whether the 3 seeds re-train models or only re-sample (a commented-out draft line in `tex_src/sections/experiments.tex` line 40 says *"three runs of training and sampling"*), nor does it state the seed integers or `ddof` (`0` vs. `1`). Tables 4, 5, 8, 9 report single-run values with no SD.

#### F. Paper-Internal Anomalies, Omissions, & Stage 2 Verification Targets

1. **CRITICAL — Dimension-Table Verbatim Conditioning & Table 1 Evaluation Fairness (Sec. 3.5 vs. Table 1):**
   - GRDM pins **dimension tables** verbatim to real values at $t=0$ during both training and sampling: **3 of 6 tables** in `Instacart 05`, **3 of 9 tables** in `RelBench-F1`, **1 of 8** in `Berka`, and **1 of 5** in `CCS` (Table 3).
   - The paper **never states** whether dimension tables are excluded from `Column Shapes`, `Intra-Table Trends`, and `Inter-Table Trends` in Table 1, nor whether baselines (`ClavaDDPM`, `SingleTable`, `Denorm`, `SDV`) were also allowed to fix dimension tables verbatim! On `Instacart 05`, GRDM jumps to `98.39` Column Shapes (vs. `90.18` ClavaDDPM, `89.30` SingleTable) and `92.95` 2-hop (vs. `14.40` ClavaDDPM, `16.22` SingleTable, `0.00` Denorm). **Must verify in Stage 2** whether Table 1 scores include un-noised real dimension tables for GRDM while baselines had to synthesize them!
2. **CRITICAL — Unspecified Preprocessing, Scaling, Missingness, & Categorical Decoding:**
   - The paper omits numerical scaling/quantile transforms, `NaN` handling, date/time conversion, categorical inverse-rounding/clamping, L1-DCR feature normalization, and `SELECT_K` neighbor-sampling fanout caps.
3. **CRITICAL — Unspecified Holdout Split Ratios & Keys (App. E.1 & E.2):**
   - While Tables 1, 2, 6, 7, 8, 9 have no holdout split (`NO_HOLDOUT_POPULATION`), App. E.1 (Table 4) and App. E.2 (Table 5) introduce a train/holdout split without specifying the split ratio, seed, or multi-table split strategy for Berka and Instacart 05.
4. **Instacart 05 2-Hop Collapse & Negative Lower 1-Sigma Bound (`14.40 ± 20.37`) + Statistical `ddof=0` Fingerprint:**
   - In Table 1 (`Instacart 05`, 2-hop), `ClavaDDPM` reports `14.40 ± 20.37` (lower bound `-5.97 < 0` on a `[0, 100]` metric, violating NeurIPS Checklist Item 7's warning on symmetric error bars crossing valid bounds), and `Denorm` reports `0.00 ± 0.00`.
   - Mathematically, for 3 runs with 2 complete failures `[43.20, 0.00, 0.00]`, the mean is `14.40` and the **population SD (`ddof=0`)** is $14.40 \times \sqrt{2} = 20.365 \approx 20.37$ (whereas sample SD `ddof=1` would be `24.94`). This strongly suggests (hypothesis for Stage 2) both that `np.std(..., ddof=0)` was used across `n=3` seeds and that 2/3 ClavaDDPM seeds collapsed to `0.00` on Instacart 05 2-hop.
5. **SDV on California Has Exact `± 0.00` Across All 4 Metrics (Table 1):**
   - `SDV` on `California` reports `71.45 ± 0.00`, `72.32 ± 0.00`, `50.23 ± 0.00`, `54.89 ± 0.00`, whereas `SDV` on `CCS` exhibits huge variance (`± 8.40`, `± 4.38`, `± 1.00`, `± 9.62`). Verify in Stage 2 whether California SDV was run once, deterministically seeded, or transcribed from ClavaDDPM.
6. **Abstract Overclaim vs. Table 1 on Single-Table Metrics:**
   - Abstract claims GRDM *"achieves state-of-the-art performance on single-table fidelity metrics."* In Table 1, across the **12 single-table cells** (6 databases × `{Column Shapes, Intra-Table Trends}`), GRDM ranks #1 on only **4 of 12** cells (`Berka` Col Shapes & Intra-Table, `Instacart 05` Col Shapes, `CCS` Col Shapes); `SingleTable` beats GRDM on **8 of 12** cells, and even `ClavaDDPM` beats GRDM on **6 of 12** cells (`Instacart 05` Intra-Table, `Movie Lens` Col Shapes & Intra-Table, `CCS` Intra-Table, `California` Col Shapes & Intra-Table). Section 4.2 prose appropriately softens this to *"performs comparably to the best methods and even outperforms them on some databases."*
7. **Section 4.1 Prose vs. Table 1 Multi-Hop Scope Mismatch:**
   - Section 4.1 (p. 8) writes: *"Berka, Instacart 05, and RelBench-F1 exhibit the most complex inter-table correlations with up to 3-hop interactions."* However, Table 1 reports `3-hop` **only on Berka** (Depth 4); `Instacart 05` (Depth 3) and `RelBench-F1` (Depth 3) stop at `2-hop`.
8. **Hyperparameter / Model Size Parity Inconsistency (Sec. 4.1 vs. App. D.2):**
   - Sec. 4.1 states *"For all DDPM-based baselines, we use the same hyperparameters for model architecture and training as our model"*, whereas App. D.2.1–D.2.2 clarify that GRDM uses smaller 4-layer MLPs on tables $\le 10{,}000$ rows while baselines use ClavaDDPM's larger MLPs. Exact parameter counts are never reported.
9. **Omission of `RelBench-F1` in Table 7 (Higher-Order Graph Metrics):**
   - `RelBench-F1` has the richest FK graph (`9` tables, `13` FK pairs, Depth `3`), yet is omitted from Table 7 without explanation (while California's omission is natural since it has only 1 FK pair).
10. **Unspecified Smaller MLPs in Size Extrapolation (Tables 8–9) & MovieLens Inversion:**
    - App. E.4 states smaller MLPs are used for Tables 8–9 without reporting layer widths. On `California 1x` (Table 8 vs. Table 1), fidelity drops (`Column Shapes` `97.67` vs. `98.75`, `Intra-Table` `95.12` vs. `97.35`, `1-Hop` `94.64` vs. `96.16`), yet on `Movie Lens 1x` (Table 9 vs. Table 1), the smaller MLP unexpectedly *beats* full GRDM on `Column Shapes` (`97.56` vs. `97.22`) and `1-Hop` (`95.35` vs. `94.34`).
11. **Unspecified Algorithmic Details (Training Balance, Reverse $\sigma_t$, Sequential Order, RePaint `U/r`):**
    - Algorithm 1 samples $v \sim \mathrm{Uniform}(\mathcal{V})$ across all rows—if literal, tiny parent tables (hundreds of rows) receive $\sim 10^{-4}\times$ fewer gradient updates than million-row fact tables unless table-balanced batching is used in code.
    - Reverse variance hyperparameter $\sigma_t$ ($\beta_t$ vs. $\tilde\beta_t$) is not fixed in text.
    - Table 2 `Sequential` ablation omits the exact table order and conditioning design, and leaves unexplained why `Sequential` collapses catastrophically on `Berka` (`38.97` Col Shapes) and `Instacart 05` (`13.41` 2-hop) while nearly matching GRDM on `RelBench-F1` (`94.83 / 95.01 / 90.82 / 87.73`).
    - Table 5 RePaint inpainting omits jump length / resampling counts (`U, r`) while stating *"without any modification... to the sampling procedure"*.
12. **Verified Clean Arithmetic & Minor LaTeX/Editorial Artifacts:**
    - **Zero arithmetic errors in Table 1 & Sec. 4.2 prose:** Independent Python verification confirmed all **28 `Improvement (%)` cells** in Table 1 match `(GRDM - best_baseline) / best_baseline * 100` to $\le 0.01\%$, and all Section 4.2 prose gains (`+14.14%` Berka 3-hop, `+11.3%` Berka 2-hop, `5.73×` Instacart 05 2-hop, `+12.62%` RelBench-F1 2-hop, `+8.153%` mean 1-hop relative gain across 6 DBs) match Table 1 exactly. All overlapping cells across Tables 1, 2, 6, 7 also match verbatim.
    - Minor LaTeX/text artifacts: Table 3 prints `Intacart 05`; Checklist Item 10 (p. 26) prints *"Appendix 5"* due to `\label{app_broader_impact}` placed under unnumbered `\section*{Broader Impact}` inside Section 5; Table 6 (`gt_graph.tex`) is orphaned between App. E.2 and E.3 without surrounding prose; minor typos *"Training hyperparemters"* (App. D.2.1), *"conditing space"* (Sec. 4.3), *"the the graph setting"* and *"feature-specific node schedules"* [for TabDiff noise schedules] (App. A).

---

## Stage 2: Official Repository Forensic Audit

> **Forensic Scope:** Audited cloned official repository at `/Users/alfa/.gemini/antigravity/brain/ad917800-e1ea-4d24-a7ef-d4b11008c8d1/scratch/catB_repos/09_rdbdiff` (`https://github.com/ketatam/rdb-diffusion`, branch `main`, commit `bc0fb67b9cc6fc9a074e4c346cb2b717521f5444`, latest commit message: `"update README"`). All **22 Python files** (~4,400 LOC) were inspected directly and verified with read-only `ast.parse` (**0 syntax errors**).

### 2.1 Repository Provenance, Layout & License

| Field | Verified Repo Reality (`file:line`) |
| :--- | :--- |
| **GitHub URL** | `https://github.com/ketatam/rdb-diffusion` (`git remote -v`) |
| **Branch & Commit SHA** | `main` @ `bc0fb67b9cc6fc9a074e4c346cb2b717521f5444` (`git rev-parse HEAD`) |
| **License** | **No root `LICENSE` file** in repository; **`pyproject.toml:40`** declares `license = { text = "MIT" }`. |
| **Top-Level Structure** | `README.md` (104L), `pyproject.toml` (46L), `main.py` (477L), `configs/` (6 JSON configs: `berka.json`, `california.json`, `ccs.json`, `f1.json`, `instacart_05.json`, `movie_lens.json`), `data/` (3 bundled preprocessed DBs: `california/train`, `f1`, `movie_lens/preprocessed`), `rdbdiff/` (core package + vendored `third_party/tab_ddpm/` and `third_party/clava_ddpm/`). |
| **Syntax Audit (`ast.parse`)** | **22 / 22 `.py` files pass `ast.parse` cleanly** (`0` syntax errors). |
| **Missing Paper Artifacts in Repo** | **Zero** scripts exist for: (1) raw-to-preprocessed data creation (`README.md:83` admits *"currently working on cleaning up the code for data preprocessing"*), (2) Table 1 baselines (`SDV`, `SingleTable`, `Denorm`, `ClavaDDPM`), (3) Table 2 `Sequential` ablation, (4) Table 4 Privacy / Mean L1 DCR + holdout split, (5) Table 5 Missing Value Imputation / RePaint + `data/california/test/`, (6) Table 7 Higher-Order Structural Graph Metrics, and (7) multi-seed 3-run `mean ± SD` aggregation. |

### 2.2 Data Acquisition, Bundled Schemas, Preprocessing & Split Construction

1. **Bundled vs. External Data (`README.md:35-36`, `data/*`, `configs/*.json`):**
   - **3 of 6 databases are bundled in `data/`** (already preprocessed into integer-encoded CSVs + `*_domain.json` + `dataset_meta.json`, plus `*_label_encoders.pkl` on `f1` and `movie_lens`; all 3 bundled DBs have **`0` `NaN` cells**):
     - **`data/california/train/`** (`configs/california.json:4`): `household.csv` (`554,503` rows, `10` attrs: `FARM, OWNERSHP, ACREHOUS, TAXINCL, PROPINSR, COSTELEC, VALUEH, ROOMS, PLUMBING, PUMA`), `individual.csv` (`1,521,638` rows, `15` attrs: `RELATE, SEX, AGE, MARST, RACE, CITIZEN, SPEAKENG, SCHOOL, EDUC, GRADEATT, SCHLTYPE, EMPSTAT, CLASSWKR, INCTOT, DISABWRK`). **Total = `2,076,141` rows (`2.076M`, matching Table 8 `1x`), `25` non-key attributes** (contradicting Table 3's claimed `15` attrs and `1,690,642` rows — `1,521,638 / 1,690,642 = 0.900036`, proving `data/california/train/` is a **90% training split** whose matching `test/` holdout folder is NOT shipped!).
     - **`data/f1/`** (`configs/f1.json:4`): 9 tables, 13 FK pairs, Depth 3, **`74,063` total rows**, **`21` non-key attrs**: `driver` (`857`, 1 attr: `nationality` [42]), `circuit` (`77`, 3 attrs: `country` [35], `lat`, `lng`), `constructor` (`211`, 1 attr: `nationality` [24]), `race` (`820`, 2 attrs: `year`, `round`), `result` (`20,323`, 5 attrs: `grid, position_order, points, laps, status` [125]), `driver_standings` (`28,115`, 3 attrs: `points, position, wins`), `qualify` (`4,082`, 2 attrs: `number, position`), `constructor_standings` (`10,170`, 3 attrs: `points, position, wins`), `constructor_results` (`9,408`, 1 attr: `points`). Label encoders pickled with `scikit-learn 1.6.0`.
     - **`data/movie_lens/preprocessed/`** (`configs/movie_lens.json:4`): 7 tables, 6 FK pairs, Depth 2, **`1,249,411` total rows**, **`14` non-key attrs**: `actor` (`98,690`, 2 attrs), `director` (`2,201`, 2 attrs), `user` (`6,039`, 3 attrs), `movie` (`3,832`, 4 attrs), `movie2actor` (`138,349`, 1 attr), `movie2director` (`4,141`, 1 attr), `rating` (`996,159`, 1 attr). Label encoders pickled with `scikit-learn 1.4.1.post1`. *(Note: every continuous column in `movie_lens` has $\le 7$ unique integer values!)*
   - **3 of 6 databases are external (`berka`, `instacart_05`, `ccs`):** `README.md:36` points to ClavaDDPM's Google Drive zip (`https://drive.google.com/file/d/1H_IGsL7JuCJYlq_6TOmdIZ4-q-wFafCL/view?usp=sharing`), expected under `data/{berka,instacart_05,ccs}/preprocessed/` (`configs/{berka,instacart_05,ccs}.json:4`).
2. **Data Loading & PK/FK Reindexing (`rdbdiff/dataset.py:9-54`, `rdbdiff/utils/data.py:30-48`, `rdbdiff/utils/graph.py:39-40, 80-100`):**
   - `RDBDiffDataset` subclasses `relbench.base.Dataset` with `val_timestamp = None`, `test_timestamp = None` (`dataset.py:10-11`) and hardcodes `time_col = None` on every table (`dataset.py:51`).
   - `sort_columns()` (`utils/data.py:30-48`) reorders each table's columns to `[ID columns] + [continuous] + [discrete]`.
   - Raw PKs in `california/train/household.csv` (starts at `2408215`) and `movie_lens/actor.csv` (starts at `4`) are non-consecutive; `relbench.base.Dataset.get_db()` automatically reindexes all PKs/FKs to consecutive `0..N-1` integers before `make_pkey_fkey_graph` asserts `(df[table.pkey_col].values == np.arange(len(df))).all()` (`utils/graph.py:40`).
   - Forward edges `(child, f"f2p_{fkey}", parent)` and explicit reverse edges `(parent, f"rev_f2p_{fkey}", child)` are constructed (`utils/graph.py:91-100`); tables with zero non-key attributes receive a dummy `__const__ = 1.0` column (`utils/graph.py:48-52`).
3. **Exact Scaling, Missingness, Date/Time & Post-Processing (`rdbdiff/utils/data.py:76-237`):**
   - **Unified `QuantileTransformer` on BOTH Numerical AND Categorical Columns (`utils/data.py:76-120`):** Fits per-table `sklearn.preprocessing.QuantileTransformer(output_distribution="normal", n_quantiles=max(min(X.shape[0] // 30, 1000), 10), subsample=int(1e9), random_state=seed)` on `df[cols_no_id]` (all continuous + integer-encoded discrete columns jointly!), caching to `workspace_dir/normalizers/{table}_normalizer.pkl` (`main.py:201-202`).
   - **Scaler Fit Scope:** Fit on **100% of the loaded `data_path` database** (no train/val/test split exists in `main.py`; for California, `data_path = "data/california/train"` is already a pre-split 90% folder, while all other 5 configs load full preprocessed databases).
   - **Missing-Value (`NaN`) & Date/Time Handling:** **None in code.** `normalize()` passes raw arrays directly to `QuantileTransformer`; `time_col=None` (`dataset.py:51`); `README.md:86` requires callers to pre-convert dates to relative numbers and remove free text / `NaN`s offline.
   - **Post-Sampling Decoding & Undisclosed Discrete Snapping (`main.py:401-416`, `utils/data.py:123-237`):**
     1. `denormalize_data()` calls `QuantileTransformer.inverse_transform(X)` (`utils/data.py:148`).
     2. Categoricals: `np.round(X_syn_cat).astype(int)` then `np.clip(..., 0, len(real_unique) - 1)` (`utils/data.py:178-185`; line 184 hard-asserts real categorical values are contiguous `0..C-1` with zero gaps!).
     3. Numericals: `np.round(X_syn_num, 6)` (`utils/data.py:198`), **PLUS** any continuous column whose real values have `<= 32` unique integers (`len(uniq_vals) <= 32 and ((uniq_vals - np.round(uniq_vals)) == 0).all()`, `utils/data.py:201-205`) is **snapped to the nearest real unique value** via `scipy.spatial.distance.cdist(...).argmin(axis=1)` (`round_columns`, `utils/data.py:210-211, 229-237`).
4. **Split Construction Code (`main.py`, `third_party/clava_ddpm/pipeline_utils.py:47-130, 323-325`):**
   - `main.py` has **zero train/val/test splitting logic** (`NO_HOLDOUT_POPULATION` on `data_path`).
   - Vendored `pipeline_utils.py:47-74, 116-125` contains ClavaDDPM's `train_val_test_split` (90/10, seed `1234`), but `load_multi_table()` (`pipeline_utils.py:323-325`) calls `pipeline_process_data(..., ratio=1, save=False)`, so the split function is **dead code**.
   - **No Table 4/5 holdout split script or `data/california/test/` exists anywhere in the repository.**

### 2.3 CRITICAL Forensic Check — Dimension-Table Handling & Table 1 Evaluation Fairness

- **Exact Hardcoded `dimension_tables` (`configs/*.json:5-9`):**
  - `berka.json`: `["district"]` (1/8 tables)
  - `instacart_05.json`: `["aisle", "department", "product"]` (**3/6 tables = 50% of schema!**)
  - `f1.json`: `["driver", "circuit", "constructor"]` (**3/9 tables = 33% of schema!**)
  - `ccs.json`: `["product"]` (1/5 tables)
  - `movie_lens.json`: `[]` | `california.json`: `[]`
- **Finding 1 — Verbatim Real Attributes AND Exact Real Per-Row In-Degrees / FKs Are Copied (`rdbdiff/random_graph_sampler.py:75-83, 373-374`):**
  - Contrary to Paper Sec. 3.5's claim that edges to dimension tables are *"still stochastically sampled from our model"*, `RandomGraphSampler.sample_structure()` (`random_graph_sampler.py:75-83`) executes:
    ```python
    if self.dimension_tables is not None and relation_order_child in self.dimension_tables:
        print(f"Using real in-degrees for dimension table {dimension_table}.")
        self.synthetic_table_to_structure[dimension_table] = deepcopy(
            self.real_table_to_structure[dimension_table]
        )
    ```
    Because `add_in_degrees_to_df()` (`random_graph_sampler.py:65, 260-292`) has already populated `<child>_in_degree` columns on `real_table_to_structure`, copying it verbatim preserves: (a) exact real row counts (ignoring `size_multiplier`!), (b) exact real FK links between dimension tables (e.g., `aisle -> product` and `department -> product` in `instacart_05`), and (c) **exact real per-row child in-degrees** (guaranteeing exact `100.0` Cardinality on single-parent edges leaving dimension tables and directly causing Table 7's `100.0 ± 0.00` 1-Hop indegree score on `Instacart 05`!).
  - `initialize_features_for_sampled_structure()` (`random_graph_sampler.py:373-374`) copies real attributes verbatim: `synthetic_df[cols_no_id] = deepcopy(df[cols_no_id])`.
  - During training/sampling, dimension tables are excluded from seed nodes (`dataloader.py:31-42`), excluded from MLPs (`main.py:247-248`, `model.py:191-192`), kept un-noised at `t=0` (`model.py:77-82`, `sampler.py:58-59, 87-89, 113-117`), and normalized with the cached `QuantileTransformer` (`main.py:365-367`, `# VERY IMPORTANT when using dimension tables`).
- **Finding 2 — Dimension Tables Are NOT Excluded from Table 1 SDMetrics Scoring (`main.py:421-445`, `gen_multi_report.py:154-219`):**
  - `main.py:421-428` writes **all** tables—including verbatim-copied `dimension_tables`—to `synthetic_database/{table}_synthetic.csv`, and calls `gen_multi_report(real_data_path, syn_data_path, metadata_dir, eval_save_dir)` (`main.py:440-445`).
  - `gen_multi_report()` (`gen_multi_report.py:154-219`) **does not even take a `dimension_tables` argument**: SDMetrics evaluates `Column Shapes`, `Intra-Table Trends`, `Cardinality`, and `Inter-Table Trends (1/2/3-hop)` across **all tables including verbatim-copied dimension tables**.
  - On **`Instacart 05`**, all three upper-level tables (`aisle`, `department`, `product`)—plus the entire `aisle -> product` and `department -> product` FK links and exact per-product `order_product` in-degrees—are copied verbatim from real data and directly scored inside `Column Shapes` (`98.39`), `Cardinality` (`99.96`), `1-hop` (`88.49`), and `2-hop` (`92.95`, i.e., `aisle/department -> product -> order_product`), while ClavaDDPM / SingleTable / Denorm had to synthesize them!
- **Finding 3 — Paper Sec. 3.5 Dimension-Table Definition Is Violated on `RelBench-F1` (`data/f1/*.csv`):**
  - In bundled `data/f1/`, `driver` (`857` rows) has only `nationality` (`42` unique discrete values), `circuit` (`77` rows) has `country` (`35` unique discrete) + `lat`/`lng` (continuous), and `constructor` (`211` rows) has only `nationality` (`24` unique discrete). **Zero** of the 3 hardcoded `f1` dimension tables satisfy Paper Sec. 3.5's definition (*"at least one categorical column, where each possible category appears only once"*), because unique name columns were stripped prior to release.

### 2.4 Model, Training, Sampling & Graph Generation Code

- **CLI Command & Configs (`main.py:45-133`, `configs/*.json`):**
  - Entry point: `python main.py configs/<db>.json --exp_name <name> --seed <seed> [--fixed_structure] [--n_hops 1] [--num_neighbors -1] [--train_batch_size 4096] [--no_wandb] [--cpu]`.
  - All 6 `configs/*.json` share: `gnn_aggr="sum"`, `d_layers=[512, 1024, 1024, 1024, 1024, 512]`, `dropout=0.0`, **`dim_t=128`**, `num_timesteps=2000`, `gaussian_loss_type="mse"`, `scheduler="cosine"`, `lr=6e-4`, `weight_decay=1e-5`, `sample_batch_size=20000`, `size_multiplier=1.0`; `steps=100000` (`california`) vs `200000` (other 5 DBs).
- **Architecture Discrepancies (`main.py:234-264`, `rdbdiff/model.py:157-255`):**
  - **GNN Hidden Width = `128` (NOT `256`!):** `model.py:178-186` projects each node type via `nn.Linear(d_in, dim_t)` and instantiates `relbench.modeling.nn.HeteroGraphSAGE(channels=dim_t, aggr="sum", num_layers=n_hops)` with `dim_t=128` from every config!
  - **Small-Table MLP = 3 layers `[512, 1024, 512]` (NOT 4 layers `[512, 1024, 1024, 512]`!):** `main.py:249-252` assigns `d_layers` (6 layers, `~4.27M` params/table) if `num_nodes >= 10000`, else **`[512, 1024, 512]`** (3 layers, `~1.12M` params/table vs. `~2.17M` for paper-claimed 4 layers).
  - Exact parameter counts are computed and logged to W&B (`main.py:279-289`, `utils/logging.py:4-13`), though omitted from the paper.
- **Neighbor Sampling, Training Loss & EMA (`dataloader.py:11-79`, `model.py:46-154`, `trainer.py:15-185`):**
  - **Homogenized `NeighborLoader` Trick (`dataloader.py:29-79`):** Converts `HeteroData` to homogeneous (`data.to_homogeneous()`) so a single PyG `NeighborLoader` can sample mixed-type seed nodes uniformly across all non-dimension nodes, with `num_neighbors=[-1]` (unbounded **all** 1-hop neighbors, `main.py:84`) and **`disjoint=True`** (`main.py:223`, requires `pyg-lib`) so each seed node gets its own isolated subgraph noised at the same timestep $t$, then converts back via `make_heterogeneous()`.
  - **Undisclosed Table-Balanced Loss (`model.py:131-154`, `gaussian_multinomial_diffsuion.py:337`):** `_gaussian_loss` computes per-feature **mean** MSE (`mean_flat((noise - model_out)**2)`), and `model.py:151-153` aggregates **`torch.stack([loss_node_type.mean() for loss_node_type in node_type_to_loss.values()]).sum()`** — giving every table present in the 4,096-node batch **equal weight (`1.0`)** regardless of whether it contributed 1 node or 3,500 nodes!
  - **Undisclosed EMA & Linear LR Annealing (`trainer.py:33-35, 65-69, 99, 153-156`, `utils_train.py:17-26`):** Maintains an EMA denoiser (`rate=0.999`, `model_ema.pt`), decays LR linearly `lr = init_lr * (1 - step / steps)`, and samples exclusively from `model_ema.pt` (`main.py:320`, `sampler.py:27-32`).
- **Sampling & Reverse Variance (`sampler.py:44-148`, `gaussian_multinomial_diffsuion.py:248-256, 362-387`):**
  - `NFE = 2,000` full-graph passes (`for t in reversed(range(0, 2000))`, `sampler.py:64`) in batches of `sample_batch_size = 20000` with `disjoint=False`, `shuffle=False` (`sampler.py:141-143`). Rebuilds `NeighborLoader` and invokes `torch.cuda.empty_cache(); gc.collect()` at **every single timestep** (`sampler.py:69, 125-127`).
  - Reverse variance (`gaussian_multinomial_diffsuion.py:248-256, 380-386`): $\sigma_t^2 = \beta_t = 1 - \alpha_t$ for $t \ge 1$ and $\tilde\beta_1$ at $t=0$ (no noise added when `t == 0`), `clip_denoised=False` (`sampler.py:105`).
  - **Zero RePaint / inpainting code** exists in `sampler.py`.
- **Random Graph Sampler Quirks (`rdbdiff/random_graph_sampler.py:59-259`):**
  - Multi-parent matching (`random_graph_sampler.py:193, 215-227`): truncates stub pool to `n_fkeys = min(stubs.size for stubs in parents_stubs)` (explaining why MovieLens `1x` drops from `1.249M` to `1.221M` rows in Table 9!) and **unconditionally forces `np.unique(fkeys_sampled_all, axis=0)`** (`line 219`, ignoring `check_uniqueness_fkeys()` — `# TODO: if not unique in the real data, skip next line` at line 218), which silently discards duplicate multi-parent interactions!
  - Calls **`np.concat(...)`** (`lines 215, 279, 280`), requiring **NumPy $\ge$ 2.0**.

### 2.5 Evaluation Code (`rdbdiff/third_party/clava_ddpm/gen_multi_report.py`, `report_utils.py`, `pipeline_utils.py`)

- **Evaluator Implementation:** Vendored directly from ClavaDDPM; calls `sdv.evaluation.multi_table.evaluate_quality` (`gen_multi_report.py:8, 178`) for `Column Shapes` (`Score[0]*100`), `Cardinality` (`Score[2]*100`), `Intra-Table Trends` (`Column Pair Trends`), and `1-hop` (`Intertable Trends`), and `sdv.evaluation.single_table.evaluate_quality` (`gen_multi_report.py:9, 103`) on recursively left-merged directed chains for $k \ge 2$-hop (`get_long_range`, `lines 28-151`).
- **Directed Parent $\to$ Child Paths Only (`gen_multi_report.py:28-52`):** `find_paths_with_length_greater_than_one()` runs DFS strictly along directed `parent -> child` edges in `dataset_meta["relation_order"]` — **never** evaluates undirected common-child sibling paths (e.g., `actor -> movie2actor <- movie`), which is why Movie Lens/CCS only have 1-hop and RelBench-F1 stops at 2-hop (`circuit -> race -> {result,...}`).
- **Broken Standalone CLI (`gen_multi_report.py:222-230`):** `__main__` calls `gen_multi_report(args.real_data_path, args.syn_data_path, args.syn_data_type)` (3 args) while line 154 expects 4 args `(real_data_path, syn_data_path, metadata_dir, eval_save_dir)` (`main.py:440-445` calls it correctly with 4 keyword args).
- **Missing Evaluators:** Zero code for C2ST, Table 4 Mean L1 DCR, Table 7 Higher-Order Graph Metrics, or 3-seed `mean ± SD` aggregation (`ddof` unverifiable in code).

### 2.6 Dependencies & Build Risk (`pyproject.toml`, `README.md:14-33`)

- **Python & PyTorch:** `requires-python >= 3.11`, pinned `torch == 2.5.1` (`pyproject.toml:12, 39`).
- **CRITICAL Build Risk — `pyg-lib` (`README.md:30`, `dataloader.py:46-57`):** `NeighborLoader(..., disjoint=True)` **hard-requires `pyg-lib`** (`pip install pyg-lib -f https://data.pyg.org/whl/torch-2.5.1+cu124.html`). Compiled C++/CUDA wheel only available for matched `(torch, cuda/cpu)` pairs; high build/install friction on macOS Apple Silicon or non-cu124 CUDA stacks.
- **Unpinned Breaking Dependencies (`pyproject.toml:15-38`):**
  - `numpy` unpinned, yet `random_graph_sampler.py:215, 279, 280` calls **`np.concat` (NumPy $\ge$ 2.0 only)**.
  - `sdv` unpinned (paper cites `SDMetrics 0.18.0`; newer `sdv` versions deprecate `SingleTableMetadata`/`MultiTableMetadata` used in `gen_multi_report.py:10` and `report_utils.py:4`).
  - `relbench[full]` unpinned (pulls `torch-geometric`, `torch-frame`, `duckdb`, `pooch`), risking version conflicts with `torch==2.5.1` + `numpy>=2.0`.
  - Unnecessary notebook/dev packages (`jupyterlab`, `ipympl`, `ipdb`, `pre-commit`) bundled into core `[project].dependencies` (`pyproject.toml:29-36`).

---

## Stage 3: Paper-vs-Repo Discrepancy Log

| Category | Stage 1 (Paper Claim) | Stage 2 (Repo Reality — Exact `file:line`) | Impact / Root Cause |
| :--- | :--- | :--- | :--- |
| **Dimension Tables: Edges & In-Degrees** | Sec. 3.5 (p. 7): Dimension-table attributes are fixed at `t=0`, while links/edges to them (*"customers' nationalities"*) are *"still stochastically sampled from our model."* | `random_graph_sampler.py:75-83` executes `deepcopy(self.real_table_to_structure[dimension_table])` **after** `add_in_degrees_to_df()` (`line 65`), copying **exact real PKs, exact real FKs between dimension tables, and exact real per-row child in-degrees** verbatim (also bypassing `size_multiplier`!). | Guarantees exact `100.0` Cardinality on single-parent edges leaving dimension tables and directly produces Table 7's `100.0 ± 0.00` 1-Hop indegree correlation on `Instacart 05`. |
| **Dimension Tables: Table 1 Scoring Fairness** | Sec. 3.5 & Table 1: Never states whether verbatim-copied dimension tables (`Instacart 05`: 3/6, `RelBench-F1`: 3/9, `Berka`: 1/8, `CCS`: 1/5) are excluded from Table 1 metrics or fixed in baselines. | `main.py:421-445` & `gen_multi_report.py:154-219`: **Dimension tables ARE written verbatim into `synthetic_database/` and SCORED directly by SDMetrics** (`gen_multi_report` has no `dimension_tables` filter). On `Instacart 05`, `aisle`, `department`, and `product` (half the DB + all `aisle/dept -> product` links + exact `product` in-degrees) are scored verbatim! | **Severe benchmark fairness distortion:** GRDM receives free `~100.0` scores on copied real dimension tables and dimension-to-dimension joins, inflating `Instacart 05` Column Shapes (`98.39`), Cardinality (`99.96`), and 2-hop (`92.95` vs baselines' `0–16.22`). |
| **Dimension-Table Definition on `RelBench-F1`** | Sec. 3.5 (p. 7): Dimension tables contain *"at least one categorical column, where each possible category appears only once."* | `configs/f1.json:5-9` hardcodes `["driver", "circuit", "constructor"]`, yet in `data/f1/*.csv` `driver` (`857` rows) only has `nationality` (`42` unique), `circuit` (`77`) has `country` (`35` unique discrete; `lat/lng` continuous), and `constructor` (`211`) has `nationality` (`24` unique). | **0 of 3** `f1` dimension tables satisfy the paper's operational rule in the shipped preprocessed data (unique name strings were dropped offline). |
| **GNN Hidden Dimension** | App. D.2.1 (p. 18): *"hidden dimension of **256** for the GNN."* | All 6 `configs/*.json:18-22` set `"dim_t": 128`; `model.py:178-186` sets `projs` output and `HeteroGraphSAGE(channels=dim_t)` to **`128`**. | Actual GNN width is **half** the reported width (~4× fewer GNN parameters). |
| **Small-Table MLP Depth & Threshold** | App. D.2.1 (p. 18): 6 layers `[512, 1024×4, 512]` if rows `> 10,000`, else **4 layers `[512, 1024, 1024, 512]`**. | `main.py:249-252`: `>= 10000` gets `d_layers`, else **3 layers `[512, 1024, 512]`** (~1.12M vs ~2.17M params). | Small-table MLPs are ~2× smaller than reported in the paper. |
| **California Dataset Row & Attribute Counts** | Table 3 (p. 18): `California` has `Total # Attributes = 15`, `# Rows in Largest Table = 1,690,642`; Tables 1/8 evaluate full DB (Table 8 `1x = 2.076M`). | `configs/california.json:4` loads bundled `data/california/train/`: `household` (`554,503` rows, `10` attrs) + `individual` (`1,521,638` rows, `15` attrs) = **`2,076,141` rows (`2.076M`), `25` non-key attrs**. `1,521,638 / 1,690,642 = 0.900036` (exact 90% train split!). | Table 3 miscounted California attributes (`15` instead of `25`) and reported pre-split full `individual` rows (`1.69M`), whereas the code trains & evaluates on the **90% `train/` split** (`1.52M` individuals, `2.076M` total) with no `test/` split shipped. |
| **Preprocessing, Scaling, `NaN`, Date & Rounding** | Sec. 3.4.1 & App. C.2: Mentions only integer label encoding `{0..n-1}`; omits continuous scaling, `NaN`s, dates, and categorical/discrete decoding. | `utils/data.py:76-120`: Fits `QuantileTransformer(output_distribution="normal")` jointly on **both continuous AND integer-encoded categorical columns** (fit on 100% of `data_path`). `utils/data.py:161-237`: Clips rounded categoricals to `[0, C-1]` (asserts zero gaps) and **snaps continuous columns with `<= 32` unique integers to nearest real unique value** (`round_columns` via `cdist`). Zero `NaN` or date handling (`dataset.py:51`: `time_col=None`); zero raw prep scripts (`README.md:83`). | Undisclosed quantile normalization of categoricals and ClavaDDPM-style nearest-unique snapping (which snaps **100% of continuous columns** on Movie Lens!). Raw-to-preprocessed pipeline is missing. |
| **Loss Function Weighting** | Eq. 8 & Alg. 1: Unweighted node-uniform $\|\boldsymbol{\epsilon}_v - \hat{\boldsymbol{\epsilon}}_v\|^2$ over $v \sim U(\mathcal{V})$. | `model.py:139-153` & `gaussian_multinomial_diffsuion.py:337`: Per-feature **mean** MSE (`mean_flat`) averaged **per node type** and **summed equally across tables** (`torch.stack([l.mean() ...]).sum()`). | Undisclosed table-balanced loss reweighting prevents tiny parent tables from starving under uniform node sampling. |
| **EMA Model & LR Annealing** | App. D.2.1: AdamW `lr=6e-4`, `wd=1e-5`; no mention of EMA or LR schedule. | `trainer.py:33-35, 65-69, 99, 153-156`, `main.py:320`, `sampler.py:27-32`: Uses **EMA (`rate=0.999`, `model_ema.pt`)** for all sampling and **linear LR decay** to `0`. | Essential training/sampling stabilizers omitted from paper. |
| **Missing Experiments & Scripts (Tables 1, 2, 4, 5, 7, 8–9)** | Checklist Item 5 (p. 25): *"code is publicly available... sufficient instructions to faithfully reproduce the main experimental results."* | **0 lines of code** for: Table 1 baselines (`SDV, SingleTable, Denorm, ClavaDDPM`), Table 2 `Sequential` ablation, Table 4 Privacy/DCR + holdout splits, Table 5 RePaint Imputation + `california/test/`, Table 7 Higher-Order Graph Metrics, multi-seed 3-run aggregation (`ddof` unverifiable), and raw preprocessing; Tables 8–9 smaller MLP `d_layers` undisclosed; `berka`/`instacart_05`/`ccs` require external ClavaDDPM Google Drive download (`README.md:36`). | Only single-seed GRDM (`Table 1` GRDM column & `Table 2/6` `Real Graph` column, plus `size_multiplier` infrastructure) is actually implemented in the repo. |
| **Multi-Parent Uniqueness & `np.concat`** | Sec. 3.3 & Fig. 2: General random matching for multi-parent tables (Fig. 2 `Transactions` allows multiple edges between same `(Customer, Product)`). | `random_graph_sampler.py:193, 219`: Truncates to `min(stubs.size)` and **unconditionally runs `np.unique(fkeys_sampled_all, axis=0)`** (`# TODO` at line 218). Uses `np.concat` (`lines 215, 279, 280`), breaking on NumPy 1.x. | Silently drops duplicate multi-parent interactions on general RDBs; hard-requires NumPy $\ge$ 2.0 despite unpinned `numpy` in `pyproject.toml:15`. |
| **Evaluator CLI & Scope** | App. D.3: `SDMetrics v0.18.0`; $k$-hop pairs across tables at distance $k$. | `pyproject.toml:37` leaves `sdv` unpinned; `gen_multi_report.py:28-52` evaluates **directed parent$\to$child paths only** (skipping common-child 2-hop paths); `gen_multi_report.py:222-230` standalone CLI is broken (passes 3 args to 4-arg function). | Standalone evaluation CLI crashes; unpinned `sdv` risks version drift from `SDMetrics 0.18.0`. |
| **License & Dependencies** | Checklist Item 12–13: `[Yes]` without naming license. | No root `LICENSE` file; `pyproject.toml:40` specifies `MIT`. `dataloader.py:46, 57` hard-requires compiled C++/CUDA `pyg-lib` (`torch==2.5.1+cu124`) for `disjoint=True`. | Clean install fails on macOS or mismatched CUDA without manual `pyg-lib` wheel matching. |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Assessment of Paper #9's Own 6-Database Relational Benchmark
1. **Does DISB need GRDM's exact split (`NO_HOLDOUT_POPULATION` + `dimension_tables` pinning) for a fair head-to-head comparison?**
   - **No.** Paper #9's 6 databases (`California`, `Movie Lens`, `RelBench-F1`, `Berka` 8-table, `Instacart 05`, `CCS`) are primarily **non-sequential, arbitrary-DAG relational databases** (static census, movie-actor-rating graphs, e-commerce baskets) evaluated exclusively on static SDMetrics marginals/correlations without holdout splits or temporal metrics. Moreover, **GRDM's Table 1 protocol is methodologically contaminated** on the 4 databases with `dimension_tables` (`Berka`, `Instacart 05`, `RelBench-F1`, `CCS`) because `random_graph_sampler.py:75-83, 373-374` copies both real dimension-table attributes AND exact real per-row in-degrees/FKs verbatim and `gen_multi_report.py:154-219` scores those copied tables directly inside Table 1!
   - The true shared scientific overlap between **RDBDiff/GRDM** and **DISB** is on Paper 4's sequential-relational benchmarks **`P02` (`Rossmann`, `Airbnb`, `Berka` `ENTITY_HOLDOUT`)** and **`P03` (`PTB-XL`, `Walmart`, plus optional 2-table factored `CMAPSS`/`Citi Bike` `NO_HOLDOUT_POPULATION`)**, where GRDM serves as a **strong non-autoregressive static-graph relational diffusion baseline** alongside `ClavaDDPM`, `RelDiff`, `REaLTabFormer`, `TabularARGN`, `TabDiT`, and `SDV-PAR`.
2. **Methodological flaws in `09_rdbdiff` that MUST be fixed when running GRDM on `P02` and `P03`:**
   - **Mandatory `dimension_tables = []` and `--fixed_structure = False`:** Under `P02` (`ENTITY_HOLDOUT`), pinning any parent or lookup table in `dimension_tables` or passing `--fixed_structure` (`main.py:375`) leaks real training entities, attributes, and exact child cardinalities directly into the synthetic bank. Both MUST be disabled (`dimension_tables = []`, `generate_structure = True`) for every `P02` and `P03` run.
   - **Strict Train-Only Fitting on `P02` (`ENTITY_HOLDOUT`):** Point `data_path` exclusively to the `protocol/prepare.py` training-entity split (`892` Rossmann stores, `8,000` Airbnb users, `3,600` Berka accounts) so `QuantileTransformer` (`utils/data.py:110-116`), `RandomGraphSampler` empirical indegrees (`random_graph_sampler.py:260-316`), `round_synthetic_data` (`utils/data.py:161-237`), and GRDM weights never touch held-out test entities. Set `size_multiplier` (or `root_table_to_size`) to generate the exact test-cohort entity count (`223` Rossmann, `2,000` Airbnb, `900` Berka) for matched scoring.
   - **Missing-Value, Timestamp, & Category Contiguity Hygiene:** Because `rdbdiff` has zero `NaN` handling, sets `time_col=None` (`dataset.py:51`), and hard-asserts contiguous `0..C-1` categorical integers (`utils/data.py:184`), `protocol/prepare.py` must export train-fit imputed / explicit-missing-category encoded CSVs with relative numeric timestamps and contiguous `0..C-1` IDs before calling GRDM, then invert timestamps/categories cleanly into the shared physical bank scored by canonical `evaluate.py`.
   - **Architectural Boundary (Why GRDM Fails Temporal Fidelity on `P02`/`P03`):** GRDM treats each entity's child rows as an **unordered bag of star-graph neighbors** (`parent <-> child` edges, `time_col=None`) with zero child-to-child temporal edges, zero chronological monotonicity constraint, and zero calendar-grid coupling. Evaluating GRDM unmodified (with `dimension_tables=[]`) on `P02`/`P03` directly isolates the value of DISB's explicit sequential WindowAxial bridge vs. unordered graph-conditional relational diffusion.
   - **Multi-Parent & Single-Table Caveats on `P03`:** For pure single-table cohorts (`CMAPSS`, `Citi Bike`), `RandomGraphSampler` (`random_graph_sampler.py:90`) and `HeteroGraphSAGE` require at least one parent-child edge; running GRDM requires factoring each entity into a dummy 2-table `(entity_id_parent [__const__], trajectory_child)` schema (in which case `K=1` only passes a constant from parent and aggregates unordered siblings across diffusion steps). For multi-parent schemas (e.g., `Walmart` if `depts` references both `stores` and `features`), verify FK tuple uniqueness or patch `random_graph_sampler.py:219` (`np.unique`) so repeated interactions are not silently dropped.

### 4.2 Exact DISB WindowAxial Packing Contract (Shared Pipelines `P02` & `P03`)

*(DISB is evaluated against RDBDiff/GRDM on the exact same train-only splits and canonical `evaluate.py` physical banks—matching Paper #1 `01_seq2synth` Stage 4 contracts so a **single DISB run per dataset** compares head-to-head against `RDBDiff/GRDM`, `TabDiT`, `TabularARGN`, `REaLTabFormer`, `ClavaDDPM`, `RelDiff`, and `SDV-PAR`:)*

- **`P02` (`ENTITY_HOLDOUT` — `Rossmann` 892/223, `Airbnb` 8,000/2,000, `Berka` 3,600/900):**
  - **Rossmann:** `W = 61` daily steps; `p = 9` static `store` features + `q = 6` dynamic `historical` channels (`Customers, Sales, Open, Promo, StateHoliday, SchoolHoliday`); active mask `m = 1^{61}`; supplied design `D` = deterministic 61-day `(Date, DayOfWeek)` calendar grid; mixed-type encoder (train-only quantile/Box-Cox on continuous + discrete bridge/simplex on categoricals, zero-clamping on `Open=0`); blockwise recoupling `{static store} | {Sales, Customers, Open} | {Promo, StateHoliday, SchoolHoliday}`; unconditional joint generation (no SMC).
  - **Airbnb:** `W = 64` padded sessions (mean `19.74`); `p = 15` static `users` attributes + `q = 5` dynamic `sessions` channels (`action, action_type, action_detail, device_type, log1p(secs_elapsed)`); binary active mask `m ∈ {0,1}^{64}`; supplied design `D` = relative step index `0..63`; train-only frequency-capped categorical + `log1p`-quantile continuous codec; blockwise recoupling `{static user} | {action hierarchy} | {device, duration, active_mask}`; unconditional joint generation (no SMC).
  - **Berka (2-table `account -> trans`, TabDiT/P02 schema):** `W = 128` padded transactions (mean `49.74`); `p = 5` static `account`/district attributes + `q = 6` dynamic `trans` channels (`type, operation, amount, balance, k_symbol`, monotone `Δt`/timestamp); binary active mask `m ∈ {0,1}^{128}`; supplied design `D` = relative transaction order + start-date anchor with nonnegative `Δt` increments (enforcing chronological order natively, unlike GRDM's unordered star graph); train-only signed-log/quantile continuous codec + explicit missing token for `k_symbol`; blockwise recoupling `{static account} | {start_date, Δt, active_mask} | {type, operation, k_symbol, amount, balance}`; unconditional joint generation (no SMC).
- **`P03` (`NO_HOLDOUT_POPULATION` — `PTB-XL`, `Walmart`, `CMAPSS`, `Citi Bike`):**
  - **PTB-XL (`1,000` ECGs × `100` steps):** `W = 100`; `p = 17` static `ptbxl_database` + `diagnostic_superclass`, `q = 12` continuous ECG leads; `m = 1^{100}`; `D` = step `0..99`; continuous z-score/robust + mixed static codec; blockwise recoupling `{static metadata} | {limb leads 0..5} | {precordial leads 6..11}`; unconditional (no SMC).
  - **Walmart (Revised Canonical Roster — `45` stores × weekly grid `W`):** `p = 2` static `stores` (`Type, Size`), `q = 10` weekly `features` + canonical store-department `Weekly_Sales` roster; `m = 1^W` (features) + explicit `(Store, Dept, Date)` roster active mask `m_dept`; `D` = deterministic weekly `(Date, IsHoliday)` calendar; continuous quantile + discrete categorical codec (never interpolating `IsHoliday`); blockwise recoupling `{static stores} | {weekly macro/promo features} | {Weekly_Sales & roster mask}`; unconditional (or direct paired conditional training for 2nd-stage `depts`, no SMC).
  - **CMAPSS (`709` engines, `W = 362`) & Citi Bike (`5,793` bikes, `W = 192`):** Single-table variable-length trajectories (`p = 0/1`, `q = 24` / `q = 13`, binary active mask `m`, relative cycle/order design `D`, unconditional, no SMC). *(Note: pure single-table cohorts require synthetic 2-table `(entity_parent, child)` wrapping to run GRDM as a baseline.)*

---

## Stage 5: Reproducibility Verdict (Per Experiment / Component)

| Component / Experiment (`Paper, Dataset, Task`) | Verdict | Strict Evidence & Exact Blocker / Fix Summary |
| :--- | :--- | :--- |
| **GRDM Main Benchmark (`Table 1` GRDM col) & `Real Graph` Ablation (`Table 2` / `Table 6`) on 3 Bundled DBs (`California`, `Movie Lens`, `RelBench-F1`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Official code (`main.py`, `rdbdiff/*`, commit `bc0fb67b`), all 3 preprocessed DBs (`data/{california/train,movie_lens/preprocessed,f1}`), configs, and SDMetrics evaluator (`gen_multi_report.py`) exist and pass `ast.parse` (22/22). Not `FULLY_REPRODUCIBLE` due to: (1) hard `pyg-lib` binary wheel dependency (`torch==2.5.1+cu124`) + unpinned `numpy` must be pinned `>=2.0` (`np.concat` in `random_graph_sampler.py:215,279,280`) + unpinned `sdv` vs `SDMetrics 0.18.0`; (2) `data/california/train/` is a 90% split (`1,521,638` rows, `25` attrs) conflicting with Table 3 (`1,690,642` rows, `15` attrs); (3) code diverges from App. D.2.1 (`dim_t=128` vs `256`, small MLP `[512,1024,512]` vs 4-layer); (4) no multi-seed 3-run aggregation script or raw prep scripts; (5) `f1` Table 1 scores include 3 verbatim-copied `dimension_tables` with copied real in-degrees. |
| **GRDM Main Benchmark (`Table 1` GRDM col) & `Real Graph` Ablation (`Table 2`) on 3 External ClavaDDPM DBs (`Berka`, `Instacart 05`, `CCS`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Exact configs (`configs/{berka,instacart_05,ccs}.json`), full `main.py` pipeline, and evaluator exist; `README.md:36` provides the public ClavaDDPM Google Drive archive to populate `data/{berka,instacart_05,ccs}/preprocessed/`. Requires downloading external archive, pinning `pyg-lib` + `numpy>=2.0` + `sdmetrics==0.18.0`, and running 3 seeds (`--seed 0/1/2`). **Fairness caveat:** `berka` (`district`), `instacart_05` (`aisle, department, product`), and `ccs` (`product`) score verbatim-copied dimension tables + real in-degrees in Table 1. |
| **Database Size Extrapolation (`Tables 8–9`: `California` & `Movie Lens`, `0.5x–10x`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Both datasets are bundled and `size_multiplier` is natively implemented (`configs/*.json:34`, `main.py:132,357`, `random_graph_sampler.py:100-103`). Requires same env pins plus specifying the undisclosed "smaller MLP" `d_layers` (paper App. E.4 omits widths; `README.md:80` suggests `[512, 1024, 512]`). *(Note: `10x` California = `20.755M` rows × 2,000 denoising steps takes ~2h on A100-40GB.)* |
| **Table 1 Baselines (`SDV`, `SingleTable`, `Denorm`, `ClavaDDPM`) from `09_rdbdiff` Repo** | **`BLACK_BOX_AVOID`** | **0 lines** of baseline training/sampling code or configs in `ketatam/rdb-diffusion` (`bc0fb67b`); standalone CLI in `gen_multi_report.py:222-230` crashes with `TypeError` (3 args passed to 4-arg function). Reproduce baselines from their own upstream repos (`12_clavaddpm`, `16_sdv`). |
| **Table 2 `Sequential` Autoregressive Ablation (`Berka`, `Instacart 05`, `RelBench-F1`)** | **`BLACK_BOX_AVOID`** | **0 lines of code** anywhere in repository; exact table ordering and autoregressive conditioning implementation are also omitted from paper. |
| **Table 4 Privacy Sanity Check (Mean L1 DCR + Holdout Split on `California`, `Berka`, `Instacart 05`)** | **`BLACK_BOX_AVOID`** | **0 lines of DCR evaluation code**, **0 holdout split scripts**, and **0 `test/` holdout datasets** in repository; split ratios, seeds, split keys, and L1 feature normalization are all omitted from paper. |
| **Table 5 Missing Value Imputation (RePaint Inpainting on `California` Holdout)** | **`BLACK_BOX_AVOID`** | **0 lines of RePaint / conditional inpainting code** in `sampler.py` or anywhere in repository; `data/california/test/` holdout set is not shipped; split ratio, seed, and RePaint jump/resampling params (`U, r`) are omitted from paper. |
| **Table 7 Higher-Order Graph Structural Metrics (`Correlations`, `1-Hop`, `2-Hop` Indegree Correlations)** | **`BLACK_BOX_AVOID`** | **0 lines of higher-order graph evaluation code** anywhere in repository (`gen_multi_report.py` computes only standard SDMetrics Cardinality/Shapes/Trends). |
| **RDBDiff / GRDM Reused as Clean Relational Baseline on Paper 4 Shared Pipelines `P02` (`Rossmann`, `Airbnb`, `Berka` `ENTITY_HOLDOUT`) & `P03` (`PTB-XL`, `Walmart`, 2-table wrapped `CMAPSS`/`Citi Bike`)** | **`ALMOST_SURELY_REPRODUCIBLE`** | Core `main.py` + `rdbdiff/` codebase is clean, modular, MIT-licensed (`pyproject.toml:40`), passes `ast.parse` (0 errors), and natively ingests any `(csv, *_domain.json, dataset_meta.json)` schema. Requires documented wrapper & env fixes: (1) pin Linux CUDA `torch==2.5.1` + matching `pyg-lib` + `numpy>=2.0` + `relbench[full]`; (2) `protocol/prepare.py` adapter exporting train-only zero-NaN, contiguous `0..C-1` encoded CSVs + relative numeric timestamps; (3) enforce `dimension_tables = []` and `--fixed_structure=False` to prevent entity/cardinality leakage; (4) set `size_multiplier` / `root_table_to_size` to match `P02` test entity counts; (5) disable `np.unique` FK deduplication (`random_graph_sampler.py:219`) if any multi-parent child table permits duplicate FK pairs. |
