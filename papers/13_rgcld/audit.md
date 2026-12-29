# Audit: RGCLD (`13_rgcld`)

- **Paper ID:** `13_rgcld`
- **Category:** Category B — Sequential & Multi-Relational Mixed-Type Tabular Generators (#13 in Master Roster)
- **Audit Status:** **Stage 1 Complete — Partial Extraction Due to OpenReview PDF HTTP 403 Gate** (Strict Paper-First, Repo-Second & Access-Honesty rules enforced: no GitHub access, no repository cloning, no `curl`, and no bypass of OpenReview's HTTP 403 PDF gate attempted).
- **Local Sources Read:**
  1. **Primary Metadata Source:** `/Users/alfa/.gemini/antigravity/brain/ad917800-e1ea-4d24-a7ef-d4b11008c8d1/scratch/catB_papers/13_rgcld/openreview_meta.json` (verbatim OpenReview API v2 metadata for forum `MNLR2NYN2Z`, version 2, `CC BY 4.0`).
  2. **Secondary Cross-Reference A (Same Author):** **RelDiff** (`arXiv:2506.00710v1`, first author Valter Hudovernik) — local `tex_src/main.tex`, `tex_src/appendix.tex`, `tex_src/bibliography.bib`, `tex_src/tables/*`.
  3. **Secondary Cross-Reference B (Third-Party Benchmark):** **Seq2Synth** (`arXiv:2607.15606v3`, Kwon et al., CIKM 2026 extended version) — local `tex_src/extended_version.tex`, `tex_src/main_table.tex`, `tex_src/appendix_online.tex`, `tex_src/all_submetric_tables.tex`, `tex_src/dicussion.tex`, `tex_src/references.bib`.

> **CRITICAL EPISTEMIC & ACCESS-HONESTY DISCLOSURE (ZERO FABRICATION RULE)**
>
> The OpenReview workshop PDF endpoint (`https://openreview.net/pdf?id=MNLR2NYN2Z`, metadata path `/pdf/2a3e444cdb85fd912e302b0b18032362846f7fd4.pdf`) returned **HTTP 403** to non-browser HTTP clients. Because bypassing access controls is strictly prohibited, **the workshop PDF full text, equations, tables, figures, and appendices were NOT read in Stage 1**. Every item below is explicitly tagged with its exact epistemic provenance:
> - **`[PRIMARY: OpenReview API v2]`** — Verbatim from `openreview_meta.json`.
> - **`[SECONDARY: RelDiff 2506.00710v1]`** — Same-author description by Valter Hudovernik in his subsequent 2025 preprint.
> - **`[SECONDARY: Seq2Synth 2607.15606v3]`** — Third-party benchmark evaluation of RGCLD under Seq2Synth's protocol (NOT RGCLD's own workshop experiments).
> - **`[UNAVAILABLE: PDF HTTP 403]`** — Requires manual browser download of the `CC BY 4.0` workshop PDF from `https://openreview.net/forum?id=MNLR2NYN2Z`.

---

## Stage 1: Paper-Only Extraction

### 1.1 Exact Citation & Provenance

- **Title `[PRIMARY: OpenReview API v2]`:** *Relational Data Generation with Graph Neural Networks and Latent Diffusion Models*
- **Acronym `[SECONDARY: RelDiff 2506.00710v1; Seq2Synth 2607.15606v3]`:** **RGCLD** *(note: the acronym "RGCLD" does not appear verbatim in `openreview_meta.json`'s title, TLDR, or abstract; it is introduced/used by Valter Hudovernik himself in RelDiff `main.tex:130`, `appendix.tex:14, 40, 230`, `bibliography.bib:195` and adopted in Seq2Synth `extended_version.tex:296`)*
- **Author `[PRIMARY: OpenReview API v2]`:** Valter Hudovernik (single author; OpenReview author ID: `~Valter_Hudovernik1`)
- **Author Affiliation `[SECONDARY: RelDiff 2506.00710v1]`:** University of Ljubljana (`main.tex:83`; affiliation field is absent from `openreview_meta.json`)
- **Venue / Year `[PRIMARY: OpenReview API v2]`:**
  - Display venue: `TRL @ NeurIPS 2024 Poster`
  - BibTeX `booktitle`: `NeurIPS 2024 Third Table Representation Learning Workshop`
  - OpenReview `venueid` / `domain`: `NeurIPS.cc/2024/Workshop/TRL`
  - Year: `2024`
  - Submission number: `81`
- **OpenReview Identifiers & URLs `[PRIMARY: OpenReview API v2]`:**
  - Forum / Note ID: `MNLR2NYN2Z` (API note `version`: `2`)
  - Forum URL: `https://openreview.net/forum?id=MNLR2NYN2Z`
  - Paperhash: `hudovernik|relational_data_generation_with_graph_neural_networks_and_latent_diffusion_models`
  - Metadata PDF path: `/pdf/2a3e444cdb85fd912e302b0b18032362846f7fd4.pdf`
  - Canonical PDF URL: `https://openreview.net/pdf?id=MNLR2NYN2Z` — **HTTP 403 to non-browser HTTP clients (`[UNAVAILABLE: PDF HTTP 403]`)**
- **License `[PRIMARY: OpenReview API v2]`:** `CC BY 4.0`
- **OpenReview Timestamps (UTC, exact conversion from epoch ms) `[PRIMARY: OpenReview API v2]`:**
  - Created (`cdate` / `tcdate`): `1726918209871` $\to$ `2024-09-21T11:30:09Z`
  - Published / Opened (`pdate` / `odate`): `1728573357001` $\to$ `2024-10-10T15:15:57Z`
  - Last Modified (`mdate` / `tmdate`): `1731660709653` $\to$ `2024-11-15T08:51:49Z`
  - Invitations recorded: `Submission`, `Post_Submission`, `Edit`, `Submission81/-/Revision`
- **Keywords (verbatim) `[PRIMARY: OpenReview API v2]`:** `relational data`, `synthetic data`, `heterogeneous graphs`, `relational deep learning`, `tabular data`
- **Exact BibTeX:** Saved verbatim (with provenance `note`) in [`citation.bib`](citation.bib) under key `hudovernik2024relational`.
- **Official Code Repository URL:** `[UNAVAILABLE: PDF HTTP 403]` — No code or GitHub URL appears in `openreview_meta.json`, RelDiff's citations, or Seq2Synth's text (Seq2Synth `appendix_online.tex:132` states only that baselines used *"default hyperparameters and configurations from their official repositories or the SyntheRela benchmark"*). Locating and verifying the official repository is deferred strictly to Stage 2.

#### Verbatim Primary Metadata Text (`openreview_meta.json`)

- **TLDR:**
  > *"This paper presents a novel method for synthetic relational data generation by leveraging Graph Neural Networks (GNNs) and achieves state-of-the-art performance in terms of multi-table fidelity."*
- **Abstract:**
  > *"Relational data synthesis is a complex task that requires effective modeling of mixed data types spread across multiple tables connected by foreign key constraints. Most of the research in tabular data synthesis has focused on single tables, which has resulted in current approaches failing to successfully model the relational aspects of the data. Most of the methods do not explicitly model the topological structure of the data and struggle to capture the dependence between columns in different tables. To address these challenges, we introduce a novel approach that uses a graph representation of the relational data induced by foreign key constraints. This representation leverages the expressive power of graph neural networks (GNNs) to capture the structure of the data. Our proposed method uses GNN embeddings to condition a tabular latent score-based diffusion model. This combination allows the model to capture relationships between tables while preserving the structural and statistical properties of the data. We demonstrate the effectiveness of our approach on six benchmark datasets in terms of multi-table fidelity and utility metrics."*

---

### 1.2 Model & Paradigm Summary

Because the workshop PDF could not be read (`HTTP 403`), every architectural field required by `AGENT_INSTRUCTIONS.md` is audited below with strict separation between primary metadata facts, same-author secondary descriptions, third-party observations, and unavailable PDF details.

| Dimension | Extracted Specification | Epistemic Provenance |
| :--- | :--- | :--- |
| **Problem & Data Domain** | Synthetic **multi-table relational tabular data** with mixed data types connected by foreign-key (FK) constraints; represented as a **heterogeneous graph** induced by FK links (`relational deep learning`). | `[PRIMARY: OpenReview API v2]` (abstract & keywords) |
| **Transported Object** | Continuous **latent tabular representations** of individual table rows in a **tabular latent score-based diffusion model** (conditional single-table generation in latent space). Exact latent autoencoder architecture (e.g., VAE tokenizer/dimensions) is **not stated** in `openreview_meta.json`. | `[PRIMARY: OpenReview API v2]` + `[SECONDARY: RelDiff 2506.00710v1, app.tex:14]`; exact codec details `[UNAVAILABLE: PDF HTTP 403]` |
| **Mixed-Type Handling** | Abstract confirms mixed data types across multiple tables. RelDiff (`appendix.tex:230`) notes that RGCLD (like SDV) introduces a **binary missingness indicator variable** per attribute, modeled as a separate categorical variable to recover missingness patterns post-sampling. Exact numerical scaling / categorical encoding / datetime handling are unavailable without the PDF. | `[PRIMARY: OpenReview API v2]` + `[SECONDARY: RelDiff 2506.00710v1, app.tex:230]`; exact transforms `[UNAVAILABLE: PDF HTTP 403]` |
| **Relational Conditioning & Generation Order** | GNN embeddings computed over the FK-induced heterogeneous graph condition the tabular latent score-based diffusion model. RelDiff (`main.tex:130`, `appendix.tex:14, 40`) clarifies that RGCLD operates as **sequential conditional tabular generation** across tables following a **pre-specified table ordering** (errors may propagate down the hierarchy), rather than simultaneous joint diffusion over all tables. | `[PRIMARY: OpenReview API v2]` + `[SECONDARY: RelDiff 2506.00710v1, main.tex:130, app.tex:14, 40]` |
| **Structure / FK Graph Modeling** | RelDiff (`appendix.tex:40`, `tab:related-work`) explicitly classifies RGCLD's structure modeling as **`retains original structure`** (alongside GraphVAE; attribute modeling: `conditional tabular`; SDG class: `neural`), i.e., conditioning on the original FK graph rather than sampling a new random graph. *(Flagged for Stage 2: reconcile with non-1.000 `Sequence Length Similarity` observed in Seq2Synth `tab:submetric-struct`.)* | `[SECONDARY: RelDiff 2506.00710v1, app.tex:40]`; exact sampling-time FK handling `[UNAVAILABLE: PDF HTTP 403]` |
| **Backbone Architecture** | Heterogeneous GNN encoder + tabular latent score-based diffusion denoiser (plus latent encoder/decoder). Exact GNN layer type (e.g., HeteroGraphSAGE / GAT / RGCN), GNN depth $k$, denoiser network (MLP/ResNet/Transformer), embedding dimensions, and conditioning injection mechanism are unavailable without the PDF. | `[PRIMARY: OpenReview API v2]` (high-level); architectural specifics `[UNAVAILABLE: PDF HTTP 403]` |
| **Training Objective** | Score-based diffusion objective in tabular latent space (`"tabular latent score-based diffusion model"`). Exact loss formula, noise schedule (VP/VE/EDM), VAE regularization weight, and joint vs. two-stage GNN/diffusion training protocol are unavailable without the PDF. | `[PRIMARY: OpenReview API v2]` (high-level); exact objective `[UNAVAILABLE: PDF HTTP 403]` |
| **Temporal / Sequence Modeling Contract** | No explicit autoregressive or chronological constraint claimed in primary abstract or RelDiff. Seq2Synth (`extended_version.tex:994, 1029–1038`) groups RGCLD with joint/relational generators that emit timestamps as ordinary attributes, yielding near-random raw chronological ordering on Rossmann (`TemporalOrderConsistency = 0.507`, `TimestampUniqueness = 0.619`, `RegularityConsistency = 0.392`). | `[SECONDARY: Seq2Synth 2607.15606v3]`; workshop treatment of datetime columns `[UNAVAILABLE: PDF HTTP 403]` |
| **Length / Extrapolation Contract** | No explicit sequence-length or variable-horizon extrapolation contract stated; conditioned on relational FK graph (Retains original structure per RelDiff). Not run on single-table datasets (`Citi Bike`, `CMAPSS`) in Seq2Synth (`appendix_online.tex:916–931`). | `[SECONDARY: RelDiff 2506.00710v1 & Seq2Synth 2607.15606v3]`; workshop contract `[UNAVAILABLE: PDF HTTP 403]` |
| **Parameter Count & NFE** | Unknown. | `[UNAVAILABLE: PDF HTTP 403]` |

---

### 1.3 Complete Inventory of Tables & Figures

#### 1.3.1 Primary Workshop Paper Tables & Figures (`MNLR2NYN2Z`)
- **Primary Workshop Tables Extracted:** **`0`** — All tables inside the NeurIPS 2024 TRL Workshop PDF are **`[UNAVAILABLE: PDF HTTP 403]`**. Documented cleanly in:
  - [`tables_paper/README.md`](tables_paper/README.md)
  - [`tables_paper/table_availability_note.csv`](tables_paper/table_availability_note.csv)
- **Primary Workshop Figures Extracted:** **`0`** — All figures inside the workshop PDF are **`[UNAVAILABLE: PDF HTTP 403]`**. Documented cleanly in:
  - [`figures_paper.md`](figures_paper.md)

#### 1.3.2 Secondary Cross-Referenced Empirical Results (Strictly Non-Primary)

1. **RelDiff (`arXiv:2506.00710v1`, same author Valter Hudovernik):**
   - **Empirical tables containing RGCLD: `0`.** Although Hudovernik discusses and classifies RGCLD in Related Work (`main.tex:130`) and Appendix A (`appendix.tex:14, 40`, `tab:related-work`), RelDiff does **not** include RGCLD as a baseline in its SyntheRela multi-table (`tab:syntherela-multi`), SyntheRela single-table (`tab:single-table`), ClavaDDPM (`tab:eval-clava`), or RDL-utility (`tab:rdl_utility`) empirical tables.

2. **Seq2Synth (`arXiv:2607.15606v3`, Kwon et al., CIKM 2026 extended version):**
   - Evaluates RGCLD under Seq2Synth's temporal-fidelity, privacy, detectability, and utility benchmark across **11 multi-table datasets** (7 core + 4 complex schemas; excluded from the 2 single-table datasets `Citi Bike` and `CMAPSS`). Full verbatim multi-model CSVs are already stored in [`../01_seq2synth/tables_paper/`](../01_seq2synth/tables_paper/). Key verified RGCLD values from Seq2Synth's active LaTeX tables are summarized below strictly as **third-party secondary cross-references** (higher is better on $[0,1]$ except `TT-W` and `MLD-TS` where lower is better):

   - **Dimension-Level Fidelity (`tab:per-dataset` in `main_table.tex:459–519` & `tab:complex_data_results` / `tab:per-dataset-all` in `appendix_online.tex:558–595, 817–913`):**

     | Dataset (Seq2Synth Split/Schema) | SD ($\uparrow$) | TS ($\uparrow$) | CS ($\uparrow$) | LG ($\uparrow$) | ST ($\uparrow$) | Seq2Synth Relative Standing |
     | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
     | **Rossmann** *(Core, Linear)* | `0.821` | `0.598` | `0.897` | `0.902` | `1.000` | Mid-pack (tied best on saturated ST) |
     | **Berka** *(Core, Linear)* | `0.922` | `0.731` | `0.671` | `0.885` | `0.993` | Mid-to-upper pack (3rd on TS/CS/LG/ST) |
     | **Fannie Mae** *(Core, Linear)* | **`0.906`** | `0.503` | `0.876` | `0.858` | `0.990` | **1st SD**; 2nd CS, LG, ST |
     | **Walmart** *(Core, Multi-Child)* | **`0.950`** | `0.600` | `0.891` | `0.872` | `0.882` | **1st SD**; 2nd CS, LG, ST |
     | **Airbnb** *(Core, Linear)* | `0.925` | `0.843` | `--` | `0.969` | `0.981` | Tied 2nd LG; 3rd TS |
     | **PTB-XL** *(Core, Linear)* | `0.692` | `0.534` | `--` | `0.906` | `1.000` | Weak SD/TS; tied best ST |
     | **Freddie Mac** *(Core, Linear)* | `0.975` | `0.736` | `0.930` | `0.875` | `0.993` | 2nd SD, CS, LG |
     | **Coupon** *(Complex, M-C&P)* | `0.863` | `0.606` | `0.737` | `0.674` | `0.949` | Weakest TS among 6 models |
     | **Google Cluster** *(Complex, M-Child)* | `0.706` | **`0.650`** | `--` | **`0.516`** | `0.986` | **1st TS & LG** among 6 models |
     | **H&M** *(Complex, M-Parent)* | `0.871` | `0.704` | **`0.874`** | **`0.876`** | `0.640` | **1st CS & LG**; 2nd TS |
     | **Home Credit** *(Complex, M-Child)* | `0.860` | **`0.719`** | `--` | **`0.937`** | `0.994` | **1st TS & LG**; 2nd SD |
     | **Citi Bike / CMAPSS** *(Single-Table)* | `--` | `--` | `--` | `--` | `--` | Not evaluated (single-table schemas) |

   - **Rossmann Sub-Metric & Privacy Deep-Dives (`extended_version.tex:994, 1135, 1489`, `all_submetric_tables.tex:400`, `appendix_online.tex:1810`):**
     - *Timestamp (raw):* `Order = 0.507`, `Unique = 0.619`, `Duration = 0.435`, `Regularity = 0.392`, `Grid = 0.636`.
     - *Cross-Sectional (sparse):* `CS-KSComp = 0.940`, `CS-TVComp = 0.892`, `CS-StatSim = 0.765`, `CS-CatCov = 0.935`, `CS-ContSim = 0.806`.
     - *Longitudinal (interp-fill):* `FirstDiff = 0.960`, `TransMat = 0.947`, `AutoCorr = 0.924`, `1 - TTW = 0.899` (raw `TT-W = 0.096` on Rossmann, `0.200` on Walmart, `0.016` on PTB-XL).
     - *Privacy (higher = safer):* `DCR = 8.06`, `NNDR = 0.707`, `CS-DCR = 54.72`, `CS-NNDR = 0.697`, `NGP(1) = 0.014`, `NGP(3) = 0.907`.
   - **Walmart Structural Sub-Metrics (`all_submetric_tables.tex:561`):** `SeqLenSim = 0.967`, `TempCardSim = 0.729` (best), `DynKHop = 0.950` (2nd best).
   - **Downstream Utility & Detectability (`appendix_online.tex:1313–1325, 1365–1393, 1431–1480`):**
     - *`MLE-TS` AUC ($\uparrow$):* Best synthetic model on **Freddie Mac** (`0.664`), **Coupon** (`0.645`), **Home Credit** (`0.573`); tied-perfect `1.000` on **Airbnb**; `0.778` Rossmann, `0.550` Berka, `0.654` Fannie Mae, `0.792` Walmart, `0.524` PTB-XL, `0.790` Google Cluster, `0.577` H&M.
     - *`MLE-Temporal` (chronological split, $\uparrow$):* **1st on Walmart** ($R^2 = \mathbf{0.516}$) and **1st on Freddie Mac** ($\mathrm{AUC} = \mathbf{0.869}$); Rossmann $R^2 = 0.571$ (3rd), Fannie Mae $\mathrm{AUC} = 0.890$ (3rd).
     - *`MLD-TS` detection accuracy ($\downarrow$, ideal `0.500`):* Lowest detectability among synthetic models on Airbnb merged (`0.879`), Freddie Mac (`0.966`/`0.966`), Google Cluster (`0.798`/`0.802`), H&M child (`0.712`; merged `0.902`), Home Credit (`0.691`/`0.732`), Walmart (`0.970`/`0.970`); Rossmann `0.984`/`0.986`, Berka `0.738`/`0.741`, Coupon `0.812`/`0.808`, Fannie Mae `1.000`/`1.000`, PTB-XL `0.988`/`0.994`.

---

### 1.4 Claimed Experimental Pipeline (Paper Text vs. Secondary Evidence)

#### 1.4.1 Datasets & Raw Sources
- **Primary Metadata Claim `[PRIMARY: OpenReview API v2]`:** Abstract states: *"We demonstrate the effectiveness of our approach on **six benchmark datasets** in terms of multi-table fidelity and utility metrics."*
- **Exact Dataset Identities, Versions, Row/Column Counts & Raw Sources:** **`[UNAVAILABLE: PDF HTTP 403]`**. (Although Valter Hudovernik co-authored SyntheRela and RelDiff, we strictly do **not** guess which six datasets appeared in the NeurIPS 2024 TRL Workshop PDF without reading the PDF.)

#### 1.4.2 Data Preprocessing & Post-Processing
- **Primary Workshop Paper Preprocessing:** **`[UNAVAILABLE: PDF HTTP 403]`**.
- **Same-Author Secondary Note `[SECONDARY: RelDiff 2506.00710v1, app.tex:230]`:** RelDiff states that on SyntheRela it adopts a missing-value scheme *"similar to [SDV, RGCLD]"*, adding an explicit **binary indicator variable per attribute** (modeled as a separate categorical variable) so the original missingness pattern can be reconstructed after sampling.
- **Third-Party Benchmark Note `[SECONDARY: Seq2Synth 2607.15606v3, app_online.tex:132–135]`:** When Seq2Synth ran RGCLD, Seq2Synth applied its own uniform baseline preprocessing (numerical mean-imputation rounded for integers, categorical `'?'` placeholder, globally integerized hash IDs, trajectory-level subsampling on large datasets) plus its 5-stage deterministic temporal post-processing pipeline for non-timestamp metrics. This reflects Seq2Synth's harness rather than RGCLD's original workshop preprocessing.

#### 1.4.3 Split Topology & Explicit Motivation
- **Provisional Classification:** `RELATIONAL_RDB` *(inferred provisionally from `[PRIMARY: OpenReview API v2]` multi-table FK-constrained synthesis + utility evaluation, and `[SECONDARY: RelDiff 2506.00710v1]` relational-database setting; exact train/test split construction inside the workshop paper is **`[UNAVAILABLE: PDF HTTP 403]`**)*.
- **Authors' Exact Split Motivation (Workshop Paper):** **`[UNAVAILABLE: PDF HTTP 403]`** — Cannot be extracted verbatim until the workshop PDF is obtained. (Note: when evaluated externally inside Seq2Synth, RGCLD is evaluated under Seq2Synth's dataset-specific splits: `ENTITY_HOLDOUT` TabDiT test splits on Rossmann/Airbnb/Berka, fixed reference cohorts on Walmart/PTB-XL/Fannie Mae/Freddie Mac/Coupon/Google Cluster/H&M/Home Credit, and chronological splits for `MLE-Temporal`.)

#### 1.4.4 Evaluation Protocol (Workshop Paper)
- **Primary Metadata Claim `[PRIMARY: OpenReview API v2]`:** Abstract claims evaluation on **"multi-table fidelity and utility metrics"**; TLDR claims *"state-of-the-art performance in terms of multi-table fidelity."*
- **Exact Metric Formulas, Baselines, Discriminators, Seed Counts & Replicates:** **`[UNAVAILABLE: PDF HTTP 403]`**.

#### 1.4.5 Open Verification Checklist Deferred to Stage 2 (and Manual PDF Retrieval)
1. **Manual PDF Retrieval:** Obtain `https://openreview.net/pdf?id=MNLR2NYN2Z` (`CC BY 4.0`) via browser to backfill Sections 1.2–1.4, extract verbatim workshop tables into `tables_paper/table_*.csv`, and inspect all workshop figures.
2. **Official Repository & SyntheRela Integration:** Locate RGCLD's official code repository (and/or its implementation inside `ValterH/SyntheRela` or `KiwanKwon/Seq2Synth`) in Stage 2; record exact repo URL, branch, commit SHA, and license.
3. **Structure-Retention Discrepancy Check:** Reconcile RelDiff's classification of RGCLD as **`retains original structure`** (`appendix.tex:40`) against Seq2Synth's `tab:submetric-struct`, where RGCLD achieves `Sequence Length Similarity < 1.000` on 8 of 11 datasets (e.g., `0.967` on Walmart, `0.981` on Airbnb, `0.993` on Berka, `0.640` on H&M) while RelDiff achieves `1.000` on 6 of those 8 datasets — verify in Stage 2 whether RGCLD's codebase retains the FK graph verbatim or models parent–child cardinalities / drops rows during sampling or post-processing.
4. **Exact Latent Diffusion & GNN Stack:** Verify in Stage 2 whether RGCLD builds on TabSyn's VAE + EDM latent score-based diffusion model, what GNN architecture (e.g., HeteroGraphSAGE) and table ordering it uses, what NFE/hyperparameters it defaults to, and whether it supports single-table schemas or strictly requires $\ge 2$ FK-linked tables.

---

## Stage 2: Official Repository Forensic Audit

> **Stage 2 Completion Status:** Official repository audited forensically from a read-only local clone without altering Stage 1 (which remains sealed above).

### 2.1 Repository Provenance, License & Source Tree
- **Official GitHub URL:** `https://github.com/ValterH/relational-graph-conditioned-diffusion`
- **Branch:** `main` (`origin/main`)
- **Exact Commit SHA (`git rev-parse HEAD`):** `7d1c93b1ce548f4a669e668e3cba1c91168de89e` (HEAD commit message: `"update preprocessing and structure sampling"`, grafted single-commit clone)
- **License:** **MIT License** (`LICENSE:1–21`, `Copyright (c) 2024 Valter Hudovernik`)
- **Packaging (`pyproject.toml:1–26`):** Package name `relgdiff`, version `0.0.1`, `requires-python = ">=3.10"`, setuptools discovery under `src/`, **`dependencies = []`** (line 19 — all dependencies are declared only in `requirements.txt`).
- **Documentation & Visual Diagram (`README.md:1–51`, `images/pipeline.png`):**
  - `README.md:6` explicitly positions RGCLD on the **SyntheRela** benchmark (`https://github.com/martinjurkovic/syntherela`) and documents the 3-step CLI pipeline (`preprocess_data.py` $\to$ `train.py` $\to$ `sample.py`, lines 28–39).
  - Visual inspection of `images/pipeline.png` confirms the exact 2-track architecture: (1) bottom row converts multi-table relational records with FKs into a heterogeneous graph, trains a GNN via tree message passing, and produces updated node embeddings $h$; (2) top-right row encodes each table through a `TABULAR TRANSFORMER ENCODER` into latent $\mathcal{Z}$, trains a conditional score-based diffusion denoiser $\epsilon_\theta(\mathcal{Z}_t, t, h)$ in latent space, and reconstructs tables via a `TABULAR TRANSFORMER DECODER`.
- **Complete Repository Layout & Read-Only Syntax Verification (`29` `.py` files, `0` `ast.parse` syntax errors):**
  - `src/relgdiff/data/` (4 files): `sample_structures.py` (87 L), `tables_to_heterodata.py` (224 L), `update_graph.py` (28 L), `utils.py` (185 L)
  - `src/relgdiff/embedding_generation/` (2 files): `embeddings.py` (352 L), `hetero_gnns.py` (171 L)
  - `src/relgdiff/generation/` (15 files): `autoencoder.py` (263 L), `diffusion.py` (247 L), `utils_train.py` (189 L), `vae/model.py` (390 L), `tabsyn/{diffusion_utils.py,latent_utils.py,layers.py,model.py,tabular_unet.py}`, `tabsyn_utils/{__init__.py,data.py,deep.py,env.py,metrics.py,util.py}`
  - `src/scripts/` (8 files): `preprocess_data.py` (290 L), `train.py` (219 L), `sample.py` (255 L), `train_baseline.py` (146 L), `sample_baseline.py` (164 L), `benchmark.py` (63 L), `evaluate_utility.py` (657 L), `privacy_check.py` (167 L)

---

### 2.2 Data Acquisition, Preprocessing, Split Construction & Graph Structure Handling

#### Data Acquisition & Exact 6 Workshop Datasets Revealed in Code
- **No automated data downloader exists.** `README.md:26` directs users to manually download the SyntheRela datasets from a Google Drive folder (`https://drive.google.com/drive/u/2/folders/1L9KarR20JqzU0p8b3G_KU--h2b8sz6ky`, note multi-account `/u/2/` URL) and place them at `data/original/<dataset_name>/metadata.json` + CSVs.
- All scripts load tables via `syntherela.metadata.Metadata().load_from_json(...)`, `syntherela.data.load_tables(...)`, and `syntherela.data.remove_sdv_columns(...)` (`preprocess_data.py:270–274`, `train.py:46–50`, `sample.py:44–46`).
- **`src/relgdiff/data/utils.py:171–185` (`get_positional_encoding`) reveals all 6 workshop datasets verbatim:**
  1. `rossmann_subsampled` (temporal pos-enc column: `{"historical": "Date"}`)
  2. `Biodegradability_v1` (`None`)
  3. `walmart_subsampled` (temporal pos-enc columns: `{"features": "Date", "depts": "Date"}`)
  4. `CORA_v1` (`None`)
  5. `imdb_MovieLens_v1` (`None`)
  6. `airbnb-simplified_subsampled` (temporal pos-enc column: `{"users": "date_account_created"}`)
  - **Hardcoding trap (`utils.py:185`):** Enabling `--positional-enc` on any dataset outside these 6 (e.g., `berka`, `fannie_mae`, `ptbxl`) immediately raises `ValueError(f"Unknown dataset {dataset_name}")`.

#### Preprocessing, Encoding & Scaler Fit Scope
1. **Categorical & boolean missingness (`preprocess_data.py:96–106`):** Replaces NaNs with `"?"` via `data[col].cat.add_categories("?")` (assumes `load_tables` already returns pandas `Categorical` dtype; contrast `tables_to_heterodata.py:29` which casts `.astype("category")` first).
2. **Datetime decomposition (`preprocess_data.py:109–111`, `utils.py:20–42`):** Splits every datetime column into **independent unordered numerical columns** `_Year`, `_Month`, `_Day` (plus `_Hour`, `_Minute`, `_Second` if `dt.hour.sum() > 0` or `"%H"` in `date_format`), filling original nulls with `0`. During sampling (`sample.py:148–162`), predicted floats are rounded (`round(0)`) and parsed via `pd.to_datetime(..., errors="coerce")` — silently turning out-of-range calendar tuples (e.g., Feb 30 or month 0) into `NaT`.
3. **Numerical missingness & binary indicator flags (`preprocess_data.py:113–117, 259, 276–280`):** Only when CLI flag `--factor-missing` is passed (default `False` in CLI at `preprocess_data.py:259`, `train.py:165`, `sample.py:203`, contradicting function defaults `factor_missing=True` at `preprocess_data.py:90`, `train.py:29`, `sample.py:26`), adds a binary categorical column `{col}_missing` (`0`/`1`) and fills numerical NaNs with `0`.
   - **Path-mismatch bug on NaN-free datasets (`preprocess_data.py:276–280`):** `factor_missing = factor_missing and has_nan` silently resets `factor_missing` to `False` when no NaNs exist, saving outputs to `data/processed/<ds>/<table>/`. Neither `train.py:68` nor `sample.py:73` checks `has_nan`, so passing `--factor-missing` to `train.py`/`sample.py` on a NaN-free dataset looks for `<table>_factor/` and crashes with `FileNotFoundError`.
   - **Error-string typo (`preprocess_data.py:171–173`):** `col_meta['computer_representatin']` raises `KeyError` on unknown numerical dtypes.
4. **Dummy-modality workaround (`utils_train.py:9–33, 157–165`):** Because TabSyn's VAE requires both numerical and categorical inputs, single-modality tables receive a synthetic dummy numerical or discretized categorical column (omitted from final output because `recover_data` iterates over `num_col_idx + cat_col_idx` saved in `info.json`).
5. **Internal 90/10 split vs. 100% Full-Database Training Scope (CRITICAL):**
   - `preprocess_data.py:48–83, 138–143` splits **each table independently** at random 90% train / 10% test (`seed=1234`, incremented up to 100 retries until `train_df` covers all categories; on retry exhaustion, returns `train_df = test_df = data_df` with `idx = np.zeros(0)` at line 81).
   - **VAE & TabSyn scalers (`utils_train.py:53–101`, `tabsyn_utils/data.py:215–254, 304–324`):** `QuantileTransformer(output_distribution="normal", n_quantiles=max(min(N_train//30, 1000), 10))` (default `--normalization quantile`) and `OrdinalEncoder` are fitted on the **90% `X_train` split only**.
   - **Full-database reassembly before GNN & diffusion (`autoencoder.py:244–261`):** After VAE training, `train_vae` encodes **both `train_z` (90%) and `test_z` (10%)**, stacks them (`np.vstack([train_z, test_z])`), unshuffles them via `z[idx.argsort()]`, and writes **100% of rows** to `ckpt/.../vae/<run>/latents.npy`.
   - **GNN & Diffusion train on 100% of the input database:**
     - `tables_to_heterodata.py:163–168` standardizes GNN node inputs (`mean`, `std`) across **100% of rows** of each table.
     - `embeddings.py:109–118, 174–192` draws an independent random 90/10 node mask (`torch.randperm(n)`) for GNN early stopping while performing **full-graph transductive message passing** over 100% of nodes/edges, then fits the GNN embedding `StandardScaler` on **100% of nodes** (`embeddings.py:187`).
     - `latent_utils.py:17–29` and `diffusion.py:69–76` load all 100% of rows from `latents.npy` + `cond_train_z.npy`, compute the latent mean on 100% of rows, and train EDM diffusion on 100% of rows.

#### Structure Modeling & Sampling (`sample_structures.py:17–87` — Resolves Stage 1 Anomaly!)
- Controlled by `--use-original-structure` (`sample.py:215, 231` $\to$ `fix_structure`):
  1. **`fix_structure=True` (`--use-original-structure`, `sample_structures.py:51–52`):** Returns the **exact real foreign-key graph verbatim** (exact node counts, exact parent–child cardinalities, exact edge topology).
  2. **`fix_structure=False` (DEFAULT in `sample.py:215`!):** Extracts weakly connected components (`sp.csgraph.connected_components`, `sample_structures.py:17–37`) from the real FK graph:
     - **Network fallback (`sample_structures.py:55–61`):** If the largest connected component exceeds **50% of all nodes** (e.g., `CORA_v1`, `imdb_MovieLens_v1`, `H&M`), logs a warning (*"Keeping the original structure as the foreign key graph forms a network. This will be addressed in future work."*) and **returns the exact original FK graph verbatim**.
     - **Entity-subgraph bootstrap (`sample_structures.py:63–79`):** Otherwise (snowflake/linear disconnected schemas such as `Rossmann`, `Airbnb`, `Walmart`, `Biodegradability_v1`, `Berka`, `Fannie Mae`, `Freddie Mac`, `Google Cluster`, `Home Credit`, `Coupon`), resamples `num_structures = len(subgraphs)` real connected components **with replacement** via Python's `random.choices(subgraphs, k=num_structures)` (`line 67`, or `random.sample` without replacement if `num_structures < len(subgraphs)`, `line 69`), ensures the last component contains all tables (`lines 71–76`), and stitches them via PyG `DataLoader`.
- **Two critical sampling-time flaws in structure/conditioning:**
  - **Unseeded `random.choices` + Repeated-Seed Loop (`sample.py:37–39, 237–251` vs. `sample_structures.py:1, 67`):** `sample.py` seeds `torch` and `numpy` but **never** calls `random.seed(seed)` — leaving subgraph bootstrapping non-deterministic. Worse, `for i in range(1, num_samples + 1): sample(..., seed=seed, sample_idx=i)` resets `torch`/`numpy` to the **exact same `seed`** on every `sample_idx`!
  - **Ground-truth date leakage under `--positional-enc` (`tables_to_heterodata.py:193–203`, `sample_structures.py:48–50`, `sample.py:57–63`):** When `--positional-enc` is enabled, `data[key].pe = (Date - Date.min()) / 1D` is computed directly from the **real dates in `data/original/<dataset_name>`** and attached to the sampled/original graph during synthetic sampling!

---

### 2.3 Model Implementation, Hyperparameters, NFE & Compute (`src/relgdiff/`)

1. **Stage A — Per-Table TabSyn Transformer-VAE (`autoencoder.py:19–263`, `vae/model.py:11–390`):**
   - Vendored **TabSyn** (Zhang et al., ICLR 2024) architecture: `Tokenizer` (`D_TOKEN=4`, linear numerical weights + categorical `nn.Embedding` + `[CLS]` token), 2-layer pre-LN ReLU Transformer (`NUM_LAYERS=2`, `N_HEAD=1`, `FACTOR=32` $\to$ `d_hidden=128`) for `encoder_mu`, `encoder_logvar`, and `decoder`, plus `Reconstructor`.
   - Trained per non-ID-only table (`train.py:62–93`): `batch_size=4096`, `Adam(lr=1e-3, wd=0)`, `epochs=4000`, adaptive $\beta$-KL schedule (`max_beta=0.01`, `min_beta=1e-5`, multiplied by `lambd=0.7` after 10 epochs without `train_loss` improvement).
   - **Double-scheduler & zeroed-MSE bug (`autoencoder.py:174–206`):** `ReduceLROnPlateau(factor=0.95, patience=10)` is stepped **twice per epoch** — once on `train_loss = num_loss + cat_loss` (`line 175`) and a second time on `val_loss = val_mse_loss * 0 + val_ce_loss` (`lines 204–206`, zeroing out numerical MSE!), while best-model checkpointing monitors `train_loss` (`lines 183–187`) rather than validation loss.
   - Row latent vector drops `[CLS]` (`latents[:, 1:, :]`, `latent_utils.py:25–29`) giving `in_dim = (d_num + d_cat) * 4`.

2. **Stage B — Progressive-Masking Heterogeneous GNN (`embeddings.py:17–249`, `hetero_gnns.py:10–171`, `train.py:96–134`):**
   - **Table ordering (`utils.py:156–168`, `get_table_order`):** Starts with `sorted(metadata.get_root_tables())` and iteratively appends `child_table_name` whenever **any single** `parent_table_name` is already in `table_order` — **multi-parent topological ordering bug**: a child with one root parent and one depth-1 parent can be generated *before* its second parent is generated (and schemas with cycles or disconnected non-root tables loop infinitely).
   - **Progressive masking (`train.py:57, 110, 131`, `tables_to_heterodata.py:175–186`):** Starts with all tables masked (`x = torch.ones((N, 16))`), trains one `GraphConditioning` GNN per table, then unmasks that table's real features (at training) or newly generated synthetic features (`update_graph_features`, `sample.py:185`) before moving to the next table.
   - **Exact GNN backbone (`hetero_gnns.py:10–77, 110–171`, `embeddings.py:84`):**
     - `HeteroDictLinear(in_channels=-1, out_channels=128)` + optional sinusoidal `PositionalEmbedding` + 2-layer SiLU MLP on `pe` (`lines 50–74`).
     - PyG **`to_hetero(GIN(128, hidden=128, out=64, num_layers=len(tables), jk="cat"), data.metadata(), aggr="sum")`** (`hetero_gnns.py:19–40, 160–171`). Although `GAT`, `GATv2`, `EdgeCNN`, and `GraphSAGE` are implemented in `hetero_gnns.py:123–159`, `train.py` does **not** expose `--gnn-model`, so **`GIN` (`jk="cat"`, `aggr="sum"`, `out=64`) is always used**.
     - Supervised by a 3-layer LayerNorm `HeteroMLP(64 -> 256 -> latent_dim)` predicting VAE latents (`data[t].y`) via `loss = 0.75 * MSE(target_table) + 0.25 * mean_MSE(other_tables)` (`embeddings.py:32–45`), trained **full-batch** on the entire graph (`AdamW(lr=0.008, wd=1e-5)`, `OneCycleLR`, CLI `epochs_gnn=1000` vs function default `250`).
     - Conditioning vector `h` is the 64-dim GNN representation (pre-`HeteroMLP`), standardized via `StandardScaler` (`embeddings.py:177–192, 240–249`).
   - **Critical architectural consequence for sequential data:** When `--positional-enc` is disabled, every child row belonging to the same parent has identical masked input `ones(16)` and identical incident parent edge(s), so message passing produces **the exact same 64-dim conditioning vector `h` for every timestep of that parent** — proving RGCLD generates child rows **conditionally i.i.d.** given parent context, with **zero temporal/Markov coupling** across child records.

3. **Stage C — Per-Table Conditional TabSyn EDM Diffusion (`diffusion.py:21–241`, `tabsyn/model.py:105–220`, `tabsyn/diffusion_utils.py:16–187`):**
   - **Default denoiser (`--model-type mlp`, `diffusion.py:31–33`, `tabsyn/model.py:105–142`):** `MLPDiffusion(d_in, dim_t=1024, is_cond=True, d_in_cond=64)`: additive fusion `proj(x) + time_embed(PositionalEmbedding(c_noise)) + SiLU(proj_cond(z_cond))` $\to$ 4-layer SiLU MLP (`1024 -> 2048 -> 2048 -> 1024 -> d_in`), **`~10.5M` parameters per table** (regardless of column count). Optional `tabularUnet` (`encoder_dim=[64,128,256]`, `tabular_unet.py:26–100`) hardcodes `self.is_cond = True` (`line 39`), breaking unconditional `train_baseline.py --model-type unet`.
   - **Objective & training:** EDM preconditioning (`sigma_data=0.5`, `P_mean=-1.2`, `P_std=1.2`), latents shifted/scaled `(train_z - mean) / 2` (`diffusion.py:71`), `batch_size=4096`, `AdamW(lr=1e-3, wd=1e-6)`, `ReduceLROnPlateau(factor=0.9, patience=20)`, CLI `epochs_diff=10000` (function default `4000`, `early_stopping_patience=1000` on training loss).
   - **Sampling & exact NFE (`diffusion_utils.py:16–82`, `sample.py:201`):** 2nd-order Heun stochastic EDM sampler (`SIGMA_MIN=0.002`, `SIGMA_MAX=80`, `rho=7`, `S_churn=1`, `S_noise=1`, `batch_size=1000`). At CLI default `--denoising-steps 100`, 2nd-order correction executes on steps `0..98` $\Rightarrow$ **`NFE = 2 × 100 - 1 = 199`** per table (`99` NFE at function default `50`).
   - **CLI commands (`README.md:28–39`):**
     ```bash
     python src/scripts/preprocess_data.py --dataset-name DATASET_NAME [--factor-missing]
     python src/scripts/train.py --dataset-name DATASET_NAME [--factor-missing] [--positional-enc]
     python src/scripts/sample.py --dataset-name DATASET_NAME [--factor-missing] [--positional-enc] [--use-original-structure]
     ```
   - **Hardware / VRAM:** Full-graph GNN (`embeddings.py:140`) places the entire `HeteroData` onto a single GPU without neighbor minibatching. Easily fits 24 GB RTX A5000 for 13k–100k row databases (`Rossmann`, `Airbnb`, `Walmart`, `Berka`, `PTB-XL`), but risks OOM on multi-million-row graphs (`Fannie Mae`, `imdb_MovieLens_v1`). Training cost is moderate on RTX A5000 (~minutes to ~1–2 h per multi-table dataset depending on row/table count; `train.py` also supports reusing cached VAE checkpoints when `--retrain_vae` is omitted).
   - **Hardcoded CUDA crashes on CPU / macOS:** `train.py:106–120` omits `device=device` when calling `train_hetero_gnn(...)`, which defaults `device="cuda"` (`embeddings.py:92`); `diffusion.py:187` hardcodes `device="cuda:0"` inside `sample_diff(...)`; and `torch.load(...)` omits `map_location` (`autoencoder.py:226`, `embeddings.py:233`, `diffusion.py:194`, `latent_utils.py:57`).

---

### 2.4 Evaluation Code (`src/scripts/{benchmark,evaluate_utility,privacy_check}.py`)
1. **Fidelity (`benchmark.py:1–63`):** Delegates completely to external `syntherela.benchmark.Benchmark` running `SingleColumnDetection`, `SingleTableDetection`, and `AggregationDetection` (`XGBClassifier(seed=0)`, `random_state=42`, hardcoded `sample_id="sample1"`). No local Shape/Trend/k-hop or temporal metric code exists.
2. **Downstream Utility (`evaluate_utility.py:1–657`):**
   - Covers **only 3 of the 6** datasets (`rossmann`, `airbnb`, `walmart`) via `syntherela.metrics.utility.MachineLearningEfficacyMetric` across 7 regressors / 8 classifiers (100 bootstrap repetitions) + Spearman/Kendall/weighted-$\tau$ classifier-rank and XGBoost feature-importance correlations.
   - **Requires un-subsampled full parent databases** (`data/original/{rossmann,airbnb-simplified,walmart}/`, lines 39, 70, 112) in addition to `*_subsampled`:
     - `rossmann` (`lines 42–47`): chronological test month `2014-10-01` to `2014-11-01`, monthly store aggregation predicting `Customers`.
     - `walmart` (`lines 115–124`): chronological test month `2012-01-01` to `2012-02-01`, store-date mean aggregation predicting `Weekly_Sales`.
     - `airbnb` (`lines 73–91`): **unseeded** `np.random.choice(eligable_users, 2000, replace=False)` (`line 85` — `np.random.seed` is never called!) disjoint unseen users with $\le 50$ sessions, binary `country_destination != "NDF"`.
   - **Method-directory bug (`evaluate_utility.py:31, 59, 103, 290`):** Defaults `methods = ["ours", "ClavaDDPM"]`, reading `data/synthetic/<ds>/ours/<run>/sample1`, whereas `sample.py:186` writes `data/synthetic/<ds>/RGCLD/<run>/sample1`.
3. **Privacy (`privacy_check.py:1–167`):**
   - Hardcoded to `airbnb-simplified_subsampled` (`users`) and `rossmann_subsampled` (`store`) and hardcoded to directory `"ours"` (`line 22`, mismatching `sample.py:186` `"RGCLD"`).
   - **Invalid holdout DCR flaw (`privacy_check.py:61–63, 75–105`):** Splits `table_real` 50/50 into `table_train`/`table_test` and computes `(dcrs_test < dcrs_syn).mean()` — **invalid** because RGCLD trained its GNN and diffusion models on **100% of `table_real`**, so `table_test` was seen during training!

---

### 2.5 Dependencies & Build Risk (`requirements.txt`, `pyproject.toml`, AST Import Audit)
- **PyTorch Geometric risk (moderate — no compiled PyG extensions required):** `requirements.txt:19` hard-pins `torch_geometric==2.4.0`. AST import audit across all 29 `.py` files confirms **zero direct imports** of `pyg_lib`, `torch_scatter`, `torch_sparse`, or `torch_cluster` (only `HeteroData`, `DataLoader`, `to_scipy_sparse_matrix`, `to_hetero`, `HeteroDictLinear`, `GAT`, `EdgeCNN`, `GraphSAGE`, `GIN`, `MLP`), so pure-Python PyG avoids C++/CUDA extension build failures on Linux and macOS. However, `torch_geometric==2.4.0` + bare `torch.load(...)` calls break under PyTorch $\ge 2.6$ (`weights_only=True` default) and NumPy 2.x unless pinned to PyTorch `2.1–2.4` + `numpy<2` or lightly patched.
- **Missing required dependencies in `requirements.txt` & `pyproject.toml`:**
  - `torch` is **completely omitted** from both `requirements.txt` and `pyproject.toml:19`.
  - `tomli` is imported unconditionally on every run (`tabsyn_utils/__init__.py:12` $\to$ `util.py:19`) but **omitted from `requirements.txt`** (only `tomli-w` is listed at line 11).
  - `tqdm` and `matplotlib` are imported (`autoencoder.py:13`, `diffusion.py:7`, `embeddings.py:7, 253`, `privacy_check.py:3–4`) but omitted from `requirements.txt`.
- **Floating upstream dependency (`requirements.txt:3`):** `git+https://github.com/martinjurkovic/syntherela.git` has **no commit/tag pin**, exposing `Metadata`, `remove_sdv_columns`, `Benchmark`, and `MachineLearningEfficacyMetric` to upstream API drift.
- **Legacy, unused & side-effect dependencies:**
  - Legacy `zero` (`requirements.txt:12`, imported in `tabsyn_utils/deep.py:10`, `util.py:22`) is unmaintained; `tabsyn_utils/data.py:331` calls deprecated `OneHotEncoder(sparse=False)` (removed in `scikit-learn>=1.4`, inactive under default `cat_encoding=None`).
  - Seven bloated packages listed in `requirements.txt` (`transformers`, `datasets`, `peft`, `kaggle`, `xlrd`, `openpyxl`, `seaborn`) are imported by **0** files in the repo.
  - `tabsyn_utils/__init__.py:4` executes **`torch.set_num_threads(1)`** as a global import side-effect, silently throttling CPU threads.
  - Hardcoded CUDA calls (`diffusion.py:187`, `embeddings.py:92`) prevent native macOS/CPU execution without a 2-line patch.

---

## Stage 3: Paper-vs-Repo Discrepancy Log

> **OpenReview PDF Gate Note:** Because the NeurIPS 2024 TRL Workshop PDF (`MNLR2NYN2Z`) returned HTTP 403 in Stage 1, exact workshop-PDF hyperparameters, table numbers, and baseline splits remain **`[UNAVAILABLE: PDF HTTP 403]`** and cannot be verified against the repo. The table below diffs every primary metadata claim (`openreview_meta.json`), same-author secondary description (`RelDiff 2506.00710v1`), and third-party benchmark observation (`Seq2Synth 2607.15606v3`) against the audited repository (`7d1c93b1`).

| # | Category | Stage 1 (Metadata / RelDiff / Seq2Synth Claim) | Stage 2 (Repo Reality — Exact `file:line`) | Severity & Root-Cause Impact |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Structure Modeling (`retains original structure` vs. Seq2Synth `SeqLen < 1.0`)** | RelDiff (`appendix.tex:40`) classifies RGCLD as **`retains original structure`**; Seq2Synth (`tab:submetric-struct`) unexpectedly shows RGCLD `Sequence Length Similarity < 1.0` on 8/11 datasets (`0.967` Walmart, `0.981` Airbnb, `0.993` Berka). | Commit `7d1c93b` (`"update preprocessing and structure sampling"`) implements **two modes** in `sample_structures.py:40–87`: `--use-original-structure` retains the exact graph verbatim (`lines 51–52`), while the **default** (`fix_structure=False`, `sample.py:215`) bootstraps weakly connected entity components **with replacement** (`random.choices`, `line 67`) when largest CC $\le 50\%$, and falls back to the exact original graph when largest CC $> 50\%$ (`lines 56–61`). | **High (Resolves Stage 1 Anomaly)** — Explains Seq2Synth's finite-sample `<1.0` length similarity while confirming RGCLD **never generates novel graph topologies** (only copies or resamples real subgraphs). |
| **2** | **Binary Missing-Value Indicator Flags** | RelDiff (`appendix.tex:230`) cites RGCLD (with SDV) for adding binary missingness indicator variables per attribute. | Implemented in `preprocess_data.py:113–117`, but **OFF by default in CLI** (`--factor-missing` is `action="store_true"` in `preprocess_data.py:259`, `train.py:165`, `sample.py:203`, contradicting function defaults `factor_missing=True`). Moreover, `preprocess_data.py:276–280` silently flips `factor_missing=False` on NaN-free datasets, causing `FileNotFoundError` in `train.py`/`sample.py`. | **Medium** — Must explicitly pass `--factor-missing` only on NaN-containing datasets (or patch `train.py`/`sample.py` `has_nan` parity). |
| **3** | **Exact 6 Benchmark Datasets & Unverifiable Workshop Settings** | OpenReview abstract cites *"six benchmark datasets"* without naming them; exact workshop tables/hyperparams are `[UNAVAILABLE: PDF HTTP 403]`. | `utils.py:171–185` identifies all 6 datasets (`rossmann_subsampled`, `Biodegradability_v1`, `walmart_subsampled`, `CORA_v1`, `imdb_MovieLens_v1`, `airbnb-simplified_subsampled`). However, CLI vs function defaults conflict on `epochs_gnn` (`1000` vs `250`), `epochs_diff` (`10000` vs `4000`), `denoising_steps` (`100` vs `50`), `factor_missing`, and `positional_enc` (`train.py:29–37, 161–166`; `sample.py:26–33, 201–204`). | **High (Workshop Repro Blocker)** — Without the HTTP-403-gated PDF, exact published numbers and which CLI flags produced them cannot be confirmed. |
| **4** | **Internal Split vs. 100% Training & Broken Privacy Check** | Abstract claims multi-table fidelity & utility; `preprocess_data.py:137` comments `"90% Training, 10% Testing"`. | `autoencoder.py:244–261` reassembles **100% of rows** (`train_z + test_z`) into `latents.npy`; GNN (`tables_to_heterodata.py:163–168`, `embeddings.py:140, 187`) and diffusion (`diffusion.py:69–76`) train on **100% of rows**. Consequently, `privacy_check.py:61–63` (splitting `table_real` 50/50 for DCR) compares against training rows, not unseen holdout records. | **High** — `privacy_check.py` is methodologically invalid as a memorization check; external `ENTITY_HOLDOUT` is mandatory. |
| **5** | **Positional Encoding Date Leakage** | Primary abstract & RelDiff do not mention ground-truth date leakage at inference. | With `--positional-enc`, `tables_to_heterodata.py:193–203` computes `pe = (Date - Date.min()) / 1D` from **real dates in `data/original/`** and passes them to the GNN during sampling (`sample_structures.py:48–50`, `sample.py:57–63`). Also crashes (`ValueError`) on any dataset outside the 6 hardcoded names (`utils.py:185`). | **High (Leakage)** — `--positional-enc` leaks real temporal coordinates during generation and must be disabled on clean benchmarks. |
| **6** | **Multi-Parent Table Ordering Bug** | Abstract & RelDiff claim support for multi-table FK graphs under pre-specified table ordering. | `utils.py:156–168` (`get_table_order`) appends a child table as soon as **any one** parent is in `table_order` rather than waiting for **all** parents (`all(p in table_order)`), and loops infinitely on cyclic schemas. | **Medium** — Safe on linear/multi-child schemas (`Rossmann`, `Airbnb`, `Walmart`, `Berka`), buggy on multi-parent DAGs with non-root parents. |
| **7** | **Evaluation Script Bugs & Seeding Flaws** | Repo ships `benchmark.py`, `evaluate_utility.py`, `privacy_check.py`, and `--seed` / `--num-samples` CLI options. | (1) `evaluate_utility.py:290` & `privacy_check.py:22` look for method folder `"ours"` while `sample.py:186` writes `"RGCLD"`; (2) `evaluate_utility.py:85` samples 2,000 Airbnb test users **unseeded** and requires un-subsampled full DBs; (3) `sample.py:37–39` omits `random.seed(seed)` (breaking determinism of `sample_structures.py:67`) and `sample.py:237–251` reuses the **exact same `seed`** across all `sample_idx = 1..num_samples`; (4) `autoencoder.py:175, 204–206` steps LR scheduler twice/epoch with `val_mse * 0`; (5) `train.py:177–182` `--embedding-task` is dead code. | **Medium–High** — Multi-sample generation and official utility/privacy scripts fail or lose determinism without minor patches. |
| **8** | **Packaging & Device Portability** | `README.md:19–22` promises clean `pip install -r requirements.txt` & device auto-detection (`train.py:43`, `sample.py:41`). | `torch`, `tomli` (imported unconditionally at `tabsyn_utils/util.py:19`), `tqdm`, and `matplotlib` are missing from `requirements.txt`; `syntherela.git` is unpinned; `diffusion.py:187` (`device="cuda:0"`) and `train.py:106` $\to$ `embeddings.py:92` (`device="cuda"`) crash on CPU/macOS; `tabsyn_utils/__init__.py:4` forces `torch.set_num_threads(1)`. | **Medium** — Requires pinned Linux CUDA venv (or 2-line device patch for macOS/CPU). |

---

## Stage 4: Split Motivation & DISB Adaptation Decision

### 4.1 Does DISB Need RGCLD's Exact Split for a Fair Head-to-Head Comparison?
- **Answer: NO.**
- **Justification:**
  1. RGCLD's internal per-table 90/10 split (`preprocess_data.py:138–143`) is an internal VAE convenience split that is immediately undone (`autoencoder.py:244–261`) before the GNN and diffusion models train on **100% of the input database**.
  2. RGCLD's utility script (`evaluate_utility.py:39–126`) depends on manual SyntheRela Google Drive subsamples paired with separate un-subsampled full databases (`rossmann` Oct 2014, `walmart` Jan 2012, unseeded 2,000-user `airbnb` draw) and covers only 3/6 datasets.
  3. **Canonical Comparison Path:** Rather than adopting RGCLD's ad-hoc SyntheRela subsamples, RGCLD should be run as a **standalone baseline generator** on our shared canonical pipelines **`P02`** (`Rossmann` `892/223`, `Airbnb` `8k/2k`, `Berka` `3.6k/900` under strict `ENTITY_HOLDOUT` via `protocol/prepare.py`) and multi-table **`P03`** (`Walmart`, `PTB-XL` under `NO_HOLDOUT_POPULATION`), enabling a **single DISB run** to compare head-to-head against **RGCLD**, its direct successor **RelDiff (`10_reldiff`)**, `RDBDiff`, `ClavaDDPM`, `TabDiT`, `TabularARGN`, `REaLTabFormer`, and `SDV-PAR` under identical splits and our canonical `evaluate.py`. (RGCLD is structurally inapplicable to single-table `P03` cohorts `CMAPSS` and `Citi Bike` because it requires $\ge 1$ foreign-key edge for `HeteroData` / `to_hetero`.)

### 4.2 Methodological Flaws in RGCLD Requiring a Clean Variant & Positioning vs. RelDiff and DISB
1. **Exact Graph / Entity-Subgraph Topology Leakage (`sample_structures.py:51–67`):**
   - With `--use-original-structure` (or whenever largest CC $> 50\%$), RGCLD **copies the real foreign-key graph verbatim**. Under its default mode on disconnected schemas, it bootstraps real connected components with replacement (`random.choices`), still copying real parent–child degree motifs rather than generating novel structure.
   - **Clean-variant requirement on `P02` (`ENTITY_HOLDOUT`):** Train RGCLD and restrict `sample_structures` strictly to **training-split entities only** (generating `N_test` bootstrapped training entity subgraphs, NEVER touching test-entity topology).
2. **Ground-Truth Date Leakage under `--positional-enc` (`tables_to_heterodata.py:193–203`):**
   - Passing `--positional-enc` feeds **ground-truth real date offsets** directly to the GNN at sampling time. **Clean-variant requirement:** Strictly keep **`positional_enc=False`** on all `P02`/`P03` runs.
3. **Zero Temporal Ordering / Conditionally i.i.d. Child-Row Generation (Core Architectural Contrast vs. DISB):**
   - Without `--positional-enc`, all child rows of a parent entity receive the **identical 64-dim GNN conditioning vector `h`** (`tables_to_heterodata.py:175–178`, `hetero_gnns.py:66–77`), and datetimes are modeled as independent unordered `_Year/_Month/_Day` floats (`utils.py:20–42`). Thus RGCLD models each entity's temporal child table as **conditionally i.i.d. rows** with zero inter-timestep dynamics — directly explaining its near-random chronological order (`0.507`), duplicate timestamps (`Unique=0.619`), and broken daily regularity (`0.392`) on Rossmann in Seq2Synth.
   - **Positioning vs. Successor RelDiff (`10_reldiff`) and DISB:** Hudovernik's follow-up **RelDiff** supersedes RGCLD by replacing sequential table-by-table TabSyn latent diffusion + real-subgraph bootstrapping with simultaneous joint data-space diffusion (Gaussian + Masked) across all tables + $2K+$SBM graph generation. Yet **both RGCLD and RelDiff remain non-sequential relational generators** lacking native temporal trajectory dynamics; comparing **DISB** against **both** RGCLD (GNN-conditioned latent diffusion) and RelDiff (joint data-space graph diffusion) on `P02`/`P03` cleanly isolates the gain of native temporal Schrödinger-bridge modeling over both relational-diffusion generations.
4. **Invalid Internal Privacy Script (`privacy_check.py:61–63`):** Exclude RGCLD's internal DCR script (which evaluates on a 50/50 split of data already 100% seen during training); measure privacy solely via `P02` `ENTITY_HOLDOUT` holdout DCR/NNDR and sequential `NGP(3)`.

### 4.3 Exact DISB Packing Contract on Shared Pipelines (`P02` & Multi-Table `P03`)
A single DISB run per dataset on `P02` and multi-table `P03` yields a direct, leak-free matched comparison against RGCLD (alongside RelDiff, RDBDiff, ClavaDDPM, TabDiT, TabularARGN, REaLTabFormer, SDV-PAR):
- **`P02` (`Rossmann` `892/223`, `Airbnb` `8k/2k`, `Berka` `3.6k/900` — `ENTITY_HOLDOUT`):**
  - **Window `W` & channels `p/q`:**
    - *Rossmann:* $W = 61$ daily steps; `p = 9` static `store` attributes + `q = 6` dynamic `historical` channels (`Customers, Sales, Open, Promo, StateHoliday, SchoolHoliday`); active mask $m = \mathbf{1}_{61}$; deterministic calendar design $D$ (`Date`, `DayOfWeek`).
    - *Airbnb & Berka:* Entity-level padded sequences up to canonical $W_{\max}$ with binary active mask $m \in \{0, 1\}^W$ governing variable trajectory length, static parent metadata (`users` / `account`+`client`+`district`), and dynamic irregular child event attributes + continuous inter-event / relative time channel in the transported trajectory (no leaked real dates in $D$).
  - **Encoder & blockwise recoupling:** Mixed-type tabular codec (continuous quantile/standardized + categorical embedding/simplex) with WindowAxial Transformer backbone; blockwise recoupling separating the static parent block from the dynamic child-trajectory block (ensuring coherent parent–child statistical dependence without sequential table-ordering error propagation).
  - **Generation mode:** Direct unconditional joint entity+trajectory generation from the Schrödinger bridge (no SMC required for unconditional `P02` synthesis; frozen-network SMC Algorithm 11 reserved only for conditional continuation/imputation tasks).
- **Multi-Table `P03` (`Walmart` multi-child, `PTB-XL` linear — `NO_HOLDOUT_POPULATION`):**
  - *Walmart (revised full multi-child roster):* Weekly calendar horizon $W$ with deterministic calendar design $D$, active mask $m$ over valid `(Store, Dept, Date)` roster entries, blockwise recoupling linking static `stores`, store-level `features`, and department-level `depts`.
  - *PTB-XL (1,000 patients × 100 steps):* Fixed $W = 100$ relative-step grid, all-ones mask $m = \mathbf{1}_{100}$, deterministic step index $D$, static patient metadata block (`ptbxl_database`) recoupled with continuous 12-lead ECG trajectory block (`records`).

---

## Stage 5: Reproducibility Verdict (Per Experiment / Component)

| Experiment Track | Scope / Datasets | Verdict | Exact Forensic Evidence, Blockers & Required Fixes |
| :--- | :--- | :--- | :--- |
| **Track A: Original NeurIPS 2024 TRL Workshop Paper Reproduction** | 6 workshop datasets (`rossmann_subsampled`, `Biodegradability_v1`, `walmart_subsampled`, `CORA_v1`, `imdb_MovieLens_v1`, `airbnb-simplified_subsampled`) — published tables, fidelity, utility & privacy | **`BLACK_BOX_AVOID`** | **Hard blockers:** (1) Primary workshop PDF (`https://openreview.net/pdf?id=MNLR2NYN2Z`) returned **HTTP 403**, leaving exact published numbers, metrics, and which CLI flags produced them (`epochs_diff` 4k vs 10k, `denoising_steps` 50 vs 100, `--factor-missing`, `--positional-enc`, `--use-original-structure`) unverifiable; (2) no automated data download script (manual Google Drive `/u/2/` SyntheRela folder + un-subsampled full `rossmann`/`airbnb-simplified`/`walmart` DBs needed for `evaluate_utility.py:39, 70, 112`); (3) `evaluate_utility.py` covers only 3/6 datasets with unseeded Airbnb test user sampling (`line 85`) and hardcoded `"ours"` folder mismatch (`line 290` vs `sample.py:186`); (4) `privacy_check.py:61–63` tests DCR on a 50/50 split of the 100% training set (invalid holdout) and also hardcodes `"ours"` (`line 22`). |
| **Track B: Standalone RGCLD Generator (`7d1c93b1`) as Baseline on Shared Pipelines `P02` & Multi-Table `P03` (Linux CUDA)** | `P02` (`Rossmann`, `Airbnb`, `Berka` — `ENTITY_HOLDOUT`) & multi-table `P03` (`Walmart`, `PTB-XL` — `NO_HOLDOUT_POPULATION`), evaluated by our canonical `evaluate.py` | **`ALMOST_SURELY_REPRODUCIBLE`** | **Complete MIT-licensed generator (`relgdiff`) exists**, passes `ast.parse` cleanly (`29/29` `.py` files, `0` syntax errors), uses pure-Python PyG (`GIN` + `to_hetero`, **0** `pyg-lib`/`torch-scatter`/`torch-sparse` imports), and fits 24 GB RTX A5000 on `P02`/`P03` scales. Requires **6 small, documented fixes** in our Stage 6 wrapper: (1) pin `torch` (`2.1–2.4`) + `numpy<2` + `torch_geometric==2.4.0` (or add `weights_only=False`), install missing `tomli`/`tqdm`/`matplotlib`, and pin exact commit SHA of `martinjurkovic/syntherela`; (2) patch hardcoded CUDA calls (`diffusion.py:187`, `train.py:106` $\to$ `embeddings.py:92`) + `map_location` in `torch.load`; (3) add `random.seed(seed)` in `sample.py` and increment seed per `sample_idx` (`sample.py:237–251`); (4) force `positional_enc=False` (prevents real-date leakage & `ValueError` on non-workshop datasets) and guard `--factor-missing` against `preprocess_data.py:276–280` `has_nan` mismatch; (5) train & bootstrap `sample_structures` strictly on `P02` train-split entities only; (6) fix `get_table_order` (`utils.py:156–168`) to wait for `all(p in table_order)` if extended to general multi-parent schemas. |
| **Track C: Unpatched Native macOS / CPU Execution & Single-Table `P03` Datasets (`CMAPSS`, `Citi Bike`)** | Native macOS/CPU without device patch; single-table schemas with 0 foreign keys | **`BLACK_BOX_AVOID`** | Hardcoded `device="cuda"` / `"cuda:0"` (`embeddings.py:92`, `diffusion.py:187`) crashes immediately without CUDA; `HeteroData` / `to_hetero` requires $\ge 1$ foreign-key edge type and cannot run on single-table datasets (`CMAPSS`, `Citi Bike`). |

### Summary Classification for Paper 4 Master Registry (`13_rgcld`)
- **NeurIPS 2024 TRL Workshop published tables & bundled eval scripts:** `BLACK_BOX_AVOID` (HTTP 403 PDF gate + broken/hardcoded `ours` paths + invalid `privacy_check.py` holdout + unseeded `evaluate_utility.py` Airbnb split).
- **Standalone `ValterH/relational-graph-conditioned-diffusion` (`7d1c93b1`) baseline on `P02` & multi-table `P03` (Linux CUDA):** `ALMOST_SURELY_REPRODUCIBLE` (clean, MIT-licensed GNN-conditioned TabSyn latent-diffusion baseline comparable directly against **DISB** and its successor **RelDiff** on the same canonical `P02`/`P03` splits after applying the 6 documented wrapper fixes above).
