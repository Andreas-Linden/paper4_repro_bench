# Figures Extraction Record — RGCLD (`13_rgcld`)

> **Stage 1 (Paper-Only Extraction) — Access-Honesty Notice**
>
> **Direct Workshop Figures Extracted: `0` (Unavailable due to OpenReview HTTP 403 PDF Gate).**
>
> The primary workshop PDF for **RGCLD** (*Relational Data Generation with Graph Neural Networks and Latent Diffusion Models*, Valter Hudovernik, NeurIPS 2024 Third Table Representation Learning Workshop, OpenReview forum `MNLR2NYN2Z`, metadata path `/pdf/2a3e444cdb85fd912e302b0b18032362846f7fd4.pdf`, endpoint `https://openreview.net/pdf?id=MNLR2NYN2Z`) returned **HTTP 403** to non-browser HTTP clients. Per the strict access-honesty and zero-fabrication rules, no HTTP bypass was attempted, no GitHub repository was inspected, and **no workshop figures, axes, curves, or captions were fabricated**.
>
> Direct figure extraction for the RGCLD workshop paper requires manually downloading the `CC BY 4.0` PDF in a browser from `https://openreview.net/forum?id=MNLR2NYN2Z`.

---

## Primary Workshop PDF Provenance

| Field | Value |
| :--- | :--- |
| **Paper ID** | `13_rgcld` |
| **OpenReview Forum ID** | `MNLR2NYN2Z` (Submission #81, version 2) |
| **Venue** | `TRL @ NeurIPS 2024 Poster` (`NeurIPS.cc/2024/Workshop/TRL`) |
| **License** | `CC BY 4.0` |
| **PDF Endpoint** | `https://openreview.net/pdf?id=MNLR2NYN2Z` (`/pdf/2a3e444cdb85fd912e302b0b18032362846f7fd4.pdf`) |
| **PDF Access Status** | **HTTP 403** (non-browser HTTP client blocked; manual browser download required) |
| **Workshop Figures Extracted** | **0** (figure count, captions, axes, and numeric plots unknown without PDF) |

---

## Secondary Cross-Referenced Architectural & Visual Context (NOT Direct Workshop Figures)

> **Epistemic Boundary:** None of the items below come from inspecting figures inside the unread RGCLD workshop PDF. They are strictly segregated into (A) primary metadata prose from `openreview_meta.json`, (B) same-author architectural descriptions from RelDiff (`arXiv:2506.00710v1`), and (C) third-party benchmark figures that plot RGCLD in Seq2Synth (`arXiv:2607.15606v3`).

### A. Architectural Pipeline Indicated by Primary Metadata (`openreview_meta.json`, Abstract & Keywords)
From the verbatim OpenReview abstract and keywords (not a workshop figure):
1. **Input Representation:** Multiple mixed-type relational tables connected by foreign-key constraints are represented as a **heterogeneous graph** induced by foreign-key relationships (keywords: `heterogeneous graphs`, `relational deep learning`).
2. **Relational Encoding:** A **Graph Neural Network (GNN)** computes node/structural embeddings capturing inter-table topology and dependencies.
3. **Conditional Generation:** The resulting **GNN embeddings condition a tabular latent score-based diffusion model** to synthesize table attributes while preserving structural and statistical properties across tables.
4. **Evaluation Scope Claimed:** Tested on **six benchmark datasets** using **multi-table fidelity** and **utility** metrics (specific plots/diagrams inside the PDF are inaccessible).

### B. Architectural Details Cross-Referenced from Same Author's Follow-Up Paper (`RelDiff`, `arXiv:2506.00710v1`)
In Valter Hudovernik et al., *RelDiff: Relational Data Generative Modeling with Graph-Based Diffusion Models* (`arXiv:2506.00710v1`, `main.tex:130`, `appendix.tex:14, 40, 230`), the RGCLD author characterizes RGCLD's architecture as follows (secondary prose, no figure of RGCLD appears in RelDiff):
- **Sequential Conditional Table Generation:** Treats relational database synthesis as a **series of conditional single-table generation tasks** following a **pre-specified table ordering** (contrasted with RelDiff's simultaneous joint graph diffusion).
- **Latent Space Diffusion Guided by GNNs:** Uses a heterogeneous graph representation and GNNs to encode table relationships, whose embeddings guide a **conditional latent diffusion model** in latent space.
- **Structure Modeling (`appendix.tex:40`, `tab:related-work`):** Classified explicitly as **`retains original structure`** (attribute modeling: `conditional tabular`; SDG class: `neural`), rather than generating a new synthetic foreign-key graph.
- **Missing-Value Handling (`appendix.tex:230`):** Cited alongside SDV for introducing an additional **binary missingness indicator variable** per attribute (modeled as a separate categorical variable) so the original missingness pattern can be recovered after sampling.
- **Known Architectural Limitation Noted by Author (`appendix.tex:14`):** Sequential table-by-table generation introduces implicit assumptions on inter-table dependencies and can allow errors to propagate down the schema hierarchy during generation.

### C. Third-Party Empirical Figures Plotting RGCLD in Seq2Synth (`arXiv:2607.15606v3`)
While RGCLD's own workshop figures are unavailable, **Seq2Synth** (`arXiv:2607.15606v3`, extended version of CIKM 2026) evaluates RGCLD as a baseline under Seq2Synth's protocol and includes RGCLD in the following **Seq2Synth figures** (for full visual extraction of Seq2Synth's figures, see [`../01_seq2synth/figures_paper.md`](../01_seq2synth/figures_paper.md)):

| Seq2Synth Figure | Label & Source File | What It Plots for RGCLD (Strictly Seq2Synth Protocol) | Exact Companion Values from Seq2Synth LaTeX |
| :--- | :--- | :--- | :--- |
| **Rossmann Longitudinal Heatmap** | `fig:rossmann_lg_heatmap` (`figs/rossmann_lg_heatmap.pdf`, `extended_version.tex:1164–1176`) | Heatmap of 3 longitudinal sub-metrics (`FirstDiffKSComplement`, `TransMatrixTVDComplement`, `AutoCorrSimilarity`) on Rossmann under `interpolation-fill` across 8 models including RGCLD. | From `all_submetric_tables.tex:400` (`tab:submetric-long`, Rossmann): `FirstDiff = 0.960`, `TransMat = 0.947`, `AutoCorr = 0.924` (and `1 - TTW = 0.899`). |
| **Walmart Structural Bar Chart** | `fig:st_walmart` (`figs/st_walmart.pdf`, `extended_version.tex:1412–1421`) | Grouped bar chart of 3 structural sub-metrics (`Sequence Length Similarity`, `Temporal Cardinality Shape Similarity`, `Dynamic K-Hop Correlation Similarity`) on Walmart. Alt-text notes RGCLD achieves relatively high sequence-length and dynamic-hop scores while temporal-cardinality scores are lower across models. | From `all_submetric_tables.tex:561` (`tab:submetric-struct`, Walmart): `SeqLenSim = 0.967`, `TempCardSim = 0.729` (best among 7 models), `DynKHop = 0.950` (2nd best). |
| **Imputation Sensitivity Line Plot** | `fig:imputation_sensitivity` (`figs_extended/imputation_sensitivity.pdf`, `appendix_online.tex:178–187, 208–233`) | Model ranks (1 = best) across 4 post-processing fill strategies (`default`/sparse, `ID-fill`, `prev-fill`, `interp-fill`) on Rossmann and Walmart longitudinal scores. Text (`appendix_online.tex:180–181`) notes RGCLD keeps a stable rank on Rossmann and only swaps adjacent rank with RDBDiff on Walmart. | Qualitative rank-stability claim in `appendix_online.tex:178–182`. |
| **Rossmann TT-Wasserstein Trajectories** | `fig:rossmann_tabdit_ttw` (`figs_extended/rossmann_tabdit_ttw.png`, `appendix_online.tex:1837–1846`) | Two-row visual comparison of raw and first-differenced Rossmann trajectories across real data and all 8 models (including RGCLD). | Companion `tab:tt_wasserstein` (`appendix_online.tex:1810`): RGCLD raw `TT-W = 0.096` on Rossmann (3rd lowest among 8 synthetic models, behind TabDiT `0.045` and RTF `0.050`; real baseline `0.032`). |
