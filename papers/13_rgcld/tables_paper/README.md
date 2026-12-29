# Tables Provenance Note — RGCLD (`13_rgcld`)

## Workshop PDF Access Limitation (HTTP 403)

No empirical tables from the primary **RGCLD** workshop paper (*Relational Data Generation with Graph Neural Networks and Latent Diffusion Models*, Valter Hudovernik, NeurIPS 2024 Third Table Representation Learning Workshop, OpenReview forum `MNLR2NYN2Z`) could be extracted directly during Stage 1.

- **Primary Metadata Source Available Locally:** `openreview_meta.json` (OpenReview API v2 note `MNLR2NYN2Z`, version 2, license `CC BY 4.0`). Contains title, author, venue, keywords, TLDR, abstract, BibTeX, timestamps, and PDF path (`/pdf/2a3e444cdb85fd912e302b0b18032362846f7fd4.pdf`), but **no tables or full paper text**.
- **PDF Access Gate:** Requesting `https://openreview.net/pdf?id=MNLR2NYN2Z` returned **HTTP 403** to non-browser HTTP clients. Under the benchmark's strict access-honesty and zero-fabrication rules, no HTTP bypass was attempted and **no workshop-paper tables were fabricated or reconstructed from memory**.
- **Machine-Readable Provenance Receipt:** See [`table_availability_note.csv`](table_availability_note.csv) for a single-record provenance table documenting the HTTP 403 gate and exact metadata fields.

## Secondary Cross-Referenced Tables (External Benchmarks Only)

To avoid conflating third-party evaluations with the unread workshop PDF, no external benchmark CSVs are duplicated into `13_rgcld/tables_paper/`. Two local papers on disk cross-reference RGCLD and are summarized with explicit secondary provenance labels in [`../audit.md`](../audit.md):

1. **RelDiff (`arXiv:2506.00710v1`, Valter Hudovernik et al., 2025):** Includes RGCLD in its qualitative taxonomy table (`Appendix A, Table 1` / `tab:related-work`), but does **not** report empirical numbers for RGCLD in any results table.
2. **Seq2Synth (`arXiv:2607.15606v3`, Kwon et al., 2026):** Evaluates RGCLD across 11 multi-table sequential datasets under Seq2Synth's own benchmark protocol. Verbatim Seq2Synth tables are already archived under [`../../01_seq2synth/tables_paper/`](../../01_seq2synth/tables_paper/), and RGCLD's exact rows are cross-referenced (strictly as secondary third-party evaluations) in [`../audit.md`](../audit.md).

## Action Required to Populate Workshop Tables

Manually download the `CC BY 4.0` workshop PDF from `https://openreview.net/forum?id=MNLR2NYN2Z` (or `https://openreview.net/pdf?id=MNLR2NYN2Z`) in a browser and place it in the local `13_rgcld/` paper cache, then extract the workshop paper's empirical tables verbatim into `tables_paper/table_*.csv`.
