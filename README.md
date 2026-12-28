# `paper4_repro_bench`

Public target storage repository for the **Paper 4 Exhaustive Paper-by-Paper Audit, Reproducibility Classification & Shared-Pipeline Repository** (DISB — Direct–Inverse Schrödinger Bridge).

See [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md) for the complete audit protocol, master roster of 43+ papers, reproducibility classification criteria, and verification checklist.

## Repository Structure

```text
paper4_repro_bench/
├── README.md                                # How to reproduce every pipeline from scratch
├── AGENT_INSTRUCTIONS.md                    # Full audit protocol and master roster
├── citations.bib                            # Complete, verified BibTeX for all 43+ papers
├── registry.yaml                            # Master machine-readable index of all papers & verdicts
├── audit_reports/
│   ├── 01_reproducibility_master_list.md    # Every (Paper, Dataset, Task) -> FULLY / ALMOST / BLACK_BOX
│   ├── 02_shared_pipeline_overlap_table.md  # Models sharing identical pipelines (1 DISB run -> N models)
│   ├── 03_paper_vs_repo_discrepancies.md    # Master forensic log of all upstream mismatches
│   └── 04_black_box_exclusions.md           # Exact failure logs for every avoided experiment
├── papers/
│   └── <paper_id>/
│       ├── audit.md                         # Stages 1–5 complete structured audit
│       ├── figures_paper.md                 # All extracted figures, axes, models, values
│       └── tables_paper/                    # Verbatim CSVs of every paper table
├── pipelines/                               # One folder per UNIQUE (Dataset, Preprocess, Split, Eval)
│   └── <pipeline_id>/
│       ├── spec.yaml                        # Exact split motivation, hashes, schema, evaluator
│       ├── prepare_data.py                  # From-scratch data download/check + split + SHA-256
│       ├── evaluate.py                      # Single canonical evaluator used by ALL models on this pipeline
│       └── disb_adapter.py                  # Exact DISB WindowAxial packing/decoding for this pipeline
└── models/
    └── <model_id>/
        ├── repo_pin.yaml                    # Git URL, commit SHA, license, env requirements
        ├── env_setup.sh                     # Isolated venv creation script
        └── run_<pipeline_id>.sh             # Reproducible train + sample -> physical bank export
```

## Status

Initialized as empty scaffold ready for iterative paper-by-paper audit output.
