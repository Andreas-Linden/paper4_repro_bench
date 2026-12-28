# `paper4_repro_bench`

Public target storage repository for the **Paper 4 Exhaustive Paper-by-Paper Audit, Reproducibility Classification & Shared-Pipeline Repository** (DISB — Direct–Inverse Schrödinger Bridge).

See [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md) for the complete audit protocol, master roster of 43+ papers, reproducibility classification criteria, and verification checklist.

## Audit Progress

| Category | Scope | Papers Audited | Key Packaged Pipelines / Findings |
| :--- | :--- | :---: | :--- |
| **A — Benchmarks & Evaluation Frameworks** | `01_seq2synth`, `02_tsgbench`, `03_contsg_bench`, `04_synthcity`, `05_marathonts` | **5 / 5** | Packaged **`P06_contsg_synth`** (`ConTSG-Bench` `Synth-U`/`Synth-M`, 10 baselines × 3 seeds) and **`P07_marathonts_open12`** (`MarathonTS` 12 open methods, Linux CUDA). Logged root-cause exclusions for `Seq2Synth` aggregates, `TSGBench`, `SynthCity`, `ConTSG-Bench` withheld real datasets, and 18 proprietary `MarathonTS` methods. |
| **B — Sequential & Multi-Relational Tabular Generators** | Papers 6–16 | 0 / 11 | Pending |
| **C — Continuous / Conditioned Diffusion, GAN & VAE TS Models** | Papers 17–29 | 0 / 13 | Pending |
| **D — Time-Series Bridges & Schrödinger Bridge Literature** | Papers 30–39 | 0 / 10 | Pending |
| **E — Static Mixed-Type Tabular Boundary Works** | Papers 40–43 | 0 / 4 | Pending |

## Repository Structure

```text
paper4_repro_bench/
├── README.md                                # How to reproduce every pipeline from scratch
├── AGENT_INSTRUCTIONS.md                    # Full audit protocol and master roster
├── citations.bib                            # Complete, verified BibTeX for audited papers
├── registry.yaml                            # Master machine-readable index of papers, pipelines & verdicts
├── audit_reports/
│   ├── 01_reproducibility_master_list.md    # Every (Paper, Dataset, Task) -> FULLY / ALMOST / BLACK_BOX
│   ├── 02_shared_pipeline_overlap_table.md  # Models sharing identical pipelines (1 DISB run -> N models)
│   ├── 03_paper_vs_repo_discrepancies.md    # Master forensic log of all upstream mismatches (file:line)
│   └── 04_black_box_exclusions.md           # Exact failure logs for every avoided experiment
├── papers/
│   └── <paper_id>/
│       ├── audit.md                         # Stages 1–5 complete structured audit
│       ├── citation.bib                     # Per-paper verified BibTeX entry
│       ├── figures_paper.md                 # All extracted figures, axes, models, values
│       └── tables_paper/                    # Verbatim RFC-4180 CSVs of every paper table
├── pipelines/                               # One folder per UNIQUE (Dataset, Preprocess, Split, Eval)
│   ├── P06_contsg_synth/                    # ConTSG-Bench Synth-U & Synth-M (L=128 conditional)
│   └── P07_marathonts_open12/               # MarathonTS 9 hourly datasets (12 open methods, T=168 -> L=5040)
└── models/
    ├── contsg_bench/                        # repo_pin.yaml, env_setup.sh, run_P06_contsg_synth.sh
    ├── marathonts_open12/                   # repo_pin.yaml, env_setup.sh, run_P07_marathonts_open12.sh
    ├── seq2synth_eval/                      # repo_pin.yaml, env_setup.sh (diagnostic wrapper only)
    ├── tsgbench_eval/                       # repo_pin.yaml (excluded harness)
    └── synthcity_ref/                       # repo_pin.yaml (excluded harness)
```

## Quick Local Smoke Verification (CPU / macOS & Linux)

Each packaged pipeline includes an offline `--smoke-synthetic` fixture mode and adapter `--self-test` so you can verify data preparation, split embargoes, DISB packing/decoding, and canonical evaluation locally without multi-GB downloads or GPU hardware:

```bash
# P06_contsg_synth (Synth-U & Synth-M conditional TSG)
python3 pipelines/P06_contsg_synth/disb_adapter.py --self-test
python3 pipelines/P06_contsg_synth/prepare_data.py --dataset synth-u --out-dir /tmp/p06_smoke --smoke-synthetic

# P07_marathonts_open12 (Chronological triple-168h embargo long series)
python3 pipelines/P07_marathonts_open12/disb_adapter.py --self-test
python3 pipelines/P07_marathonts_open12/prepare_data.py --dataset ett --out-dir /tmp/p07_smoke --smoke-synthetic
```

> Full training/sampling of upstream PyTorch/TensorFlow baselines on `P06_contsg_synth` and `P07_marathonts_open12` requires a Linux CUDA GPU (note that native macOS execution of `MarathonTS` triggers a silent GBDT fallback to `sklearn.HistGradientBoosting` that drops task `ms_h24` and is therefore excluded as non-canonical).
