# `paper4_repro_bench`

Public target storage repository for the **Paper 4 Exhaustive Paper-by-Paper Audit, Reproducibility Classification & Shared-Pipeline Repository** (DISB — Direct–Inverse Schrödinger Bridge).

See [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md) for the complete audit protocol, master roster of 43+ papers, reproducibility classification criteria, and verification checklist.

## Audit Progress

| Category | Scope | Papers Audited | Key Packaged Pipelines / Findings |
| :--- | :--- | :---: | :--- |
| **A — Benchmarks & Evaluation Frameworks** | Papers 1–5 (`01_seq2synth`–`05_marathonts`) | **5 / 5** | Packaged **`P06_contsg_synth`** (`ConTSG-Bench` `Synth-U`/`Synth-M`, 10 baselines × 3 seeds) and **`P07_marathonts_open12`** (`MarathonTS` 12 open methods, Linux CUDA). Logged root-cause exclusions for `Seq2Synth` aggregates, `TSGBench`, `SynthCity`, `ConTSG-Bench` withheld real datasets, and 18 proprietary `MarathonTS` methods. |
| **B — Sequential & Multi-Relational Tabular Generators** | Papers 6–16 (`06_tabdit`–`16_sdv_par`) | **11 / 11** | Packaged **`P02_entity_mixed_holdout`** (`Rossmann`/`Airbnb`/`Berka` `ENTITY_HOLDOUT`, repaired `MLD-TS`/`LD-SR`/`MLE-TS` + dynamic metrics, 1 DISB run → up to 9 open baselines) and **`P03_reference_cohorts`** (`CMAPSS`/`PTB-XL`/`Citi Bike`/`Walmart` `NO_HOLDOUT_POPULATION` + `parent_verbatim_copy_alert`). Logged root-cause exclusions for `TabDiT` training (eval-only repo + `MLD-TS` label scrambling), `TimeAutoDiff` protocols (133 Jensen violations + asymmetric Forecasting MSE deflation), `DoppelGANger` (EOL TF 1.x + `aux_disc=False`), `RDBDiff`/`RelDiff` verbatim `dimension_tables` & `2K+SBM` identity collapse, `REaLTabFormer` date mirror-folding, `ClavaDDPM` PK leak, `RCTGAN` unconditioned critic, and `SDV-PAR` negative-slice & $\Delta t$-sorting bugs. |
| **C — Continuous / Conditioned Diffusion, GAN & VAE TS Models** | Papers 17–29 | 0 / 13 | Pending |
| **D — Time-Series Bridges & Schrödinger Bridge Literature** | Papers 30–39 | 0 / 10 | Pending |
| **E — Static Mixed-Type Tabular Boundary Works** | Papers 40–43 | 0 / 4 | Pending |

## Repository Structure

```text
paper4_repro_bench/
├── README.md                                # How to reproduce every pipeline from scratch
├── AGENT_INSTRUCTIONS.md                    # Full audit protocol and master roster
├── citations.bib                            # Complete, verified BibTeX for audited papers (16 entries)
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
│   ├── P02_entity_mixed_holdout/            # Rossmann / Airbnb / Berka ENTITY_HOLDOUT (repaired evaluator)
│   ├── P03_reference_cohorts/               # CMAPSS / PTB-XL / Citi Bike / Walmart NO_HOLDOUT_POPULATION
│   ├── P06_contsg_synth/                    # ConTSG-Bench Synth-U & Synth-M (L=128 conditional)
│   └── P07_marathonts_open12/               # MarathonTS 9 hourly datasets (12 open methods, T=168 -> L=5040)
└── models/
    ├── contsg_bench/                        # Cat A: ConTSG-Bench harness (P06)
    ├── marathonts_open12/                   # Cat A: MarathonTS open-12 harness (P07)
    ├── seq2synth_eval/                      # Cat A: Seq2Synth diagnostic wrapper
    ├── tsgbench_eval/                       # Cat A: TSGBench (excluded harness)
    ├── synthcity_ref/                       # Cat A: SynthCity (excluded harness)
    ├── tabularargn/                         # Cat B: mostlyai-engine (Apache-2.0, flagship P02/P03 baseline)
    ├── realtabformer/                       # Cat B: worldbank/REaLTabFormer (MIT, P02/P03 + 4 fixes)
    ├── sdv_par/                             # Cat B: SDV PARSynthesizer (BSL 1.1, P02/P03)
    ├── clavaddpm/                           # Cat B: ClavaDDPM (no LICENSE, P02/P03 + key_scale=0)
    ├── rdbdiff/                             # Cat B: RDBDiff/GRDM (MIT in pyproject, P02/P03 + dim_tables=[])
    ├── reldiff/                             # Cat B: RelDiff (MIT, P02/P03 + bypass 1x 2K+SBM)
    ├── rgcld/                               # Cat B: RGCLD (MIT, P02/P03 Linux CUDA)
    ├── rctgan/                              # Cat B: RCTGAN (Apache-2.0, Py3.9 legacy P02/P03)
    ├── timeautodiff/                        # Cat B: TimeAutoDiff core (no LICENSE, 6 fixes)
    ├── tabdit/                              # Cat B: TabDiT (eval-only repo; training BLACK_BOX_AVOID)
    └── doppelganger/                        # Cat B: DoppelGANger (EOL TF 1.x BLACK_BOX_AVOID)
```

## Quick Local Smoke Verification (CPU / macOS & Linux)

Each packaged pipeline includes an offline `--smoke-synthetic` fixture mode and adapter `--self-test` so you can verify data preparation, split isolation, DISB packing/decoding, and repaired canonical evaluators locally without multi-GB downloads or GPU hardware:

```bash
# P02_entity_mixed_holdout (Rossmann / Airbnb / Berka ENTITY_HOLDOUT)
python3 pipelines/P02_entity_mixed_holdout/disb_adapter.py --self-test
python3 pipelines/P02_entity_mixed_holdout/prepare_data.py --dataset rossmann --out-dir /tmp/p02_smoke --smoke-synthetic

# P03_reference_cohorts (CMAPSS / PTB-XL / Citi Bike / Walmart)
python3 pipelines/P03_reference_cohorts/disb_adapter.py --self-test
python3 pipelines/P03_reference_cohorts/prepare_data.py --dataset ptbxl --out-dir /tmp/p03_smoke --smoke-synthetic

# P06_contsg_synth (Synth-U & Synth-M conditional TSG)
python3 pipelines/P06_contsg_synth/disb_adapter.py --self-test
python3 pipelines/P06_contsg_synth/prepare_data.py --dataset synth-u --out-dir /tmp/p06_smoke --smoke-synthetic

# P07_marathonts_open12 (Chronological triple-168h embargo long series)
python3 pipelines/P07_marathonts_open12/disb_adapter.py --self-test
python3 pipelines/P07_marathonts_open12/prepare_data.py --dataset ett --out-dir /tmp/p07_smoke --smoke-synthetic
```

> Full training/sampling of upstream PyTorch/PyG/TensorFlow baselines on `P02`, `P03`, `P06`, and `P07` requires a Linux CUDA GPU (note that `RDBDiff` and `RelDiff` require compiled `pyg-lib`, `RGCLD` hardcodes CUDA, and native macOS execution of `MarathonTS` silently switches GBDT to `sklearn.HistGradientBoosting` dropping task `ms_h24`).
