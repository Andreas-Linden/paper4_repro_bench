# AGENT INSTRUCTIONS: Exhaustive Paper-by-Paper Audit, Reproducibility Classification & Shared-Pipeline Repository (Paper 4)

## 1. Mission & Non-Negotiable Rules

Your task is to **iteratively inspect every paper** considered for Paper 4 on ordered tabular data and time-series generation (**all of them—not just SOTA**). For each paper, you must:
1. **Read the paper text first** (before touching GitHub) and extract every dataset, model, table, figure, reported value, and the *claimed* experimental pipeline—including the **exact motivation behind the data split**.
2. **Inspect the official repository second** to locate everything needed to reproduce each experiment from scratch: data acquisition, preprocessing/scaling, split construction, training/sampling, and evaluation.
3. **Log every Paper-vs-Repo discrepancy** (e.g., differing row counts, scaler leakage, 1-layer vs. 2-layer GRU evaluators, fold count mismatches, raw distance vs. `1 - distance` aggregation bugs).
4. **Classify every experiment** into one of three strict tiers:
   * `FULLY_REPRODUCIBLE`
   * `ALMOST_SURELY_REPRODUCIBLE`
   * `BLACK_BOX_AVOID`
5. **Build a unified, from-scratch reproduction repository** (`paper4_repro_bench/`) containing all verified code, exact BibTeX citations, data-preparation scripts, evaluator wrappers, and provenance receipts.
6. **Construct the Shared-Pipeline Overlap Table** showing which models share an identical `(Dataset, Preprocessing, Split, Evaluator)` pipeline so that a **single DISB run** yields a valid, matched comparison against multiple models simultaneously.

### Core Epistemic Rules
* **Paper-First, Repo-Second:** Never read the repo before writing down what the paper claims. This is the only way to catch silent paper-vs-code mismatches.
* **Zero Silent Omissions:** Every paper in Section 2 must have a completed audit file. If a paper has no code, broken code, or missing data, document the exact evidence under `BLACK_BOX_AVOID` rather than dropping it.
* **Exact Provenance:** Record exact arXiv version (`v1`, `v2`, `v3`), venue/year, GitHub URL, `git rev-parse HEAD` commit hash, and license.
* **No Unverified Conversions:** Never invent missing test splits, never silently rescale metrics, and never fill missing table cells with `0`.

---

## 2. Complete Master Roster of Papers to Audit (All Considered Works)

Inspect **every** work below in order. If you discover any additional 2024–2026 mixed-type sequential tabular or Schrödinger-bridge time-series paper with runnable code during your audit, append it to the roster and audit it with the exact same protocol.

### Category A — Benchmarks & Evaluation Frameworks (5 works)
1. **Seq2Synth** (Kwon et al., 2026) — `arXiv:2607.15606` | `https://seq2synth.github.io/`
2. **TSGBench** (Ang et al., 2023) — `arXiv:2309.03755` | `https://github.com/YihaoAng/TSGBench`
3. **ConTSG-Bench** (2026) — `arXiv:2603.04767` | `https://github.com/seqml/ConTSG-Bench`
4. **SynthCity** (Qian et al., 2023) — `arXiv:2301.07573` | `https://github.com/vanderschaarlab/synthcity`
5. **MarathonTS** (2026) — `arXiv:2611.18190` | *(locate official repo if released)*

### Category B — Sequential & Multi-Relational Mixed-Type Tabular Generators (11 works)
6. **TabDiT** (Garuti et al., ICLR 2025) — `arXiv:2504.07566` | `https://github.com/fabriziogaruti/TabDiT`
7. **TimeAutoDiff** (Suh et al., 2024/2025) — `arXiv:2406.16028` | `https://github.com/namjoonsuh/TimeAutoDiff`
8. **TabularARGN** (Tiwald et al., 2025) — `arXiv:2501.12012` | `https://github.com/mostly-ai/mostlyai-engine`
9. **RDBDiff / GRDM** (Ketata et al., NeurIPS 2025) — `arXiv:2505.16527` | `https://github.com/ketatam/rdb-diffusion`
10. **RelDiff** (Hudovernik et al., 2025) — `arXiv:2506.00710` | `https://github.com/ValterH/RelDiff`
11. **REaLTabFormer (RTF)** (Solatorio & Dupriez, 2023) — `arXiv:2302.02041` | `https://github.com/worldbank/REaLTabFormer`
12. **ClavaDDPM** (Pang et al., NeurIPS 2024) — `arXiv:2405.17724` | `https://github.com/weipang142857/ClavaDDPM`
13. **RGCLD** *(Seq2Synth relational diffusion baseline — locate exact paper & repo)*
14. **RCTGAN** *(Seq2Synth relational GAN baseline — locate exact paper & repo)*
15. **DoppelGANger** (Lin et al., IMC 2020) — `arXiv:1909.13403` | `https://github.com/fjxmlzn/DoppelGANger`
16. **SDV (PARSynthesizer)** — `https://github.com/sdv-dev/SDV`

### Category C — Continuous, Metadata-Conditioned, Diffusion, GAN & VAE Time-Series Models (13 works)
17. **WaveStitch** (Shankar et al., SIGMOD 2026) — `arXiv:2503.06231` | `https://github.com/adis98/WaveStitch`
18. **Time Weaver** (Narasimhan et al., ICML 2024/2025) — `arXiv:2403.02682` | `https://github.com/UTAustin-SwarmLab/TimeWeaver-CPS`
19. **Diffusion-TS** (Yuan & Qiao, ICLR 2024) — `arXiv:2403.01742` | `https://github.com/Y-debug-sys/Diffusion-TS`
20. **FlowTS** (Hu et al., 2024/2025) — `arXiv:2411.07506` | `https://github.com/unites-lab/fmts`
21. **PaD-TS** (Li et al., AAAI 2025) — `arXiv:2501.00910` | `https://github.com/wmd3i/PaD-TS`
22. **ImagenTime** (Naiman et al., NeurIPS 2024) — `arXiv:2410.19538` | `https://github.com/azencot-group/ImagenTime`
23. **Irregular ImagenTime / Completion-Masking Diffusion** (Fadlon et al., 2025) — `arXiv:2510.06699` | *(check `azencot-group` repo)*
24. **TimeDiT** (Cao et al., 2024/2025) — `arXiv:2409.02322` | *(verify if public repo exists)*
25. **TSDiff** (Kollovieh et al., NeurIPS 2023) — `arXiv:2307.11494` | `https://github.com/amazon-science/unconditional-time-series-diffusion`
26. **CSDI** (Tashiro et al., NeurIPS 2021) — `arXiv:2107.03502` | `https://github.com/ermongroup/CSDI`
27. **SSSD** (Alcaraz & Strodthoff, TMLR 2022) — `arXiv:2208.09399` | `https://github.com/AI4HealthUOL/SSSD`
28. **TimeGAN** (Yoon et al., NeurIPS 2019) — `https://github.com/jsyoon0823/TimeGAN`
29. **TimeVAE** (Desai et al., 2021) & **KoVAE** (Naiman et al., 2023) — `arXiv:2111.08095`, `arXiv:2310.02619` | `abudesai/timeVAE`, `azencot-group/KoVAE`

### Category D — Time-Series Bridges & Schrödinger Bridge Literature (10 works)
30. **TimeBridge** (Park et al., KDD 2026) — `arXiv:2408.06672` | `https://github.com/JinseongP/TimeBridge`
31. **Robust SBTS** (Alouadi et al., ICAIF 2025) — `arXiv:2503.02943` | `https://github.com/alexouadi/SBTS`
32. **Nonparametric SBTS** (Hamdouche et al., JMLR 2026) — `JMLR v27/23-1162` | *(check official repo)*
33. **MSBM** (Park & Lee, 2025) — `arXiv:2510.16587` | *(verify repo)*
34. **3MSBM** (Theodoropoulos et al., 2025) — `arXiv:2506.10168` | *(verify repo)*
35. **MMtSBM** (Gravier et al., 2025) — `arXiv:2510.01894` | *(verify repo)*
36. **DSB** (De Bortoli et al., NeurIPS 2021) — `arXiv:2106.01357` | `https://github.com/JTT94/diffusion_schrodinger_bridge`
37. **IDBM** (Peluchetti, JMLR 2023) & **DSBM** (Shi et al., NeurIPS 2023) — `arXiv:2304.00917`, `arXiv:2303.16852` | `yuyang-shi/dsbm-pytorch`
38. **IPMF** (Kholkin et al., ICLR 2026) — `arXiv:2410.02601` | *(verify repo)*
39. **CSBM** (Ksenofontov & Korotin, ICML 2025) — `arXiv:2502.01416` | `https://github.com/gregkseno/csbm`

### Category E — Static Mixed-Type Tabular Boundary Works (Reference Only, 4 works)
*(Audit briefly for codec, metric, and static-vs-temporal boundary positioning—not for temporal reproduction.)*
40. **TabPC** (Scassola et al., UAI 2026) | `april-tools/tabpc`
41. **TabDiff** (Shi et al., ICLR 2025) | `MinkaiXu/TabDiff`
42. **TabSyn** (Zhang et al., ICLR 2024) | `amazon-science/tabsyn`
43. **CDTD** (Mueller et al., ICLR 2025) | `muellermarkus/cdtd`

---

## 3. Iterative Per-Paper Inspection Protocol (Execute Sequentially for Each Paper)

For each paper `P` in the roster, create `paper4_repro_bench/papers/<paper_id>/audit.md` and execute **Stages 1 through 6 strictly in order**.

### Stage 1: Paper-Only Extraction (DO NOT Open GitHub Yet)
Read the full PDF/LaTeX of paper `P` (main text + appendices) and extract:
1. **Exact Citation:** Full BibTeX entry (append to `paper4_repro_bench/citations.bib`).
2. **Model & Paradigm Summary:** Transported object, mixed-type handling, backbone, training objective, conditioning mechanism, length/extrapolation contract, parameter count, NFE.
3. **Complete Inventory of Tables & Figures:**
   * Extract **every** empirical table into `papers/<paper_id>/tables_paper/table_<X>.csv` with exact datasets, sequence lengths, models compared, metric names, directions ($\uparrow / \downarrow$), and reported values (`mean ± SD`, seed counts).
   * Extract **every** empirical figure into `papers/<paper_id>/figures_paper.md`: figure number, x/y axes, plotted datasets, plotted models, key numeric values read from the plot/caption, and the figure's exact scientific claim.
4. **Claimed Experimental Pipeline (Paper Text):**
   * **Data Preprocessing:** Raw source URL/version, row/entity filtering, rare-category grouping, missing-value handling, scaling (`MinMax`, `Standard`, quantile, log-return), and post-processing/clamping rules.
   * **Split Topology & Explicit Motivation:**
     * Classify as `NO_HOLDOUT_POPULATION`, `ENTITY_HOLDOUT`, `CHRONOLOGICAL_SPLIT`, `STATION_MONTH_HOLDOUT`, or `RELATIONAL_RDB`.
     * **Write down the authors' exact motivation for this split** (e.g., *"overlapping 24-step windows from a single stock series have no future holdout; train/test split is only inside the post-hoc discriminator"*, or *"disjoint stores prevent entity memorization"*, or *"chronological split tests prospective forecasting"*).
   * **Evaluation Protocol:** Exact metric formulas, classifier architectures (e.g., 2-layer GRU, CatBoost depth/trees, RF folds), number of synthetic draws, training seeds vs. evaluator replicates.

### Stage 2: Official Repository Forensic Audit
Locate and clone the official repository (record URL, branch, exact commit SHA, license). Inspect the actual code for **every** experiment in Stage 1:
1. **Data Acquisition & Loader:** Exact script path, file URLs/checksums, actual row/entity counts loaded, ordering (ascending vs. reversed vs. permuted).
2. **Preprocessing & Scaling Code:** Exact script path and line numbers. Check **scaler fit scope** (training-only vs. train+val vs. full-dataset leakage).
3. **Split Construction Code:** Exact script path, random seed (`RandomState(123)`, `PCG64`, etc.), and whether a test subset actually exists in code.
4. **Model Training & Sampling Code:** Exact CLI commands, YAML/JSON configs, hyperparameters, batch sizes, NFE, and hardware/VRAM requirements.
5. **Evaluation Code:** Exact script path, metric implementation, number of folds/epochs/layers, post-processing/clipping before scoring.
6. **Dependencies & Build Risk:** Python/PyTorch/CUDA versions, custom C++/CUDA extensions (e.g., S4 Cauchy kernels, `pyg-lib`), and whether a clean `venv` installs without errors.

### Stage 3: Paper-vs-Repo Discrepancy Log
Create a structured diff table comparing **Stage 1 (Paper Claim)** vs. **Stage 2 (Repo Reality)** across:
* Dataset row/entity counts & ordering
* Scaler / imputation fit scope (leakage check)
* Split definition & seed
* Model architecture / NFE / parameter count
* Evaluator architecture (layers, folds, seeds, aggregation formula)
* Reported numbers vs. what the released script actually computes

### Stage 4: Split Motivation & DISB Adaptation Decision
Using the split motivation from Stage 1 and the code reality from Stage 2, answer two explicit questions for each dataset in paper `P`:
1. **Does DISB need this exact split for a fair head-to-head comparison?** (Yes/No + justification.)
2. **Does the original split/preprocessing contain a methodological flaw** (e.g., validation-period scaler leakage, duplicate target leakage like Energy `rv1=rv2`, missing test subset, or static-field distortion of longitudinal metrics) **such that DISB must ALSO be evaluated under a clean, leak-free variant?**
3. **Exact DISB Packing Contract:** Specify `W`, `p/q`, active mask `m`, supplied design `D`, encoder choice, blockwise recoupling grouping, and whether conditional tasks use direct paired training or frozen-network SMC (Algorithm 11).

### Stage 5: Reproducibility Verdict (Per Experiment)
Assign **every** `(Paper, Dataset, Task)` experiment to exactly one tier with explicit evidence:

| Verdict | Strict Criteria |
| :--- | :--- |
| **`FULLY_REPRODUCIBLE`** | Official repo + public data + preprocessing + split + training/sampling + official evaluator all exist, install cleanly, match the paper's protocol (or have zero blocking discrepancies), and pass a 10-minute smoke test from scratch. |
| **`ALMOST_SURELY_REPRODUCIBLE`** | Code and data exist and run, but require a **small, fully documented fix** (e.g., pinning an unpinned dependency, fixing a minor API bug like CSDI `feature_id=None`, harmonizing a known row-count/loader difference, or supplying a missing random seed) to reproduce end-to-end. |
| **`BLACK_BOX_AVOID`** | Any of: no public repo / stub-only repo; proprietary or dead dataset links; missing evaluator code; unresolvable paper-vs-code metric contradiction (e.g., aggregate tables that cannot be reproduced from their own components); broken custom CUDA extensions that fail to compile on standard PyTorch; or prohibitive compute (>24h/seed on RTX A5000 with no checkpoints). |

### Stage 6: Package Into the Unified Reproduction Repository
For every `FULLY_REPRODUCIBLE` and `ALMOST_SURELY_REPRODUCIBLE` experiment:
* Add a self-contained runner under `paper4_repro_bench/pipelines/<pipeline_id>/` that takes raw data $\to$ produces exact hashed splits $\to$ runs the baseline $\to$ runs the official evaluator $\to$ emits a standardized JSON receipt.
* For every `BLACK_BOX_AVOID` experiment, record the exact blocker log in `paper4_repro_bench/audit_reports/black_box_exclusions.md` so Paper 4 can cite the exact reason for exclusion.

---

## 4. Required Repository Structure (`paper4_repro_bench/`)

Build and maintain this exact directory layout:

```text
paper4_repro_bench/
├── README.md                                # How to reproduce every pipeline from scratch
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
│   └── <pipeline_id>/                       # e.g., P01_stocks_24_diffts, P05_rossmann_892_223_tabdit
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

---

## 5. Mandatory Deliverable: Shared-Pipeline Overlap Table (Single DISB Run $\to$ Multiple Models)

In `audit_reports/02_shared_pipeline_overlap_table.md`, group **all** reproducible models by their **exact shared pipeline**. Two models belong in the same row **only if** they use the identical dataset version, preprocessing/scaling contract, split topology, and evaluator (or can be evaluated on the exact same physical bank by our canonical `evaluate.py`).

Use this exact schema (populate and verify every cell during the audit):

| Pipeline ID | Dataset & Task | Split Topology & Motivation | Canonical Evaluator & Metrics | Models Directly Comparable to **1 DISB Run** | Reproducibility Tier | Notes / Harmonization Required |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`P01`** | **Stocks / ETTh1 / Energy** ($W=24$ unconditional) | `NO_HOLDOUT_POPULATION` (all overlapping 24-step windows; split only inside GRU detector) | Context-FID (TS2Vec), Corr Error, 1-layer GRU Discriminative & Predictive MAE (`D` & `T` orders) | `Diffusion-TS`, `TimeBridge`, `FlowTS`, `PaD-TS`, `ImagenTime`, `Robust SBTS`, `TimeGAN`, `TimeVAE`, `KoVAE` | `FULLY` / `ALMOST` | Harmonize exact row counts (`3,685` Stocks, `19,735` Energy) & disable `Robust SBTS` reversal. |
| **`P02`** | **Rossmann / Airbnb / Berka** (entity-level mixed tables) | `ENTITY_HOLDOUT` (disjoint entities: 892/223, 8k/2k, 3.6k/900; prevents entity memorization) | `MLD-TS` (CatBoost + tsfresh), `LD-SR` (RF & LR), Dynamic `F/T/A/1-D1`, Daily `W1`, Sunday persistence, `MLE-TS` | `TabDiT`, `TabularARGN`, `REaLTabFormer`, `ClavaDDPM`, `RDBDiff`, `RelDiff`, `SDV-PAR` | `FULLY` / `ALMOST` | Run all models on `protocol/prepare.py` splits; never mix published Seq2Synth Table 15 aggregates. |
| **`P03`** | **CMAPSS / PTB-XL / Citi Bike / Walmart** (reference cohorts) | `NO_HOLDOUT_POPULATION` (fixed reference populations; tests in-population temporal & structural fidelity) | Dynamic `F/T/A/1-D1`, `MLD-TS`, `LD-SR`, `MLE-TS`, key-uniqueness & roster integrity | `TabularARGN`, `REaLTabFormer`, `ClavaDDPM`, `RDBDiff`, `TimeBridge` (CMAPSS continuous-only) | `FULLY` / `ALMOST` | Enforce canonical sort on Citi Bike/Walmart; use revised roster design on Walmart. |
| **`P04`** | **Electricity** ($168 \to 24$, 370 customers) | `CHRONOLOGICAL_SPLIT` (`[0,5713)` fit, `[5713,5833)` val, 7 rolling test starts; tests prospective multivariate forecasting) | Normalized CRPS, Sum CRPS, Median MAE, RMSE, negative-load clamp count | `CSDI`, `SSSD`, `TSDiff`, `TimeGrad`, Persistence (day/week) | `FULLY` / `ALMOST` | Fit scalers strictly on `[0, 5713)` (fix CSDI validation-period scaling leak). |
| **`P05`** | **Beijing Air Quality** ($W=96$, metadata-conditioned) | `STATION_MONTH_HOLDOUT` (460/58/58 disjoint station-months; tests unseen-month conditional synthesis) | J-FTSD (frozen CLTSP encoders), response-only FTSD, marginal $W_1$, same-hour corr, masked-missing diagnostics | `Time Weaver`, `CSDI`, `SSSD`, `WaveStitch` (if S4 builds) | `ALMOST` / `BLACK_BOX` | Document full-period station-mean fill vs. masked-missing physical scoring. |
| **`P06`** | *(Add any further shared pipelines discovered during audit, e.g., Stocks/ETTh1 conditional imputation/forecasting, MuJoCo, fMRI, Metro Traffic)* | ... | ... | ... | ... | ... |

---

## 6. Final Verification Checklist (Before Declaring Audit Complete)

Before returning the completed repository and reports, verify every item below:
- [ ] All **43 papers** in Section 2 (plus any newly discovered 2025–2026 papers) have a completed `papers/<paper_id>/audit.md`, `figures_paper.md`, `tables_paper/*.csv`, and BibTeX entry in `citations.bib`.
- [ ] Every paper's **split motivation** is explicitly documented and paired with a clear DISB adaptation decision.
- [ ] Every `(Paper, Dataset, Task)` experiment has a strict verdict (`FULLY_REPRODUCIBLE`, `ALMOST_SURELY_REPRODUCIBLE`, or `BLACK_BOX_AVOID`) backed by commit hashes, file paths, or failure logs.
- [ ] `02_shared_pipeline_overlap_table.md` clearly identifies every group of models sharing an identical pipeline so we maximize benchmark coverage per DISB training run.
- [ ] Every `FULLY_REPRODUCIBLE` pipeline in `pipelines/` has a verified `prepare_data.py`, `evaluate.py`, and `disb_adapter.py` ready to execute from scratch.
