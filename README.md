# `paper4_repro_bench`

Public target storage repository for the **Paper 4 Exhaustive Paper-by-Paper Audit, Reproducibility Classification & Shared-Pipeline Repository** (DISB — Direct–Inverse Schrödinger Bridge).

See [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md) for the complete audit protocol, master roster of 43+ papers, reproducibility classification criteria, and verification checklist.

## Audit Progress

| Category | Scope | Papers Audited | Key Packaged Pipelines / Findings |
| :--- | :--- | :---: | :--- |
| **A — Benchmarks & Evaluation Frameworks** | Papers 1–5 (`01_seq2synth`–`05_marathonts`) | **5 / 5** | Packaged **`P06_contsg_synth`** (`ConTSG-Bench` `Synth-U`/`Synth-M`, 10 baselines × 3 seeds) and **`P07_marathonts_open12`** (`MarathonTS` 12 open methods, Linux CUDA). Logged root-cause exclusions for `Seq2Synth` aggregates, `TSGBench`, `SynthCity`, `ConTSG-Bench` withheld real datasets, and 18 proprietary `MarathonTS` methods. |
| **B — Sequential & Multi-Relational Tabular Generators** | Papers 6–16 (`06_tabdit`–`16_sdv_par`) | **11 / 11** | Packaged **`P02_entity_mixed_holdout`** (`Rossmann`/`Airbnb`/`Berka` `ENTITY_HOLDOUT`, repaired `MLD-TS`/`LD-SR`/`MLE-TS` + dynamic metrics, 1 DISB run → up to 9 open baselines) and **`P03_reference_cohorts`** (`CMAPSS`/`PTB-XL`/`Citi Bike`/`Walmart` `NO_HOLDOUT_POPULATION` + `parent_verbatim_copy_alert`). Logged root-cause exclusions for `TabDiT` training (eval-only repo + `MLD-TS` label scrambling), `TimeAutoDiff` protocols (133 Jensen violations + asymmetric Forecasting MSE deflation), `DoppelGANger` (EOL TF 1.x + `aux_disc=False`), `RDBDiff`/`RelDiff` verbatim `dimension_tables` & `2K+SBM` identity collapse, `REaLTabFormer` date mirror-folding, `ClavaDDPM` PK leak, `RCTGAN` unconditioned critic, and `SDV-PAR` negative-slice & $\Delta t$-sorting bugs. |
| **C — Continuous / Conditioned Diffusion, GAN & VAE TS Models** | Papers 17–29 (`17_wavestitch`–`29_timevae_kovae`) | **13 / 13** | Packaged **`P01_uncond_ts_w24`** (`Stocks`/`ETTh1`/`Energy`/`Sines`/`fMRI`/`MuJoCo` dual legacy + leak-free chronological tracks, 1 DISB run → 9 baselines), **`P04_electricity_forecast`** (`168→24`, 370 customers, strictly `[0,5713)` scaler fixing CSDI/TSDiff leaks), and **`P05_airquality_cond_w96`** (`460/58/58` station-month holdout + physical/channel-collapse guards + leak-free proxy J-FTSD). Logged root-cause exclusions for `TimeDiT` (1-PDF stub contradicting itself on p. 31), `WaveStitchAR` + repo re-impls (zero guidance / ground-truth tail leak), `TW-SSSD`/Electricity/ECG/ResNet-1D TSTR (absent), `Diffusion-TS` 90% masking saturation (`75%`), `FlowTS` missing `engine/` + dead registers + Solar `331.05` vs `213`, `ImagenTime` `idx+1` MSE deflation, `ImagenI2R` `iterations=2` predictive bug, `TSDiff-Cond` KDDCup future-lag leak, `SSSD` 1-window Solar, `TimeGAN` `[::-1]` flip & `rv2` noise floor, `TimeVAE` raw-logit `>0.5`, and `KoVAE` unused `Ct_prior`. |
| **D — Time-Series Bridges & Schrödinger Bridge Literature** | Papers 30–39 (`30_timebridge`–`39_csbm`) + newly discovered #44 (`44_sbbts`) | **10 / 10 (+1)** | Integrated **`TimeBridge`** (`023a0aa9`, MIT) and **`Robust SBTS`** core (`b42c0d72`, no `LICENSE`) into **`P01_uncond_ts_w24`** (1 DISB run → **11 baselines**, plus optional patched **`SBBTS`** companion `a76cadea`) and `TimeBridge` as a continuous-only `CMAPSS` companion in **`P03_reference_cohorts`** (12 new `models/` pins, 81 CSVs; no `P08` warranted). Logged root-cause exclusions for `TimeBridge` 97.9% random stride-1 imputation + hidden `d_model=192`, `Robust SBTS` independent MinMax (`0.072` Energy `< 0.250` `rv2` floor) & `/ 2 * deltati`, `Nonparametric SBTS` `ESS→1.0` / float64 underflow & Table 3 apples-to-oranges MAE, `MSBM` independent-noise score cancellation & missing `zero_grad()`, `3MSBM` misaligned `BW` grid & impossible 1D `SWD≠W_2`, `MMtSBM` 3-branch split & global EB scaler leak, `DSB` `"168"` attention disabling, `IDBM`/`DSBM` reversed `σ` headers & broken `DBDSB_VP`, `IPMF` swapped Tables 2/7 & `torch.randperm` Identity, `CSBM` pre-fix `t==1` bug & Amazon NLL-vs-PPL Table 3, and `SBBTS` live-grad moving targets, missing inference causal mask & 0% TabICL code. |
| **E — Static Mixed-Type Tabular Boundary Works (Reference Only)** | Papers 40–43 (`40_tabpc`–`43_cdtd`) | **4 / 4** | Completed static-vs-temporal boundary, mixed-type codec, and metric audits (**78 CSVs**, 4 `models/` pins, `0` temporal overlap with `P01`–`P07`). Documented `TabPC` Theorem 2.1 (`C2ST (LR)` failure), `wNMIS`, `"naive"` vs `"original"` OneClass `α/β`, shallow `state_dict` early stopping & Val BPD train leak; traced root origin of `TabSyn`→`TabDiff`→`ClavaDDPM` `mle.py` (`y_valid` + col-0 `cmin/cmax`) & `micro`-AUC imputation bugs (`TabSyn` `'bin_class'` unmasked target leak; `TabDiff` `/4` vs `/7` gain inflation & broken `y_only` CFG); and logged `CDTD` `(B,B)` `WeightNetwork` broadcast, `X_gen` DCR scaler & `y_gen` RMSE distortion. |

## Repository Structure

```text
paper4_repro_bench/
├── README.md                                # How to reproduce every pipeline from scratch
├── AGENT_INSTRUCTIONS.md                    # Full audit protocol and master roster
├── citations.bib                            # Complete, verified BibTeX for all 44 audited papers (46 entries)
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
│   ├── P01_uncond_ts_w24/                   # Stocks / ETTh1 / Energy / Sines / fMRI / MuJoCo (legacy + clean)
│   ├── P02_entity_mixed_holdout/            # Rossmann / Airbnb / Berka ENTITY_HOLDOUT (repaired evaluator)
│   ├── P03_reference_cohorts/               # CMAPSS / PTB-XL / Citi Bike / Walmart NO_HOLDOUT_POPULATION
│   ├── P04_electricity_forecast/            # Electricity 168->24 (370 customers, strictly [0,5713) scaler)
│   ├── P05_airquality_cond_w96/             # Beijing Air Quality W=96 (460/58/58 station-month holdout)
│   ├── P06_contsg_synth/                    # ConTSG-Bench Synth-U & Synth-M (L=128 conditional)
│   └── P07_marathonts_open12/               # MarathonTS 9 hourly datasets (12 open methods, T=168 -> L=5040)
└── models/
    ├── contsg_bench/ .. synthcity_ref/      # Cat A (5 dirs)
    ├── tabularargn/ .. doppelganger/        # Cat B (11 dirs)
    ├── diffusion_ts/                        # Cat C: Diffusion-TS (MIT, canonical P01 template)
    ├── flowts/                              # Cat C: FlowTS core (MIT, missing engine/, P01)
    ├── pad_ts/                              # Cat C: PaD-TS (no LICENSE, P01)
    ├── imagentime/                          # Cat C: ImagenTime (CC BY-NC-SA 4.0 EDM, P01)
    ├── irregular_imagentime/                # Cat C: ImagenI2R (CC BY-NC-SA 4.0 EDM, P01/irregular)
    ├── timegan/                             # Cat C: TimeGAN (Apache-2.0, EOL TF 1.15 -> PyTorch port, P01)
    ├── timevae/                             # Cat C: TimeVAE (MIT, TF 2.15 + callback fix, P01)
    ├── kovae/                               # Cat C: KoVAE (no LICENSE, P01)
    ├── csdi/                                # Cat C: CSDI (MIT, P04/P05 + leak/max_seq_len fixes)
    ├── tsdiff/                              # Cat C: TSDiff (Apache-2.0, P04 univariate)
    ├── sssd/                                # Cat C: SSSD^S4 (MIT, P04 10x37 & P05 + 2-line cauchy_slow)
    ├── time_weaver/                         # Cat C: Time Weaver-CSDI (no root LICENSE, P05)
    ├── wavestitch/                          # Cat C: WaveStitch parallel (MIT, P05 + cauchy_slow & sqrt fix)
    ├── timedit/                             # Cat C: TimeDiT (1-PDF stub BLACK_BOX_AVOID)
    ├── timebridge/                          # Cat D: TimeBridge / TimeBridge-GP (MIT, P01 & P03 CMAPSS cont-only)
    ├── robust_sbts/                         # Cat D: Robust SBTS core (no LICENSE, P01 + [::-1] disabled)
    ├── nonparametric_sbts/ .. csbm/, sbbts/ # Cat D: 10 SB theory / multi-marginal / discrete-SB / SBBTS pins
    └── tabpc/, tabdiff/, tabsyn/, cdtd/     # Cat E: 4 static mixed-type tabular boundary reference pins (0 P01-P07 overlap)
```

## Quick Local Smoke Verification (CPU / macOS & Linux)

Each packaged pipeline includes an offline `--smoke-synthetic` fixture mode and adapter `--self-test` so you can verify data preparation, split isolation, DISB packing/decoding, and repaired canonical evaluators locally without multi-GB downloads or GPU hardware:

```bash
# P01_uncond_ts_w24 (Stocks / ETTh1 / Energy / Sines / fMRI / MuJoCo)
python3 pipelines/P01_uncond_ts_w24/disb_adapter.py --self-test
python3 pipelines/P01_uncond_ts_w24/prepare_data.py --dataset energy --track clean_chronological --out-dir /tmp/p01_smoke --smoke-synthetic

# P02_entity_mixed_holdout (Rossmann / Airbnb / Berka ENTITY_HOLDOUT)
python3 pipelines/P02_entity_mixed_holdout/disb_adapter.py --self-test
python3 pipelines/P02_entity_mixed_holdout/prepare_data.py --dataset rossmann --out-dir /tmp/p02_smoke --smoke-synthetic

# P03_reference_cohorts (CMAPSS / PTB-XL / Citi Bike / Walmart)
python3 pipelines/P03_reference_cohorts/disb_adapter.py --self-test
python3 pipelines/P03_reference_cohorts/prepare_data.py --dataset ptbxl --out-dir /tmp/p03_smoke --smoke-synthetic

# P04_electricity_forecast (Electricity 168->24, strictly [0,5713) scaler)
python3 pipelines/P04_electricity_forecast/disb_adapter.py --self-test
python3 pipelines/P04_electricity_forecast/prepare_data.py --out-dir /tmp/p04_smoke --smoke-synthetic

# P05_airquality_cond_w96 (Beijing Air Quality 460/58/58 station-month holdout)
python3 pipelines/P05_airquality_cond_w96/disb_adapter.py --self-test
python3 pipelines/P05_airquality_cond_w96/prepare_data.py --out-dir /tmp/p05_smoke --smoke-synthetic

# P06_contsg_synth (Synth-U & Synth-M conditional TSG)
python3 pipelines/P06_contsg_synth/disb_adapter.py --self-test
python3 pipelines/P06_contsg_synth/prepare_data.py --dataset synth-u --out-dir /tmp/p06_smoke --smoke-synthetic

# P07_marathonts_open12 (Chronological triple-168h embargo long series)
python3 pipelines/P07_marathonts_open12/disb_adapter.py --self-test
python3 pipelines/P07_marathonts_open12/prepare_data.py --dataset ett --out-dir /tmp/p07_smoke --smoke-synthetic
```

> Full training/sampling of upstream PyTorch/PyG/TensorFlow baselines on `P01`–`P07` requires a Linux CUDA GPU (note that `RDBDiff` and `RelDiff` require compiled `pyg-lib`, `RGCLD`/`ImagenTime`/`ImagenI2R`/`KoVAE` hardcode CUDA unless patched, `TimeGAN` upstream pins EOL TF 1.15, and native macOS execution of `MarathonTS` silently switches GBDT to `sklearn.HistGradientBoosting` dropping task `ms_h24`). Pure-PyTorch conjugate-symmetric `cauchy_slow` avoids CUDA C++ S4 Cauchy builds for both `SSSD^S4` and `WaveStitch`, and omitting `pykeops` triggers pure-PyTorch `cauchy_naive` in `TSDiff`.
