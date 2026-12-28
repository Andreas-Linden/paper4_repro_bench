# Figures Extracted from MarathonTS (`arXiv:2611.18190v1`)

> **Stage 1 (Paper-Only Extraction)** — Every figure in `2611.18190v1.pdf` and `tex_src/figures/` was inspected visually via PDF rendering and cross-referenced against the LaTeX captions and prose.
>
> **Important Structural Notes:**
> 1. **Total numbered figures:** **17** (`Figure 1` through `Figure 17`: Figures 1–11 in the main body, Figures 12–17 in Appendix N).
> 2. **Filename vs. rendered number mismatch:** The source PDFs in `tex_src/figures/` are named `fig01`–`fig18` (with **no `fig07`**), and they are inserted out of filename order in the paper (e.g., `fig04_data_preprocessing.pdf` renders as **Figure 1**; `fig01_architecture.pdf` renders as **Figure 12**). Furthermore, `fig14_hypotheses_map.pdf` (rendered as **Figure 10**) contains a legacy internal footnote referring to `"Fig. 12"` and `"Fig. 8"` (its source filenames `fig12` and `fig08`) instead of the rendered **Figure 6** and **Figure 4**.
> 3. **Unnumbered graphics:** `zypl_logo_dark.pdf` is used solely as a cover-page header logo in `main.tex` (p. 1). An unnumbered 8-column visual stat banner ("MarathonTS at a glance") appears on p. 1 via `tabularx` in `sections/00_abstract.tex`.
> 4. **Nature of figures (zero empirical result plots):** None of the 17 figures are empirical result charts (no bar plots, line curves, scatter plots, or CD diagrams). All 17 figures are pipeline/architecture/protocol schematics and structured visual reference tables; all empirical findings are reported in Tables 4–5, 10, 14–17, 19–20, 22 and prose in Section 8 and Appendices D–O. However, visual inspection of the PDF diagrams reveals several concrete implementation details (exact file names, module names, config paths, clipping rules, and optional generators) not explicitly stated in the prose.

---

## Summary Mapping (Rendered Figure Number ↔ Source Filename)

| Rendered Fig | PDF Page | Section | LaTeX Label | Source File | Type |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Figure 1** | p. 7 | Sec 3.3 | `fig:preprocessing` | `fig04_data_preprocessing.pdf` | Data & leakage-boundary flowchart |
| **Figure 2** | p. 8 | Sec 3.3 | `fig:split` | `fig05_temporal_split.pdf` | To-scale chronological split schematic |
| **Figure 3** | p. 9 | Sec 3.4 | `fig:vae` | `fig06_pool_generator_vae.pdf` | $\beta$-VAE training & sampling diagram |
| **Figure 4** | p. 11 | Sec 4 | `fig:methods` | `fig08_method_family.pdf` | Complete taxonomy of 30 methods (Groups A, B, C) |
| **Figure 5** | p. 12 | Sec 4.3 | `fig:long` | `fig09_long_generators.pdf` | Long-series generator workflows (Group C) |
| **Figure 6** | p. 13 | Sec 5.1 | `fig:fidelity` | `fig12_fidelity_evaluation.pdf` | Fidelity evaluation protocol & 12 metric groups |
| **Figure 7** | p. 15 | Sec 5.2 | `fig:utility` | `fig10_utility_pipeline.pdf` | TSTR vs. TRTR utility pipeline |
| **Figure 8** | p. 16 | Sec 5.2 | `fig:tasks` | `fig11_tasks_models.pdf` | Visual matrix of 14 downstream tasks & 3 models |
| **Figure 9** | p. 17 | Sec 6 | `fig:stats` | `fig13_statistical_pipeline.pdf` | Statistical analysis & confirmatory pipeline |
| **Figure 10** | p. 18 | Sec 6 | `fig:rq` | `fig14_hypotheses_map.pdf` | Visual table of RQ0–RQ9 & confirmatory C1–C4 |
| **Figure 11** | p. 24 | Sec 7 | `fig:pipeline` | `fig02_stage_pipeline.pdf` | End-to-end 8-stage software pipeline |
| **Figure 12** | p. 46 | App N | `fig:architecture` | `fig01_architecture.pdf` | Layered software architecture |
| **Figure 13** | p. 47 | App N | `fig:environments` | `fig03_environments.pdf` | Isolated Python/Docker/Colab environments |
| **Figure 14** | p. 47 | App N | `fig:fingerprints` | `fig15_incremental_recompute.pdf` | Dependency DAG of `unit_fp` fingerprints |
| **Figure 15** | p. 48 | App N | `fig:artifacts` | `fig16_artifact_layout.pdf` | On-disk Parquet artifact directory tree |
| **Figure 16** | p. 49 | App N | `fig:profiles` | `fig17_profiles.pdf` | Visual comparison table of `min` / `mid` / `max` profiles |
| **Figure 17** | p. 49 | App N | `fig:extensibility` | `fig18_extensibility.pdf` | Plugin registry & extension points table |

---

## Detailed Figure-by-Figure Extraction

### Figure 1 (`fig04_data_preprocessing.pdf`, p. 7, Sec 3.3, `fig:preprocessing`)
- **Caption:** *"From raw files to model inputs. Each dataset becomes one hourly univariate series. The series is split in time with embargoes. All statistics (scaler, window length, number of windows, task thresholds) are fitted on the training split only. The series is then encoded as three channels in $[0, 1]$ and cut into windows (red box: the leakage boundary)."*
- **Axes / Structure:** Top-down directed flowchart with color-coded nodes (blue: raw/processing, red-bordered box: train-only leakage boundary, pink: fidelity references, green: utility test rows, orange: training/early-stopping windows, yellow: reference statistics, dashed grey: metadata file).
- **Exact Values & Details Read from Visual Inspection:**
  1. Input: `9 public datasets` (`ETTh1 · Electricity · Household · PJM · Beijing PM2.5 · Jena · Metro · Bike · Bitcoin`; `CSV / TXT; 1 min – 1 h`).
  2. `raw`: `lossless CSV -> Parquet (float64, all columns); original removed only after row-count check`.
  3. `Univariate hourly series`: `hourly mean (Electricity, Household, Jena) · last log-price (Bitcoin) · as is (others)`.
  4. `Gaps`: `interpolate <= 6 h; longer stay NaN (windows with NaN are dropped)`.
  5. `Length`: `last max_points points (min: 10 000; max: full series)`.
  6. `Temporal split with embargo 168 h`: `train | val | OOT = 50/25/25 (min) · 60/20/20 (max)`. Branches off real-unit `fidelity references (val primary · train, OOT; real units)` and `utility test rows (val, OOT)`.
  7. **Red box (`Fit on train only`)**: `min-max scaler lo, hi · T = 168 · K = round(n_train / T) · N = max(300, 2K) · stride s ≈ (n_train - T)/5000 · task thresholds (target_params.json)`.
  8. Metadata output `<ds>.meta.parquet`: `lo, hi, T, K, N, s, boundaries, data_key = hash(split, max_points, T)`.
  9. `Channels (L, 3) in [0, 1]`: channel `0: (x - lo)/(hi - lo)`, channels `1, 2: (sin + 1)/2, (cos + 1)/2 of hour-of-week (168)`.
  10. `Windows (n, T, 3), stride s`: `train core | embargo (168 rows) | holdout (last 10%)` → feeds `generator training (core windows)` and `early stopping (holdout windows)`; separate `reference statistics (full train)` branch.
- **Scientific Claim:** All data-dependent scalers, window parameters, pool sizes, strides, and downstream task thresholds are strictly confined inside the train-only leakage boundary before any evaluation split (`val`, `OOT`) is touched.

### Figure 2 (`fig05_temporal_split.pdf`, p. 8, Sec 3.3, `fig:split`)
- **Caption:** *"Temporal split (profile `min`, drawn to scale). Hatched bars are embargo gaps of 168 h, wide enough to cover every label horizon $h \le 168$ and the longest feature lag (168). Inside train, the last 10% is held out to stop generator training early. Every statistic the methods may use comes from train. Val is the primary fidelity reference; train and OOT are also references. Val and OOT are the utility test sets."*
- **Axes / Structure:** Horizontal timeline (`time (hours)`) drawn to scale for profile `min`, with two stacked horizontal bars: top bar `split` (`train`, `val`, `OOT` separated by hatched 168 h embargoes) and bottom bar `inside train` (`core — generator training windows`, hatched `embargo (168)`, `holdout (last 10%): early stopping`).
- **Exact Numeric Values Read from Diagram:**
  - Bottom annotation: `profile min: n = 9 664 hourly points, train 5 000, val = OOT = 2 332 (to scale)`. Note arithmetic: $5{,}000 + 168 + 2{,}332 + 168 + 2{,}332 = 10{,}000$ total truncated hours, with $10{,}000 - 2 \times 168 = 9{,}664$ usable non-embargo hourly points.
  - Split proportions: `train (50%)`, `embargo 168 h`, `val (25%)`, `embargo 168 h`, `OOT (25%)`.
  - Role annotations:
    - `train`: `scaler lo/hi · T, K, N · task thresholds · reference statistics · TRTR training · fidelity '@train'`.
    - `val`: `fidelity reference (primary) · utility test (val)`.
    - `OOT`: `utility test (OOT) · fidelity '@oot' · 'real' reference (RQ0)`.
- **Scientific Claim:** Triple 168-hour embargoes (two outer, one inner) strictly prevent feature-lag or label-horizon leakage across splits and window overlap between core training and early-stopping holdout.

### Figure 3 (`fig06_pool_generator_vae.pdf`, p. 9, Sec 3.4, `fig:vae`)
- **Caption:** *"The window-pool generator. A convolutional $\beta$-VAE is trained on core training windows and stopped early on the holdout loss. After training, $N$ windows are sampled from a shrunk prior and written to disk as the pool that every same-pool method shares."*
- **Exact Implementation Details Read from Diagram:**
  - Exact model stack: `β-VAE (tsgm vae_conv5 + BetaVAE)` (names the specific TSGM architecture `vae_conv5`).
  - Input: `train core windows (n <= 5000, T, 3)`.
  - Architecture: `Conv encoder -> μ, log σ² (latent 16)` → reparameterisation `z = μ + σ·ε` → `Conv decoder -> (T, 3)`.
  - Objective & training: `loss = reconstruction + β·KL`, `β = 2 · Adam 1e-3 · batch 64`.
  - Early stopping: `Early stopping after every epoch`, **`holdout loss with z = μ`** (deterministic encoder mean on holdout!), `epochs 1–150 ignored (min_epochs)`, `patience 50 · <= 400 epochs · keep best weights`.
  - Storage path: `generators/<ds>/tsgm_vae/replica<r> (min) · seed<k> (mid, max)`.
  - Sampling (per seed): `z ~ 0.5 · N(0, I) -> decoder`, **`NaN -> 0.5, clip to [0, 1]`** (post-processing clamp not noted in prose!).
  - Pool output: `pool (N, T, 3)`, `N = max(300, 2K)`, stored at `pools/<ds>/tsgm_vae/seed<k>`.
  - Callout note (`pool_train_replicas`): `min: 1 model / dataset; mid, max: 1 model per seed. Seeds always change sampling. Fit and sampling have separate fingerprints: new N re-samples without re-training.`
- **Scientific Claim:** Separating pool generation from assembly guarantees all assemblers on a pool read identical windows per `(dataset, seed)`.

### Figure 4 (`fig08_method_family.pdf`, p. 11, Sec 4, `fig:methods`)
- **Caption:** *"The compared methods. Groups A and B take windows from the same pool, so they differ only in which windows they pick, in what order, and how seams are handled. Group C generates long series directly. Every method returns one series of length $K \cdot T$ per (dataset, seed)."*
- **Exact Contents Read from Diagram:**
  - Pool source: `pool of N windows: VAE (vae_) or zEDGE (zedge_) (shared per dataset × seed)`.
  - **Group A (`Selection and order (same pool) — on each pool`)**: lists 10 entries: `<pool>_zseries` (proprietary; black box), `<pool>_rand` (control), `<pool>_rand_b` (second random order, noise estimate in `mid`/`max` — NOT in `min`), `<pool>_greedy`, `<pool>_atsp` (LKH, cheapest K-run), `<pool>_pctsp` (OR-Tools), `<pool>_mbb` (Gaussian kernel of jump), `<pool>_knn` (weights $\propto 1/\text{rank}$, $k=\sqrt{N}$), `<pool>_quilting` (overlap error + min-error cut), `<pool>_herding` (MMD to train windows).
  - **Group B (`Seam joiners on the zseries path — 3 joiners`)**: `crossfade` (Hann-window blend), `wsola` (shift $\le 12$ to best correlation, then blend), `quilt` (cut at minimum-difference point); footnote: `overlap 12 points; <pool>_zseries_{xfade,wsola,quilt}; max: over every assembler but random`.
  - **Group C (`Long-series generators (no pool) — 6 methods`)**: `diffusion_ts`, `chronos` (`Chronos-T5-small`, context 512), `timesfm` (`TimesFM 3.0`, median forecast, all train), `timestral` (`Timestral 209M`, median forecast, all train), `zedge_ts_long` (block inpainting, proprietary), `zedge_ts_ar` (autoregressive, proprietary).
  - **Reference (not a method)**: `real` (`OOT series (fidelity reference); real-train model (TRTR)`).
  - Output schema: `(A + B) on each pool + C × 10 seeds × 9 datasets -> one series per unit, length K·T; real units + hour-of-week, window / piece id, seam flag`.
- **Scientific Claim:** Unified taxonomy comparing window-pool assembly (with controlled selection/order/seam axes) against direct long-series generation under identical output length and format.

### Figure 5 (`fig09_long_generators.pdf`, p. 12, Sec 4.3, `fig:long`)
- **Caption:** *"The baselines that generate long series directly. Diffusion-TS grows the series by autoregressive infilling: each new window takes the last $T/2$ generated values as known context and fills in the rest. Chronos samples continuations of the end of the training series in chunks of 64 points. TimesFM and Timestral give their median forecast of the $K \cdot T$ steps after train, with the whole train as context (up to the model's limit). zEDGE\_TS builds a sequence of latent vectors in blocks (`zedge_ts_long`) or one vector at a time (`zedge_ts_ar`) and decodes it into overlapping windows. Boundaries between chunks or blocks count as seams in the seam metrics."*
- **Exact Implementation Details Read from Diagram:**
  - **Chronos (`amazon/chronos-t5-small; max: t5-base, zero-shot`)**: `Load once per process (load time recorded as fit_wall_s)` → `Context: last 512 train values (real units)` → loop: `Sample next 64 points (1 sample path); append; context = last 512 points` until `length >= K·T`.
  - **TimesFM 3.0 · Timestral 209M (`zero-shot, package defaults`)**: `Context: the whole train split (limits 15 360 / 32 768 steps)` → `Median forecast of K·T steps; TimesFM: one pass · Timestral: blocks of 1024, median fed back; no sampling: the same series on every seed`.
  - **zEDGE\_TS (`zypl.ai, proprietary; one model per dataset`)**: `zedge_ts_long` (blocks of 12 latent vectors, each inpainted from last 3 of previous block) and `zedge_ts_ar` (one latent vector at a time, conditioned on preceding 11) → `Decode every latent vector to a window; windows overlap by T/2, cosine crossfade`.
  - **Diffusion-TS (`official code, Config/etth.yaml with window T`)**: Explicitly identifies **`Config/etth.yaml`** from the official Diffusion-TS codebase! `Fit on train core windows (T, 3); official recipe: warm-up + plateau lr, batch 128 × 2, EMA, early stopping on holdout; min/mid: one model per dataset; max: per seed` → `Window 1: calendar channels imposed (hour-of-week from a random start per seed), value channel sampled by infill (DDIM, 50 steps)` → loop `Window m + 1: first c = T/2 values = last c of the series (known), calendar continues; infill the remaining T/2` until `length >= K·T`.
  - Calendar footnote: `Chronos, TimesFM, Timestral: calendar continues from the end of train. Diffusion-TS, pool generators and zEDGE_TS: calendar is part of the window (generated by the pool generators and zEDGE_TS, imposed for Diffusion-TS).`
  - Final output: `series K·T (truncated); chunk boundaries = seams for F5 metrics`.
- **Scientific Claim:** Documents exact conditioning, chunking, calendar handling, and seam-boundary definitions across all 6 long-series generators.

### Figure 6 (`fig12_fidelity_evaluation.pdf`, p. 13, Sec 5.1, `fig:fidelity`)
- **Caption:** *"Fidelity evaluation. Every generated series, the real OOT series (real-versus-real reference), and length-matched truncations of the generated series are scored by the same code against three real references: val (primary), train and OOT (the real OOT series against val and train). The metrics are organised in 12 groups (83 metrics); memorisation (F10) is computed once, against train."*
- **Exact Details Read from Diagram:**
  - Series under test: `method m, seed k (length K·T)`, `m@len: first len(OOT) points (seed 0; equal-length comparison)`, and `real: OOT series (seed 0; real-vs-real, RQ0; not scored against OOT)`.
  - Real references: `val — primary reference (no suffix)`, `train — '@train' (fit to training data)`, `OOT — '@oot' (generalisation under drift)`.
  - Compute note: `fidelity(series, reference): same code for every method; pairwise distances, GRU in torch (GPU)`.
  - Embedded summary table of F1–F12 (`12 registered metric groups, 83 metrics × 3 references`). Note minor diagram-vs-Table-9 text discrepancy in F2: diagram reads `Δ_k distributions (k = 1, 6, 24, h, 168)`, whereas Table 9 specifies `k ∈ {1, 6, 24, 168}` plus Wasserstein-1 of $\Delta_{24}$ (5 metrics total).
  - Storage: `fidelity/<ds>/<m>/seed<k>: one row per unit + ORIENT (orientation)`.
- **Scientific Claim:** Unified whole-series fidelity scoring against three temporal references plus length-matched real-vs-real reference.

### Figure 7 (`fig10_utility_pipeline.pdf`, p. 15, Sec 5.2, `fig:utility`)
- **Caption:** *"Utility protocol. Features and labels are computed separately on each series: real train, the synthetic series, and the real test parts. Thresholds are frozen on real train. Each model is trained either on real train (TRTR) or on the synthetic series only (TSTR) and evaluated on the same real val and OOT rows. Synthetic data never enters a test set."*
- **Exact Implementation Details Read from Diagram:**
  - `make_xy — computed on each series separately (no lags across series)`:
    - Features (11): `x_t`, `x_t - x_{t-l}` for `l ∈ {1, 2, 3, 6, 12, 24, 48, 168}`, `sin/cos hour-of-week`.
    - Labels: 14 tasks (`U2.1–U2.9`), kinds `clf · mc · reg · qreg · ms · vol`, using frozen `target_params.json` thresholds from real train.
  - `Models (fixed configs, model_configs.json)`:
    - `linear (PyTorch, L-BFGS / ridge)` — note linear models are implemented in **PyTorch**!
    - `MLP 64->32 (PyTorch)`
    - `GBDT (XGBoost)`
    - `standardisation fitted on own training set`.
  - Regimes: `Regime R — TRTR (pseudo-method real, once per seed)` vs. `Regime S — TSTR (every method, every seed)`. Both evaluated on identical real `val` and `OOT` rows.
  - `Prior correction (clf, mc)`: $P(c \mid x) \propto P_{\mathrm{balanced}}(c \mid x) \cdot \mathrm{share}_{\mathrm{train}}(c)$.
  - Metrics listed verbatim per task type; stored at `utility/<ds>/<m>/seed<k>/{metrics, predictions, models}`.
- **Scientific Claim:** Strictly leak-free TSTR vs. TRTR comparison on identical real `val` and `OOT` test rows with train-frozen thresholds and calibration-preserving prior correction.

### Figure 8 (`fig11_tasks_models.pdf`, p. 16, Sec 5.2, `fig:tasks`)
- **Caption:** *"The 14 downstream tasks (U2.1–U2.9) and the models trained on each. All tasks use the same 11 features. Labels are functions of the series, with thresholds frozen on real train."*
- **Visual Table Contents (Exact Task Identifiers & Model Coverage Read from Diagram):**

| ID | Exact task name(s) | kind | h (hours) | target | model output | linear | MLP | GBDT |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| U2.1 | `clf_up_h24_q90` | `clf` | `24` | $\Delta_{24} > q_{0.90}$ | $P(y=1)$ | ✓ | ✓ | ✓ |
| U2.2 | `clf_up_h{1,6,168}_q90` | `clf` | `1, 6, 168` | other horizons | $P(y=1)$ | ✓ | ✓ (max) | ✓ |
| U2.3 | `clf_up_h24_q{95,99}` | `clf` | `24` | rare events | $P(y=1)$ | ✓ | ✓ (max) | ✓ |
| U2.4 | `clf_down_h24_q10` | `clf` | `24` | $\Delta_{24} < q_{0.10}$ | $P(y=1)$ | ✓ | ✓ (max) | ✓ |
| U2.5 | `mc3_h24` | `mc` | `24` | down / neutral / up | 3 probs | ✓ | ✓ (max) | ✓ |
| U2.6 | `reg_h{1,24,168}` | `reg` | `1, 24, 168` | value $x_{t+h}$ | scalar | ✓ | ✓ (max) | ✓ |
| U2.7 | `qreg_h24` | `qreg` | `24` | quantiles 0.1, 0.5, 0.9 | 3 values | ✓ | ✓ (max) | ✓ |
| U2.8 | `ms_h24` | `ms` | `1…24` | path $x_{t+1:t+24}$ | 24 values | ✓ | ✓ (max) | ✓ |
| U2.9 | `vol_h24` | `vol` | `24` | std of next 24 changes | scalar | ✓ | ✓ (max) | ✓ |

- **Scientific Claim:** Enumerates the exact 14 task slugs, target definitions, output dimensionalities, and profile-dependent model coverage (`MLP` restricted to `U2.1` in `min`/`mid`, giving $14 \times 2 + 1 = 29$ task-model pairs × 2 splits = **58 utility units**).

### Figure 9 (`fig13_statistical_pipeline.pdf`, p. 17, Sec 6, `fig:stats`)
- **Caption:** *"From benchmark tables to conclusions. The long-format tables feed three analyses applied to every method: a ranking of every method in every slice, paired comparisons A vs B measured in units of an empirical noise level, and associations across methods. A pre-specified confirmatory family (C1–C4) is corrected jointly."*
- **Exact Details Read from Diagram:**
  - Inputs: `tables/{timing, fidelity, utility}` → reshaped to `Long format: (dataset, seed, unit, method, value)`.
  - Branch 1 (`Ranking (RQ1)`): per `(dataset, seed)` leaf ranks → equal-weight hierarchy `leaf -> group -> criterion × slice -> domain -> ranking`; 4 rankings (`fidelity val+OOT | train × utility clf | reg`); privacy & cost separately + optional cost as third domain + Pareto; two-level bootstrap of ranks (`CI, P(first), P(top 3)`), Friedman, Wilcoxon+Holm vs best (tier), Kendall's $\tau$ between slices, Dirichlet weights, noise-pair check.
  - Branch 2 (`Associations (RQ0c–d, RQ4, RQ7, RQ8c, RQ9c)`): Friedman per metric (discriminative?), within-dataset Spearman $\rho$ across methods (`metric <-> metric`, `fidelity <-> utility`, `descriptor <-> effect`) → median $\rho$, Wilcoxon over datasets, BH.
  - Branch 3 (`Paired comparisons A vs B (RQ0a, RQ2, RQ3, RQ5a, RQ8b, RQ9b)`): Noise margin (`same pool: median |vae_rand - vae_rand_b| (min: |vae_rand(k) - vae_rand(k+1)|)`; `independently trained A: median |A(k) - A(k+1)|`) → `d = orientation · (A - B)` on matching seeds → per-dataset (10 seeds: two one-sided Wilcoxon $\alpha/2$, TOST $\pm$noise, Hodges–Lehmann) and global (9 datasets: $d/\text{noise}$ → Wilcoxon, sign, t-test, TOST $\pm 1$, two-level bootstrap CI, BH within question) → Verdict `{better, worse, same, inconclusive}`.
  - Branch 4 (`Confirmatory family C1–C4`, red-bordered box): U2.1 AUC & U2.6 ($h=24$) MASE, TSTR, linear, OOT; joint Holm over 10 tests.
  - Outputs: `reports/{OVERALL.md, LEADERBOARD.md, METRIC_VALUES.md, REPORT.md}` and `tables/{overall/, leaderboard/, metric_values/, hypotheses/RQ*, confirmatory.parquet}`.
- **Scientific Claim:** Decoupled, reproducible, pre-specified statistical inference pipeline operating exclusively on published Parquet result tables.

### Figure 10 (`fig14_hypotheses_map.pdf`, p. 18, Sec 6, `fig:rq`)
- **Caption:** *"The research questions of the benchmark. RQ0 validates the benchmark itself, RQ1 ranks every method in every slice, RQ2–RQ9 compare families of methods and properties of the synthetic data. C1–C4 (red) form the pre-specified confirmatory family."*
- **Visual Table Contents Read from Diagram:** Maps all 10 research questions (`RQ0`–`RQ9`) plus `C1–C4` with columns `id`, `question`, `evidence`, `analysis / compared with`, `note`:
  - `RQ0`: benchmark validity (`all F (3 references), TSTR`; `rand vs rand_b (mid, max); real; Friedman`).
  - `RQ1`: ranking of every method in every slice (`all leaves: F × reference, U × split, cost`; `all methods`; `leaderboard`).
  - `RQ2`: assembly vs long-series (`F (val, OOT), TSTR all tasks`; `long gen. vs rand, assembly median`).
  - `RQ3`: inside assembly (`F (val, OOT), TSTR all tasks`; `vs random path; seam-processing contrasts`).
  - `RQ4`: fidelity predicts utility (`F (3 references) <-> transfer ratio`; `Spearman across methods`).
  - `RQ5`: gap to real, stability, decision transfer (`TSTR / TRTR, U6`; `real (TRTR); Kendall τ`; `(c) max only`). Note diagram mentions `U6` (decision-transfer grid in `max`).
  - `RQ6`: speed & cost (`time, memory`; `all methods`).
  - `RQ7`: moderators (`dataset descriptors`; `effects of RQ2, RQ3`; `explor.`).
  - `RQ8`: class balance (`F8.1, F11; TSTR ECE`; `vs random path; long gen. vs assembly median`).
  - `RQ9`: extremes (`F1 tails, F2.4, F7.4, F12; extreme error, rare PR AUC`; `vs random path; long gen. vs assembly median`).
  - `C1–C4` (red): confirmatory (`U2.1 AUC, U2.6 MASE (TSTR, linear, OOT)`; `Friedman; assembly median; contrasts`; `confirm.`).
  - *Minor internal diagram typo noted:* Footnote states `F = fidelity metric groups (Fig. 12); A, B, C = method groups of Fig. 8` — referring to source filenames `fig12` and `fig08` rather than rendered Figures 6 and 4.
- **Scientific Claim:** Complete pre-specified mapping from benchmark questions to evidence slices and multiple-testing families.

### Figure 11 (`fig02_stage_pipeline.pdf`, p. 24, Sec 7, `fig:pipeline`)
- **Caption:** *"The benchmark pipeline. Stages run in order. Each one writes its outputs (right) and can run in its own software environment (left). Task thresholds are fixed once on the real training split, committed to the repository, and only read at run time (dashed)."*
- **Exact Stage & Environment Details Read from Diagram:**
  - `0 · raw` (`env: base`) → `data/raw/<ds>/*.parquet`
  - `1 · prepare` (`env: base`) → `data/processed/<profile>/<ds>.parquet + .meta.parquet (data_key)`
  - `1a · targets (manual, once)` → `propose task thresholds on train -> committed target_params.json` (dashed arrow to Stage `5 · utility`)
  - `2 · pools` (`env: tsgm / sdv (TensorFlow, no torch)`) → `pools/<ds>/<gen>/seed<k>`, `generators/ (weights)`
  - `3 · generate` (`env: core (+ diffusion_ts, chronos, timesfm, timestral)`) → `series/, records/ (time, memory, hardware)`
  - `4 · fidelity` (`env: core`) → `fidelity/<ds>/<method>/seed<k>`
  - `5 · utility` (`env: core`) → `labels/, utility/.../metrics, predictions, models`
  - `6 · collect` (`env: core`) → `tables/*.parquet, config.json, hardware`
  - `7 · hypotheses` (`env: core (CPU)`) → `reports/*.md`, `overall/, leaderboard/, metric_values/, hypotheses/RQ*, confirmatory`
- **Scientific Claim:** Modular 8-stage execution architecture with Parquet-only handoffs and committed train-only task thresholds.

### Figure 12 (`fig01_architecture.pdf`, p. 46, App N, `fig:architecture`)
- **Caption:** *"Layered architecture of the benchmark. The `bench` package runs the pipeline stages and finds every component by name in a registry. The official Diffusion-TS code sits underneath it. All stages exchange data only through Parquet files in `data/` and `artifacts/`. The `hypotheses` package reads the collected tables and tests the hypotheses."*
- **Exact Software Details Read from Diagram:**
  - `Execution` (3 ways): `Docker (bench (PyTorch) · tsgm (TF))`, `Colab notebooks (01_data ... 07_hypotheses)`, `envs/ (base · core · tsgm · sdv · diffusion_ts · chronos · timesfm · timestral)`.
  - `bench: infra`: `run.py`, `config.py`, `registry.py` (`10 name registries`), `storage.py · load.py`, `timing.py`.
  - `bench: stages`: `datasets.py`, `data.py`, `tasks.py`, `generators/` (**notes `pool: tsgm_vae, sdv_par, real_windows`**, `long: diffusion_ts, chronos, timesfm, timestral`), `assemblers.py`, `joiners.py` (`10 assemblers, 3 seam joiners`), `methods.py`, `fidelity.py`, `utility.py`, `models.py`.
  - `Libraries`: `external/Diffusion-TS (official code, pinned commit)`, `PyTorch · XGBoost · scikit-learn · statsmodels · OR-Tools · elkai · tsgm · Chronos · TimesFM · Timestral`.
  - `Storage`: `Parquet (zstd)`, `data/` and `artifacts/<profile>/`.
  - `hypotheses`: `overall.py`, `leaderboard.py`, `metric_values.py`, `questions.py`, `catalog.py`, `engine.py · stats.py`, `reports/`.
- **Scientific Claim:** Clean separation between benchmark execution (`bench`), external dependencies, Parquet storage, and CPU-only statistical analysis (`hypotheses`).

### Figure 13 (`fig03_environments.pdf`, p. 47, App N, `fig:environments`)
- **Caption:** *"Isolation of conflicting dependencies. The VAE pool generator runs in a TensorFlow environment without PyTorch. Diffusion-TS, Chronos, TimesFM and Timestral each run in their own PyTorch environment, and assembly, evaluation and the statistics in a common core environment that never imports TensorFlow. The only link between the environments is the Parquet files they write."*
- **Exact Package Versions & CLI Commands Read from Diagram:**
  - `env base`: `numpy, scipy, pandas, pyarrow` (`raw · prepare`).
  - `env tsgm (Docker target tsgm, Colab 02_pools)`: `TensorFlow + Keras 3 + tsgm 0.1.0, no torch`; CLI `pools --pool-generators tsgm_vae`.
  - `env sdv (optional)`: CLI `pools --pool-generators sdv_par`.
  - `env core (Docker target bench, Colab 03–07)`: `PyTorch (CUDA or CPU), scikit-learn, XGBoost, statsmodels, OR-Tools, elkai`, with optional overlays: `+ diffusion_ts (einops, repo code)`, `+ chronos (chronos-forecasting)`, `+ timesfm (timesfm 3.0.2)`, `+ timestral (timestral)`; CLIs `generate --methods {diffusion_ts, chronos, timesfm, timestral}`.
  - Note: `TensorFlow is never imported in env core; a generator whose modules are missing is skipped with a hint, not an error (run_in_env in Colab).`
- **Scientific Claim:** Dependency isolation prevents TensorFlow/PyTorch and foundation-model version conflicts while preserving exact Parquet interoperability.

### Figure 14 (`fig15_incremental_recompute.pdf`, p. 47, App N, `fig:fingerprints`)
- **Caption:** *"Dependency graph of unit fingerprints. Each unit of work stores a hash of its inputs, its own settings, the relevant configuration files, and the fingerprints of the units it depends on. When a setting changes, only the units downstream of it are recomputed."*
- **Exact DAG Nodes Read from Diagram:**
  - `processed data (data_key: split, max_points, T)` → `training windows (max_windows, holdout_frac)`, `pretrained load`, `labels` (with `target_params*.json`).
  - `training windows` → `pool generator fit (VAE weights)` → `pool sample (pool_size, pool_mult)` → `series of method m (+ assembler/joiner settings, e.g. join_overlap, pctsp_time_s)`; also `training windows` → `Diffusion-TS fit` → `series of method m`.
  - `series of method m` → `fidelity unit (+ fidelity_*, disc_epochs)` and `utility unit (TSTR) (+ tasks, models, hpo)` (also receiving `labels` and `model_configs.json`).
  - `labels` + `model_configs.json` → `TRTR (real)`.
  - Formula: `unit_fp = hash(processed data, own settings, relevant JSON files, upstream unit_fp)`.
- **Scientific Claim:** Content-addressed unit fingerprinting enables exact incremental recomputation and safe stop/resume on single-GPU hardware.

### Figure 15 (`fig16_artifact_layout.pdf`, p. 48, App N, `fig:artifacts`)
- **Caption:** *"Layout of the benchmark outputs. Every unit of work writes its own Parquet file. The `collect` stage merges them into the published tables in `tables/`."*
- **Exact Schema Details Read from Diagram:**
  - Storage format: `Parquet, zstd; float32 except series values (float64). Every unit file carries its unit_fp.`
  - `series/<ds>/<method>/seed<k>.parquet`: columns `t, value, how, window, piece, seam`.
  - `labels/<ds>/<task>.parquet`: `split, row, y`.
  - `utility/<ds>/<method>/seed<k>/`: `metrics.parquet`, `predictions.parquet`, `models.parquet`.
  - `tables/`: `timing, fidelity, utility, pools, cross_seed, datasets, inventory, hardware, config.json`.
  - `errors.log`: failed units logged while run continues.
- **Scientific Claim:** Unit-level Parquet layout enables distributed execution across machines and direct inspection/re-analysis of published tables.

### Figure 16 (`fig17_profiles.pdf`, p. 49, App N, `fig:profiles`)
- **Caption:** *"The three run profiles. `min` (default, intended for Colab) shares one trained generator per dataset across seeds. `mid` adds generator replicas. `max` uses the full series, retrains generators on every seed, and turns on hyperparameter search and the decision-transfer grid."*
- **Visual Table Contents Read Verbatim from Diagram:**

| Setting | `min` (default) | `mid` | `max` |
| :--- | :--- | :--- | :--- |
| seam joiners on | zseries path | zseries path | every assembler but random |
| pool size $N$ | $\max(300, 2K) = 300$ | as min | $\max(300, 2K)$ |
| series length, split | last 10 000 pts; 50/25/25 | as min | full series; 60/20/20 |
| VAE trainings | 1 per dataset (9) | 1 per seed (90) | 1 per seed (90) |
| Diffusion-TS trainings | 1 per dataset (9) | 1 per dataset (9) | 1 per seed (90) |
| hyper-parameter search | no | no | grid on tail of own train (TSTR: synthetic) |
| Chronos | `t5-small` | `t5-small` | `t5-base` |
| MLP tasks | U2.1 only | U2.1 only | all tasks |
| MLP epochs | 30, no early stop | as min | $\le 200$, early stop |
| GBDT | 100 trees, depth 4, 64 bins | as min | 200 trees, depth 6, 256 bins |
| decision grid (RQ5 c) | off | off | on |
| seeds $\times$ datasets | $10 \times 9$ | $10 \times 9$ | $10 \times 9$ |

- Footer note: `Each profile writes to data/processed/<profile>/ and artifacts/<profile>/; mid reuses min data.`
- **Scientific Claim:** Transparent compute-vs-rigor trade-offs across `min` (published runs), `mid`, and `max` profiles.

### Figure 17 (`fig18_extensibility.pdf`, p. 49, App N, `fig:extensibility`)
- **Caption:** *"Extension points. Every part of the benchmark is registered by name. A plugin file registers new components, and the configuration selects them. A new pool generator, assembler, seam joiner or long-series generator becomes part of the comparison and of the relevant hypotheses without changes to the benchmark code."*
- **Visual Table Contents Read from Diagram:** Lists 12 registration hooks (`datasets`, `tasks`, `pool_generators`, `long_generators`, `assemblers`, `joiners`, `methods`, `models`, `fidelity_metrics`, `utility_metrics`, `hypotheses: tests`, `hypotheses: catalog`) wired via `@register(name)` in `my_plugins.py` and selected via `Config` (`plugins · pool_suites · extra_assemblers · extra_joiners · long_methods · extra={...}`), with exact Python method signatures (e.g., `load(cfg) -> hourly pd.Series`, `fit, generate, state, load_state`, `assemble(pool, ctx) -> path, info`, `join(W, L) -> X, seams, src`).
- **Scientific Claim:** Plugin-based extensibility allows adding new datasets, generators, assemblers, metrics, and hypothesis tests without modifying core benchmark code.
