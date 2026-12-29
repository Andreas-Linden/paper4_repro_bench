# Extracted Figures: TabPC (`40_tabpc`)

* **Source Audited:** `arXiv:2603.23016v2` (`2603.23016.pdf`, 39 pages; UAI 2026, PMLR 337, pp. 6026–6063) and LaTeX source (`src/main.tex`, 38 unique PDF/PNG assets, 0 unused assets).
* **Inventory:** **18 compiled figures** (Figures 1–7 in main text, pp. 1–9; Figures 8–18 in Supplementary Material, pp. 17–39). Every figure below was visually inspected via rendered page PNGs (`read_file`) to separate caption claims from direct plot reads.

---

## Main-Body Figures (Figures 1–7)

### Figure 1 (p. 1, `fig:pc-global`) — Fidelity vs. Training Time Pareto Frontier
* **Asset:** `uai-figures/C2ST_XGB_AP_train_n_sample_original_implementation.pdf` (2 panels).
* **Axes:** Shared x-axis `training time (seconds)` (log scale, $10^2$–$10^4$ s); left y-axis `C2ST (XGB)` ($\uparrow$, `[0.0, 0.9]`); right y-axis `alpha precision` ($\uparrow$, OneClass `"original"` implementation, `[0.2, 1.0]`).
* **Plotted Models & Datasets:** `TabPC (ours)` (green), `TabDiff` (orange), `TabSyn` (blue) across all 7 UCI datasets (`adult` circle, `beijing` X, `default` square, `diabetes` plus, `magic` diamond, `news` 4-pt star, `shoppers` triangle).
* **Direct Plot Read:** `TabPC` occupies the leftmost training-time band ($\sim 39\text{–}582$ s) vs. `TabSyn` ($\sim 2.3\text{–}6.5 \times 10^3$ s) and `TabDiff` ($\sim 1.0\text{–}3.2 \times 10^4$ s). On `C2ST (XGB)`, `TabPC` reaches $\sim 0.86\text{–}0.89$ on Adult/Magic/Shoppers and $\sim 0.79$ on Diabetes, but trails `TabDiff` and `TabSyn` on Default ($\sim 0.26$ vs. $0.59$ / $0.40$) and Beijing ($\sim 0.57$ vs. $0.77$ / $0.53$), while all three models sit near $\sim 0.03\text{–}0.13$ on News. On OneClass `alpha precision`, all three models cluster near `0.94–1.00` on 6 datasets and collapse to `~0.20` on News.
* **Paper Claim:** `TabPC` competes with diffusion SotA (`TabDiff`, `TabSyn`) on XGBoost C2ST and $\alpha$-precision at 1–2 orders of magnitude lower training cost.

### Figure 2 (p. 3, `fig:random_FF_vs_trained_FF`) — Marginal Sensitivity of `Trend` vs. Invariance of `wNMIS`
* **Asset:** `uai-figures/random_vs_trained_trend_wnmis_new.pdf`.
* **Axes:** x-axis `FF (Random) Score` (`[0.2, 1.0]`); y-axis `FF (Trained) Score` (`[0.65, 1.0]`); dashed grey identity line $y=x$.
* **Plotted Models & Datasets:** Randomly initialized `FF` vs. MLE-trained `FF` across all 7 datasets under `Trend` (green) and `wNMIS` (orange).
* **Direct Plot Read:** All 7 orange `wNMIS` points lie directly on the diagonal $y=x$ (from Default `~0.69` to Diabetes `~0.91`). All 7 green `Trend` points lie far above the diagonal: `FF (Random)` scores `~0.23–0.91`, whereas `FF (Trained)` jumps to `~0.87–0.97` (e.g., Diabetes moves from `~0.23` to `~0.97`, Adult from `~0.39` to `~0.93`, Shoppers from `~0.52` to `~0.94`, Beijing from `~0.61` to `~0.91`).
* **Paper Claim:** `wNMIS` is invariant to univariate marginal quality, whereas `Trend` rewards univariate marginal fitting even on an independent (`FF`) model incapable of modeling correlations.

### Figure 3 (p. 4, `fig:xgb_vs_lr`) — `C2ST (XGB)` vs. `C2ST (LR)` Stratification
* **Asset:** `uai-figures/xgb_detection_vs_lr_detection_scatter_new.pdf`.
* **Axes:** x-axis `C2ST (LR)` ($\uparrow$, `[0.65, 1.00]`); y-axis `C2ST (XGB)` ($\uparrow$, `[0.0, 0.90]`).
* **Plotted Models & Datasets:** `TabPC (ours)` (green), `TabDiff` (orange), `TabSyn` (blue), `FF (ours)` (pink) across all 7 datasets.
* **Direct Plot Read & Anomaly:** All 7 `FF` points pile at `C2ST (LR) ≈ 0.98–1.00` while collapsing to `C2ST (XGB) ≈ 0.00–0.05` (bottom-right corner). **Paper-internal discrepancy spotted via zoom read:** `TabSyn` on News (blue star) is plotted at `C2ST (LR) ≈ 0.826, C2ST (XGB) ≈ 0.025`, and `TabSyn` on Diabetes (blue `+`, partially hidden behind the legend) at `C2ST (LR) ≈ 0.648, C2ST (XGB) ≈ 0.525`—matching stale Sec. 2.1 text (`0.6476`) rather than updated 5-seed Tables 7–8 (`TabSyn` News LR `0.9381 ± 0.0629`, XGB `0.1208 ± 0.0590`; Diabetes LR `0.6617 ± 0.0397`). Also note caption erroneously references `Sec. 2.2` (`\cref{sec:trend}`) instead of `Sec. 2.3` (`\cref{sec:c2st}`).
* **Paper Claim:** `C2ST (LR)` saturates near `1.0` even for `FF`, whereas `C2ST (XGB)` stratifies models cleanly and exposes failure on News and `FF`.

### Figure 4 (p. 6, `fig:simple_circuit_pipeline`) — TabPC Construction Pipeline (Schematic)
* **Asset:** `uai-figures/circuit_figures/simple_circuit.pdf` (pages 1–3: subfigures `a`, `b`, `c`).
* **Content:** Diagrammatic 3-variable (`X_1, X_2, X_3`) illustration of (a) tree-shaped region graph (RG), (b) underparameterized smooth & decomposable PC ($K=1$), and (c) overparameterized tensorized PC ($K=3$) using CP sum-product layers (`+` sum units, `×` Hadamard product units, univariate input units).
* **Paper Claim:** Summarizes the 3-step `TabPC` Lego-block recipe (RG, overparameterization $K$, CP sum-product layers).

### Figure 5 (p. 8, `fig:bpd_vs_xgb_c2st`) — Validation BPD vs. `C2ST (XGB)` (Adult & Magic)
* **Asset:** `uai-figures/C2ST_vs_likelihood_validation_adult_magic_new.pdf` (2 panels).
* **Axes:** x-axis `validation BPD` ($\downarrow$); y-axis `C2ST (XGB)` ($\uparrow$).
* **Plotted Data:** `TabPC` hyperparameter sweep across `K` (color), `batch_size` (marker size), `lr` (marker style), with dashed Huber regression fit.
* **Direct Plot Read:** Adult (`BPD` `1.04–1.15`, `C2ST` `0.45–0.90`): Huber fit **$R^2 = 0.91$**; Magic (`BPD` `0.50–1.00`, `C2ST` `0.38–0.90`): Huber fit **$R^2 = 0.83$**.
* **Paper Claim:** Unlike in image modeling, exact validation BPD in tabular PCs strongly tracks downstream sample quality (`C2ST (XGB)`), enabling likelihood-based model selection.

### Figure 6 (p. 9, `fig:c2st_cond_sampling_main`) — Exact Conditional Sampling Fidelity (`C2ST (XGB)`)
* **Asset:** `uai-figures/C2ST_XGB_all_datasets_conditional_performance.pdf`.
* **Axes:** x-axis `Conditional Percentage` (`0.0` to `1.0`, random per-row observed feature fraction from unseen test set); y-axis `C2ST (XGB)` ($\uparrow$, `[0.0, 1.0]`).
* **Plotted Models & Datasets:** `TabPC` (solid) vs. `MeanImputation` (dashed translucent, mode for categoricals) across all 7 datasets.
* **Direct Plot Read & Anomaly:** `TabPC` curves rise monotonically and reach `~0.98–1.00` by `50%` observed features on all 7 datasets (even Default and News jump from `~0.47`/`~0.41` at `0%` to `~0.99` at `50%`), whereas `MeanImputation` remains near `0.00` through `40%` and only climbs above `0.2` at `80%`. **Paper-internal anomaly:** At `0.0` (unconditional), plotted `TabPC` `C2ST (XGB)` values (`Beijing ~0.81`, `Default ~0.47`, `News ~0.41`, `Diabetes ~0.90`) are dramatically higher than Table 8 unconditional scores (`0.5704`, `0.2617`, `0.1286`, `0.7915`)—likely because conditional evaluation uses the smaller held-out test split (fewer rows for XGBoost C2ST); also `Adult` solid curve and all `MeanImputation` dashed curves start at `0.1` rather than `0.0`.
* **Paper Claim:** Smooth, decomposable PCs enable exact zero-retraining conditional sampling on arbitrary per-row masks, far outperforming mean/mode imputation.

### Figure 7 (p. 9, `fig:c2st_train_n_sample`) — `C2ST (XGB)` vs. Total Time to First Generated Dataset (incl. `TabPFN`)
* **Asset:** `uai-figures/C2ST_XGB_train_n_sample_updated.pdf`.
* **Axes:** x-axis `total time to first generated dataset (seconds)` (log scale, `~40` to `~4×10^4` s); y-axis `C2ST (XGB)` ($\uparrow$, `[0.0, 0.9]`).
* **Plotted Models & Datasets:** `TabPC (ours)`, `TabDiff`, `TabSyn` (train + 1 sample generation time) and `TabPFN` (sampling time only, since zero-training) across 7 datasets (6 for `TabPFN`; Diabetes omitted due to 160-category limit).
* **Direct Plot Read:** `TabPC` finishes train+sample in `~40–586` s—faster than `TabPFN`'s generation-only time (`254–3979` s) on every dataset except `TabPC Beijing` (`~586` s) vs `TabPFN Shoppers/Magic` (`254`/`343` s)—and beats `TabPFN` in `C2ST (XGB)` on all 6 datasets (`TabPFN` collapses near `0.00` on News/Shoppers and `0.08` on Default).
* **Paper Claim:** `TabPC` trains and samples faster than `TabPFN` samples once, while achieving stronger overall joint fidelity.

---

## Appendix Figures (Figures 8–18)

### Figure 8 (p. 17, `fig:circuit_diagrams_cirkit`) — `FF` and `SM` as Special Cases of PCs
* **Asset:** `uai-figures/circuit_figures/circuits.pdf` (pages 8–9).
* **Content:** Circuit graph diagrams showing `FF` (1 product unit over 4 univariate inputs) and `SM` ($K=2$ parallel `FF` product units mixed by a root sum unit).
* **Paper Claim:** Visually embeds `FF` and `SM` inside the unified PC formalism.

### Figure 9 (p. 18, `fig:clt`) — Learned Chow-Liu Tree $\to$ Region Graph $\to$ CP Circuit on Magic
* **Asset:** `thesis_material/magic_graphs/{chow_liu_tree,region_graph,circuit}.pdf` (3 panels).
* **Direct Plot Read & Codec Evidence:** The CLT (left), RG (center), and CP circuit (right) for **Magic** contain **12 variables (`{0, 1, ..., 11}`)** rooted at Jordan center `1`, with `{0, 9}` and `{5, 6}` merged at the bottom and `11` attached directly to root `1`. Since Table 1 lists Magic as `10 Num + 1 Cat = 11` raw features, the 12th variable visually confirms that TabPC's **Inflated Value (IV) indicator augmentation** appends extra discrete variables to the circuit graph!
* **Paper Claim:** Illustrates exact compilation from training-data CLT to smooth/decomposable RG and CP-layer circuit.

### Figure 10 (p. 21, `fig:ablation_losses`) — Training & Validation NLL Stability on Adult
* **Asset:** `uai-figures/ablation_losses/{base_losses,iv_qn_losses}.png` (2 panels).
* **Axes:** x-axis epoch (`0–40` left, `0–18` right); y-axis NLL (`0–21` left, `10–21` right).
* **Direct Plot Read:** Without preprocessing (`Base`, left), train/val NLL oscillates wildly between `1.5` and `15` over 40 epochs; with `IV + QN` (right), train NLL decreases smoothly (`21.4 → 10.2`) and validation NLL plateaus smoothly at `~11.6` within `~5` epochs (triggering early stopping by epoch ~18).
* **Paper Claim:** IV handling + quantile normalization stabilizes MLE circuit optimization.

### Figure 11 (p. 29, `fig:trend_wNMIS_cdd`) — Critical Difference Diagrams: `Trend` vs. `wNMIS`
* **Assets:** `cdds_updated/{density-Trend,nmi_l1_weighted_complement}_cdd.pdf` (9 models; `GReaT` and `TabPFN` excluded by `aeon` due to missing Diabetes).
* **Direct Plot Read (Ranks & Cliques):**
  * `Trend` (left): `TabDiff (2.0000)`, `TabPC (2.0000)`, `SM (3.0000)`, `TabSyn (3.1429)`, `FF (6.0000)`, `STaSy (6.4286)`, `CoDi (6.7143)`, `CTGAN (7.7143)`, `TVAE (8.0000)`. Top clique spans `TabDiff–TabPC–SM–TabSyn–FF` (includes trivial `FF`!).
  * `wNMIS` (right): `TabPC (1.7143)`, `TabSyn (2.2857)`, `TabDiff (2.4286)`, `STaSy (4.7143)`, `CoDi (5.8571)`, `SM (6.0000)`, `TVAE (6.2143)`, `CTGAN (7.0714)`, `FF (8.7143)`. Top clique is `TabPC–TabSyn–TabDiff–STaSy`; `FF` is pushed to dead last (`8.7143`), cleanly separated from top models.
* **Paper Claim:** `wNMIS` cleanly separates `FF` to last place whereas `Trend` leaves `FF` statistically tied with `TabSyn`.

### Figure 12 (p. 29, `fig:ap_br_cdd`) — CDDs: OneClass `α-Precision` & `β-Recall`
* **Assets:** `cdds_updated/{alpha_precision_oc,beta_recall_oc}_cdd.pdf` (9 models).
* **Direct Plot Read:**
  * `α-Precision` (left): `TabDiff (2.5714)`, `TabSyn (3.1429)`, `TabPC (3.5714)`, `SM (4.4286)`, `CoDi (5.4286)`, `TVAE (6.1429)`, `FF (6.2857)`, `CTGAN (6.5714)`, `STaSy (6.8571)` — very wide top clique (`TabDiff` through `TVAE`/`FF` overlapping!).
  * `β-Recall` (right): `TabDiff (2.4286)`, `TabPC (3.1429)`, `TabSyn (3.2857)`, `SM (4.2857)`, `STaSy (5.0000)`, `CoDi (5.2857)`, `TVAE (6.4286)`, `CTGAN (7.2857)`, `FF (7.8571)`. Top clique: `TabDiff–TabPC–TabSyn–SM–STaSy–CoDi`.
* **Paper Claim:** `TabPC` sits in the top statistical clique alongside `TabDiff` and `TabSyn` on both realism and diversity.

### Figure 13 (p. 30, `fig:lr_xgb_c2st_cdd`) — CDDs: `C2ST (LR)` vs. `C2ST (XGB)`
* **Assets:** `cdds_updated/{logistic_regression_C2ST,xgboost_C2ST}_cdd.pdf` (8 models; `GReaT`, `TabPFN`, and `STaSy` excluded due to missing Diabetes).
* **Direct Plot Read:**
  * `C2ST (LR)` (left): `TabPC (1.5000)`, `FF (1.9286)`, `TabDiff (3.4286)`, `SM (4.0000)`, `TabSyn (4.1429)`, `CTGAN (6.4286)`, `TVAE (6.8571)`, `CoDi (7.7143)` — trivial `FF` ranks #2 ahead of `TabDiff` and `TabSyn`!
  * `C2ST (XGB)` (right): `TabPC (1.5714)`, `TabDiff (1.8571)`, `TabSyn (2.8571)`, `SM (4.0000)`, `FF (5.9286)`, `CoDi (6.1429)`, `TVAE (6.5714)`, `CTGAN (7.0714)` — top clique `TabPC–TabDiff–TabSyn–SM`, cleanly separated from bottom clique `FF–CoDi–TVAE–CTGAN`.
* **Paper Claim:** `C2ST (XGB)` fixes the `C2ST (LR)` pathology where `FF` beats diffusion models.

### Figure 14 (p. 30, `fig:shape_cdd`) — CDD: `Shape`
* **Asset:** `cdds_updated/density-Shape_cdd.pdf` (9 models).
* **Direct Plot Read:** `FF (1.1429)`, `TabPC (2.0714)`, `TabDiff (3.5714)`, `SM (3.8571)`, `TabSyn (4.3571)`, `STaSy (6.8571)`, `CTGAN (7.2857)`, `TVAE (7.7143)`, `CoDi (8.1429)`. Top clique contains `FF` and `TabPC` (with `TabPC` also overlapping `TabDiff–SM–TabSyn`).
* **Paper Claim:** `FF` and `TabPC` dominate univariate marginal recovery (`Shape`).

### Figure 15 (p. 34, `fig:ll_plots`) — Validation BPD vs. `C2ST (XGB)` Across All 7 Datasets
* **Assets:** 7 PDFs under `uai-figures/ll_plots/C2ST_vs_likelihood_validation_<ds>_new.pdf`.
* **Axes:** x-axis `validation BPD` ($\downarrow$); y-axis `C2ST (XGB)` ($\uparrow$).
* **Direct Plot Read (Exact Huber $R^2$ per dataset):**
  * **Adult:** $R^2 = 0.91$ (`K ∈ {128, 512, 2048, 4096}`, `lr ∈ {0.001..0.5}`)
  * **Beijing:** $R^2 = 0.93$ (`K ∈ {128, 512, 2048, 4096}`, `lr ∈ {0.1, 0.25, 0.5}`)
  * **Default:** $R^2 = 0.94$ (`K ∈ {128, 512, 2048}`, `lr ∈ {0.1, 0.25, 0.5}`)
  * **Diabetes:** **$R^2 = 0.27$** (`K ∈ {128, 512, 1024, 2048, 4096}`, `lr ∈ {0.1, 0.25, 0.5}`) — weak correlation due to low-C2ST outliers (`0.55–0.70`) at intermediate BPD!
  * **Magic:** $R^2 = 0.83$ (`K ∈ {128, 512, 2048}`, `lr ∈ {0.001..0.5}`)
  * **News:** $R^2 = 0.82$ (`K ∈ {128, 512, 1024}`, `lr ∈ {0.1, 0.25, 0.5}`)
  * **Shoppers:** $R^2 = 0.77$ (`K ∈ {128, 512, 2048}`, `lr ∈ {0.001..0.5}`)
* **Paper Claim:** Validation BPD correlates with downstream `C2ST (XGB)` across datasets (caveat: Diabetes is much weaker at $R^2=0.27$).

### Figure 16 (p. 35, `fig:k_vs_c2st_plots`) — Number of Units $K$ vs. `C2ST (XGB)` Across All 7 Datasets
* **Assets:** 7 PDFs under `uai-figures/k_vs_c2st/<ds>.pdf`.
* **Axes:** x-axis `Num. (Sum / Input) Units` ($K$); y-axis `C2ST (XGB)` ($\uparrow$); color encodes validation `bpd`.
* **Direct Plot Read:** Increasing $K$ generally raises best `C2ST (XGB)` on Adult (`128→4096`), Beijing (`128→4096`), Diabetes (`128→4096`, peaking around `2048–4096`), Magic (`128→2048`), News (`128→1024`), and Shoppers (`128→2048`), whereas **Default peaks at `K=512`** (`~0.28`) and degrades at `K=2048` (`~0.25`)—explaining Table 3's choice of `K=512` for Default.
* **Paper Claim:** Overparameterization ($K$) improves tabular PC fidelity up to dataset-specific capacity limits.

### Figure 17 (p. 36, `fig:cond_sampling_full_size`) — Full-Size Conditional Sampling (`C2ST (XGB)` & `wNMIS`)
* **Assets:** `uai-figures/{C2ST_XGB,wNMIS}_all_datasets_conditional_performance_full_size.pdf` (2 panels).
* **Axes:** x-axis `Conditional Percentage` (`0.0–1.0`); left y-axis `C2ST (XGB)` (`0.0–1.0`); right y-axis `wNMIS` (`0.72–1.00`).
* **Direct Plot Read:** Mirrors Fig. 6 on the left; on the right (`wNMIS`), `TabPC` stays at `0.97–1.00` across all conditioning fractions (`0.0–1.0`, rising monotonically to `1.00`), whereas `MeanImputation` starts at `0.71–0.91` at `0.1` and rises slowly. **Caption contradiction:** Sec. G text (L1477) states `"conditioning on the test set"`, while Fig. 17's caption (L1484) says `"injecting increasing amounts of information about the training set"`.
* **Paper Claim:** Exact conditional sampling preserves both joint fidelity (`C2ST (XGB)`) and pairwise dependencies (`wNMIS`).

### Figure 18 (p. 39, `fig:ap_br_naive_cdd`) — CDDs: Backwards-Compatible `"Naive"` `α-Precision` & `β-Recall`
* **Assets:** `cdds_updated/{alpha_precision,beta_recall}_cdd.pdf` (9 models).
* **Direct Plot Read:**
  * `α-Precision (naive)` (left): `TabPC (1.0000)` is strictly separated from every other method (`TabSyn 2.8571`, `TabDiff 3.8571`, `SM 4.0000`, `FF 6.1429`, `CTGAN/STaSy/CoDi 6.5714–6.7143`, `TVAE 7.2857`).
  * `β-Recall (naive)` (right): `TabDiff (2.1429)`, `TabPC (2.5714)`, `TabSyn (3.1429)`, `SM (4.1429)`, `STaSy (5.2857)`, `CoDi (5.5714)`, `CTGAN (6.8571)`, `TVAE (7.2857)`, `FF (8.0000)`.
* **Paper Claim:** Documents the backwards-compatible Synthcity `"naive"` (min-max `[0,1]`) metric rankings inherited by GOGGLE/TabSyn/TabDiff prior to TabPC's v2 OneClass fix.
