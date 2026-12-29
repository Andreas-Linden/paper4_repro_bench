# Figures Inventory — Paper #41: TabDiff (`arXiv:2410.20626v3`)

**Source:** Local arXiv `2410.20626v3.pdf` (23 pages, `v3`, 16 Feb 2025) and `latex/figures/` (11 image/PDF assets).  
**Epistemic boundary:** All captions, text claims, and direct visual inspections (`read_file` on rendered PNGs / source JPG) are extracted strictly from local arXiv paper files (`arxiv_meta.xml`, `2410.20626v3.pdf`, `latex/main.tex`, `latex/tables/*.tex`, and `latex/figures/**/*`). Zero GitHub or external repository inspection occurred prior to sealing this document.

---

## Summary Table of All 11 Compiled Figures (11 Unique Assets; 0 Unused Figure Assets)

| Compiled Figure | Source Asset (`latex/figures/`) | PDF Page | LaTeX Label | Type | Status |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `TabDiff_flowchart_longer_blue.largefont_drawio-crop.pdf` | p. 2 | `fig:method-overview` | Architecture & mixed-type joint diffusion schematic | Compiled |
| **Figure 2** | `loss.pdf` | p. 10 | `fig:ablation` | Empirical training loss curves (Fixed vs. Learnable schedules, Adult) | Compiled |
| **Figure 3** | `vis_1d.pdf` | p. 10 | `fig:1d` | Empirical 1D KDE & categorical count histograms (4 datasets × 4/3 models) | Compiled |
| **Figure 4** | `heatmap.pdf` | p. 10 | `fig:heatmap` | Empirical pairwise correlation error heatmaps (4 datasets × 4 models) | Compiled |
| **Figure 5** | `grid_gif.jpg` | p. 17 | `fig:gif` | Illustrative 9-frame movie-table reverse-sampling diagram | Compiled |
| **Figure 6** | `convergence.pdf` | p. 21 | `fig:convergence` | Empirical validation Shape & Trend vs. epoch (Adult: TabDDPM, TabSyn, TabDiff) | Compiled |
| **Figure 7** | `sample_step.pdf` | p. 22 | `fig:sample_step` | Empirical Shape & Trend vs. sampling steps $T \in \{5,10,25,50,100\}$ (Adult) | Compiled |
| **Figure 8** | `balanced_error/balanced_shape.pdf` | p. 22 | `fig:balanced_error_shape` | Empirical per-column Shape error bar chart (Adult, 15 columns: Fixed vs. Learnable) | Compiled |
| **Figure 9** | `balanced_error/balanced_trend.pdf` | p. 22 | `fig:balanced_error_trend` | Empirical $15 \times 15$ pairwise Trend error heatmaps (Adult: Fixed vs. Learnable) | Compiled |
| **Figure 10** | `tabddpm_collapse/diabetes_loss.pdf` | p. 23 | `fig:tabddpm_diabetes_loss` | Empirical TabDDPM continuous & discrete training loss spikes on Diabetes | Compiled |
| **Figure 11** | `tabddpm_collapse/Diabetes1dKDE_tabddpm.pdf` | p. 23 | `fig:tabddpm_density_diabetes` | Empirical 1D KDE collapse of TabDDPM on all 9 numerical columns of Diabetes | Compiled |

---

## Detailed Per-Figure Extraction

### Figure 1: High-Level Overview of TabDiff (`TabDiff_flowchart_longer_blue.largefont_drawio-crop.pdf`)
* **PDF Location:** Section 1, p. 2 (`main.tex` L193–201, `\label{fig:method-overview}`).
* **Layout & Visual Content:** Schematic diagram of a 2-row toy table (`Age`, `Capital Gain` numerical; `Income`, `Gender` categorical) undergoing `Normalize` (numerical) and `One-hot + Append Mask` (categorical) $\to$ continuous-time `Forward Diff` ($t=0.0$ less noisy to $t=1.0$ more noisy) with per-column schedules $\sigma_i^{\text{num}}(t)$ and $\alpha_i(t)$ $\to$ `Reverse Diff` via `Denoising Network` (`Transformers -> MLP -> Transformers`) $\to$ `Inverse Transform`.
* **Direct Inspection Anomaly:** The categorical forward equation printed inside the figure reads `$(\mathbf{x}_t^{\mathrm{cat}})_i = (\mathbf{x}_t^{\mathrm{cat}})_i$ with $\mathbb{P} = \alpha_i(t)$` (typo: RHS should be $(\mathbf{x}_0^{\mathrm{cat}})_i$). Also shows `Gender: Other` and `Age: 56, 25`.
* **Scientific Claim:** Illustrates joint data-space mixed-type forward/reverse diffusion without latent VAE compression.

### Figure 2: Training Loss Reduction with Learnable Noise Schedules (`loss.pdf`)
* **PDF Location:** Section 4.4, p. 10 (`main.tex` L511–518, `\label{fig:ablation}`; paired side-by-side with Table 5).
* **Axes & Plotted Series:** Two side-by-side line plots on **Adult** (dataset identified in Section 4.4 prose, p. 10):
  * Panel `(A) Categorical Loss` and Panel `(B) Numerical Loss`.
  * **X-axis:** `Epoch` from `0` to `4000` (ticks at `1000, 2000, 3000, 4000`).
  * **Y-axis:** `Loss` from `0.6` to `1.5` (ticks at `0.6, 0.8, 1.0, 1.2, 1.4`).
  * **Legend (directly read from plot):** **Orange = `Fixed`**, **Blue = `Learnable`**.
* **Plot-Read Values:**
  * `(A) Categorical Loss`: Both start near `~1.2–1.4`; by epoch `4000`, `Fixed` (orange) plateaus around `~0.81–0.82` while `Learnable` (blue) drops to `~0.76` (with one sharp spike to `~1.03` near epoch `3300`).
  * `(B) Numerical Loss`: Both start near `~1.2–1.4`; by epoch `4000`, `Fixed` (orange) plateaus at `~0.97–0.98` while `Learnable` (blue) plateaus at `~0.86–0.87`.
* **Direct Inspection Anomalies:**
  1. **Inverted prose color claim:** Section 4.4 (`main.tex` L524) states *"the learnable schedules (orange curves) significantly reduce both numerical and categorical losses"*, whereas in the actual plot **blue** is `Learnable` and **orange** is `Fixed`.
  2. **Epoch-horizon mismatch:** Plots stop at `4000` epochs, whereas Appendix D (`main.tex` L744) states *"We train our models for 8000 epochs"*.
* **Scientific Claim:** Adaptively learnable per-feature noise schedules strictly lower both numerical and categorical continuous-time diffusion training losses compared to fixed schedules ($\rho_i \equiv 7, k_j \equiv 1$).

### Figure 3: 1D Marginal Density & Histogram Comparisons (`vis_1d.pdf`)
* **PDF Location:** Section 4.5, p. 10 (`main.tex` L528–534, `\label{fig:1d}`).
* **Layout, Datasets & Models:** 3×4 grid comparing `Real Data` (light-blue shaded KDE / bars) against `CoDi`, `TabDDPM`, `TabSyn`, and `TabDiff`:
  * **Row 1 (Numerical KDE):** `Beijing: DEWP` (x: `-40..20`, y: `Density` `0..0.03`, except TabDDPM y-axis `0..0.07`). Visual read: `TabDDPM` collapses into two extreme modes near `-38` and `+28`; `CoDi` oversmooths the central peak; `TabSyn` slightly overshoots the right peak (`~0.032` vs `~0.028`); `TabDiff` closely traces the bimodal real density.
  * **Row 2 (Numerical KDE):** `Shoppers: BounceRates` (x: `0.0..0.2`, y: `Density` `0..35`). Visual read: `CoDi` shifts right and flattens the `0.0` spike (`~31` vs `~35`); `TabDDPM`, `TabSyn`, and `TabDiff` closely match both the `0.0` peak and the minor `0.2` mode.
  * **Row 3 (Categorical Count Histograms):** Four datasets (`Adult: marital.status` categories `0,2,4,6`; `Beijing: month` even ticks `2,4,6,8,10,12`; `Magic: class` `g, h`; `Shoppers: OperatingSystems` `2,3,4,5`), plotting ONLY 3 models (`TabDDPM`, `TabSyn`, `TabDiff`) + `Real` (**`CoDi` is omitted** from Row 3 despite prose claiming comparison across all 4 models!). Visual read: On `Beijing: month`, `TabDDPM` collapses almost all mass onto month `8` (`~6,000` count) while near-zero on other months; `TabSyn` visibly fluctuates (`~2,500–3,600` vs flat real `~3,100`); `TabDiff` closely tracks the uniform monthly counts.
* **Direct Inspection Tension:** `TabDDPM`'s severe visual collapse on `Beijing: DEWP` and `Beijing: month` in Figure 3 sharply contradicts Table 1's reported `TabDDPM` Beijing Shape error of only `1.30%` (which would be impossible if both `DEWP` and `month` collapsed!).
* **Scientific Claim:** TabDiff recovers complex multimodal continuous densities and discrete category frequencies more faithfully than CoDi, TabDDPM, and TabSyn.

### Figure 4: Pairwise Correlation Error Heatmaps (`heatmap.pdf`)
* **PDF Location:** Section 4.5, p. 10 (`main.tex` L536–545, `\label{fig:heatmap}`).
* **Layout, Datasets & Models:** 4 rows (`Adult`, `Beijing`, `Magic`, `Shoppers`; each split by red dividers into `Num` and `Cat` blocks) × 4 columns (`CoDi`, `TabDDPM`, `TabSyn`, `TabDiff`), shared colorbar `0.00` (white, better) to `0.10` (dark navy, worse; errors capped at `0.10`).
* **Plot-Read Observations:** `CoDi` saturates at `≥0.10` across most Num–Cat and Cat–Cat blocks on Adult, Beijing, and Shoppers, and along the single Cat column of Magic. `TabDDPM` exhibits dark errors on Shoppers Num–Num and Adult/Beijing Num–Cat blocks. `TabSyn` still shows distinct dark bands (`~0.06–0.09`) in Beijing Num–Cat and Cat–Num blocks. `TabDiff` is visibly the lightest across all 4 datasets, with small residual errors (`~0.03–0.05`) in Beijing Num–Cat and Adult Cat–Cat blocks.
* **Scientific Claim:** TabDiff achieves the lowest column-pair correlation errors across mixed Num–Num, Num–Cat, and Cat–Cat blocks.

### Figure 5: Illustrative Visualization of TabDiff Sampling (`grid_gif.jpg`)
* **PDF Location:** Appendix C.3, p. 17 (`main.tex` L722–729, `\label{fig:gif}`).
* **Layout & Visual Content:** 9 sequential snapshots (snake path from top-left $t=1.0$ down col 1, up col 2, down col 3 to bottom-right $t=0.0$) of 3 synthetic rows over 4 toy columns (`Duration (min)`, `IMDB Rating`, `Genre`, `Award`). Shows numerical values denoising from noisy numbers (`586, -1228, 990`) to plausible durations (`150, 95, 120`) while `[MASK]` categorical tokens progressively unmask (`Horror`, `Action`, `Romantic`; `None`, `Nominated`, `Won`) with green checkmarks once unmasked.
* **Note:** Purely pedagogical synthetic illustration (not from the 7 benchmark datasets); Appendix C.3 explicitly notes the stochastic re-masking forward step is not depicted in the 9 frames.

### Figure 6: Model Convergence Speed (`convergence.pdf`)
* **PDF Location:** Appendix F.1, p. 21 (`main.tex` L824–831, `\label{fig:convergence}`; paired with Table 11).
* **Axes & Plotted Series:** Two panels on **Adult** (`(A) Shape`, `(B) Trend`) comparing `TabDDPM` (yellow), `TabSyn` (blue), and `TabDiff` (orange):
  * **X-axis:** `Epoch` from `200` to `4000` (evaluated every 200 epochs per Appendix F.1).
  * **Y-axis:** `(A) Shape` in `[0.5, 2.5]`; `(B) Trend` in `[1.0, 5.0]`.
* **Plot-Read Values:**
  * At epoch `200`: `TabDiff` and `TabSyn` start near Shape `~2.35`, Trend `~4.3–4.7`; `TabDDPM` is off-chart (`>2.5` Shape, `>5.0` Trend) until epoch `~3300–3400` and only reaches Shape `~1.38`, Trend `~3.25` by epoch `4000`.
  * By epoch `1000`: `TabDiff` reaches Shape `~0.85`, Trend `~1.78` vs. `TabSyn` Shape `~1.10`, Trend `~2.15`.
  * By epoch `4000`: `TabDiff` finishes near Shape `~0.61`, Trend `~1.78` (minimum around epoch `3600` at Shape `~0.60`, Trend `~1.36`), while `TabSyn` plateaus near Shape `~0.81`, Trend `~2.00`.
* **Direct Inspection Anomaly:** Again stops at `4000` epochs despite Appendix D claiming `8000` training epochs. Also `TabSyn`'s curve omits its 45-min VAE pretraining epochs from the x-axis.
* **Scientific Claim:** TabDiff converges faster per epoch and achieves lower final Shape and Trend errors than TabSyn and TabDDPM.

### Figure 7: Sample Step Ablation Visualization (`sample_step.pdf`)
* **PDF Location:** Appendix F.2, p. 22 (`tables/sample_step.tex`, `\label{fig:sample_step}`; paired with Table 12).
* **Axes & Plotted Series:** Two panels on **Adult** (`(A) Shape`, `(B) Trend`) with zoomed inset over steps `25–100`:
  * **X-axis:** `Sample Steps (in log scale)` at ticks `5, 10, 25, 50, 100`.
  * **Y-axis:** `(A) Shape` `0..35` (inset `0.2..1.5`); `(B) Trend` `0..50` (inset `1.0..2.5`).
  * **Curves:** `TabSyn` (blue) vs. `TabDiff` (orange).
* **Exact Plotted Values (Tabulated Verbatim in Table 12 / `tables_paper/table_12.csv`):**
  * Steps `5`: TabSyn `34.09 / 49.30` vs. TabDiff `12.51 / 22.15`.
  * Steps `10`: TabSyn `1.99 / 3.92` vs. TabDiff `1.55 / 3.36`.
  * Steps `25`: TabSyn `0.84 / 1.96` vs. TabDiff `0.62 / 1.50`.
  * Steps `50`: TabSyn `0.81 / 1.95` vs. TabDiff `0.63 / 1.49`.
  * Steps `100`: TabSyn `0.82 / 1.94` vs. TabDiff `0.64 / 1.53`.
* **Scientific Claim:** TabDiff dominates TabSyn across all sampling budgets and degrades far more gracefully at extreme low-step regimes ($T=5$, ~1s sampling); performance saturates by $T=25\text{–}50$.

### Figure 8: Column-Wise Shape Error Distribution (`balanced_error/balanced_shape.pdf`)
* **PDF Location:** Appendix F.2, p. 22 (`tables/balanced_error.tex`, `\label{fig:balanced_error_shape}`; paired with Table 13).
* **Axes & Plotted Series:** Grouped bar chart on **Adult** (15 columns: `Column ID` `0` to `14`, matching 6 Num + 9 Cat in Table 6), Y-axis `Shape` (`0.0` to `1.4`), comparing `Fixed` (light blue) vs. `Learnable` (gold/orange).
* **Plot-Read Values:** `Fixed` peaks strongly on Column `5` (`~1.22`) and Column `6` (`~1.35`) and is `~0.92–0.98` on Columns `0, 7, 9`; `Learnable` trims the worst columns down to `≤0.88` (Col 5 drops `~1.22 → ~0.79`, Col 6 drops `~1.35 → ~0.76`) while slightly increasing a few low-error columns (Cols `3, 4, 10, 12`), lowering overall mean (`0.74 → 0.63`) and std (`0.42 → 0.29`, Table 13).
* **Scientific Claim:** Learnable per-feature noise schedules reduce column-wise learning bias and equalize marginal fidelity across heterogeneous columns.

### Figure 9: Pairwise Trend Error Heatmaps — Fixed vs. Learnable (`balanced_error/balanced_trend.pdf`)
* **PDF Location:** Appendix F.2, p. 22 (`tables/balanced_error.tex`, `\label{fig:balanced_error_trend}`; paired with Table 13).
* **Axes & Plotted Series:** Two $15 \times 15$ heatmaps on **Adult** (`Fixed` left, `Learnable` right), shared colorbar `0.0` to `6.0` (% Trend error).
* **Plot-Read Observations:** In `Fixed`, Row/Col index `5` (0-based, i.e., the 6th feature) displays a pronounced dark band (`~4.5–6.0%` error against nearly every categorical column). Under `Learnable`, that band drops sharply to `~1.5–3.5%`, lowering mean Trend (`1.73 → 1.49`) and Trend Std (`0.75 → 0.64`, Table 13).
* **Scientific Claim:** Per-feature learnable schedules alleviate severe pairwise correlation errors on difficult columns.

### Figure 10: TabDDPM Training Loss Collapse on Diabetes (`tabddpm_collapse/diabetes_loss.pdf`)
* **PDF Location:** Appendix F.2, p. 23 (`tables/baseline_robustness.tex`, `\label{fig:tabddpm_diabetes_loss}`).
* **Axes & Plotted Series:** Line chart (`TabDDPM on Diabetes`), X-axis `Epoch` (`0` to `10000`), Y-axis `Loss` (`0` to `3`), plotting `Continuous Loss` (blue) and `Discrete Loss` (orange).
* **Plot-Read Observations:** `Discrete Loss` exhibits violent vertical spikes exceeding `3.0` near epochs `0`, `~2450`, and `~6000`, resetting progress repeatedly before slowly descending to `~0.35`; `Continuous Loss` stays flat and noisy around `~0.85–1.15` for all `10,000` epochs without converging.
* **Scientific Claim:** Diagnoses TabDDPM's failure on Diabetes (Table 1 Shape `31.44`, Table 2 Trend `51.54`) as training-loss instability/explosion.

### Figure 11: TabDDPM 1D Marginal Density Collapse on Diabetes (`tabddpm_collapse/Diabetes1dKDE_tabddpm.pdf`)
* **PDF Location:** Appendix F.2, p. 23 (`tables/baseline_robustness.tex`, `\label{fig:tabddpm_density_diabetes}`).
* **Axes & Plotted Series:** 3×3 grid of 1D KDE plots (`Real` light-blue fill vs. `TabDDPM` purple curve) across all 9 numerical columns of Diabetes: `#labProcedures`, `#medications`, `#outPatient`, `#emergency`, `#inpatient`, `age`, `timeInHospital`, `#procedures`, `#diagnoses`.
* **Plot-Read Observations:** On **all 9 numerical columns**, `TabDDPM` completely collapses into two symmetric boundary spikes at the domain minimum and maximum (e.g., `0` and `~132` for `#labProcedures`; `0` and `~75` for `#medications`; `0` and `9` for `age`), missing the interior real distribution entirely.
* **Scientific Claim:** Demonstrates visually why TabDDPM fails to produce usable samples on large, high-cardinality mixed tabular datasets like Diabetes.
