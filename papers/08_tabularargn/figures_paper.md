# Figures Inventory — Paper #8: TabularARGN (`arXiv:2501.12012v2`)

**Source:** Local arXiv `2501.12012v2.pdf` (23 pages) and `tex_src/images/` (7 PNG image files total).  
**Epistemic boundary:** All captions, text claims, and plot-read values are extracted strictly from the local paper files (`2501.12012v2.pdf`, `tex_src/*.tex`, `tex_src/images/*.png`). No external repository was consulted.

---

## Summary Table of All 7 Image Files (5 Compiled Figures + 1 Unused Asset)

| Compiled Figure | Image File (`tex_src/images/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1(a)** | `flat-model-trn.png` | p. 5 | `img:flat-model-train` | Architecture schematic (flat training) | Compiled |
| **Figure 1(b)** | `flat-model-gen.png` | p. 5 | `img:flat-model-gen` | Architecture schematic (flat generation) | Compiled |
| *(Unused)* | `flat-model-trn-nocolor.png` | — | *(none)* | Architecture schematic (monochrome variant of Fig. 1a) | **Not included** in `paper.tex` / PDF |
| **Figure 2** | `sequential_model_with_context.png` | p. 7 | `img:sequential-model-train` | Architecture schematic (sequential + flat context training) | Compiled |
| **Figure 3** | `results_mainbody.png` | p. 8 | `fig:results` | Empirical bar chart (Adult & Baseball: Training Time & Accuracy) | Compiled |
| **Figure 4** | `results_flat.png` | p. 19 | `fig:results_flat` | Empirical bar chart (4 flat datasets: Accuracy & Training Time) | Compiled |
| **Figure 5** | `results_seq.png` | p. 20 | `fig:results_seq` | Empirical bar chart (3 sequential datasets: Accuracy & Training Time) | Compiled |

*(Note: A commented-out figure block in `tex_src/main/framework.tex` L115–120 references `images/timings.png`, which does not exist in `tex_src/images/` and is not compiled.)*

---

## Figure 1 (Subfigures 1a & 1b): Flat Table Model Architecture (`flat-model-trn.png`, `flat-model-gen.png`)

* **PDF Location:** Section 3.3, p. 5 (`tex_src/main/framework.tex` L26–43).
* **Subfigures:**
  * **Figure 1(a)** (`images/flat-model-trn.png`, `\label{img:flat-model-train}`): Training phase of a 3-column TabularARGN flat model with active batch column order `[1, 2, 3]`.
  * **Figure 1(b)** (`images/flat-model-gen.png`, `\label{img:flat-model-gen}`): Generation phase of the same 3-column model.
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical architecture diagram (no datasets, no numeric axes).
* **Caption & Text Claims:**
  * Caption (p. 5): *(a) Input features $x_i$ are embedded and sent through the permutation masking layer to condition predictions on preceding columns, randomly shuffling column order per training batch. (b) Generation starts from a vector of zeros (blue) triggering successive generation of synthetic features; any column order can be realized at inference due to training-time permutations.*
* **Visual Inspection Details (`read_file`):**
  * **1(a) (`flat-model-trn.png`):** Inputs $x_1, x_2, x_3$ pass through `embedding layer 1` (orange), `embedding layer 2` (blue), `embedding layer 3` (white), concatenated as $[\mathbf{e}_{x_1}, \mathbf{e}_{x_2}, \mathbf{e}_{x_3}]$ (with $\mathbf{e}_{x_3}$ shaded purple), then enter `permutation masking layer`, which branches into three masked inputs:
    * Branch 1: $[\mathbf{0}_{\mathbf{e}_{x_1}}, \mathbf{0}_{\mathbf{e}_{x_2}}, \mathbf{0}_{\mathbf{e}_{x_3}}]$ → `regressor block 1` → `predictor layer 1` → $\hat{p}(x_1)$.
    * Branch 2: $[\mathbf{e}_{x_1}, \mathbf{0}_{\mathbf{e}_{x_2}}, \mathbf{0}_{\mathbf{e}_{x_3}}]$ → `regressor block 2` → `predictor layer 2` → $\hat{p}(x_2 \mid x_1)$.
    * Branch 3: $[\mathbf{e}_{x_1}, \mathbf{e}_{x_2}, \mathbf{0}_{\mathbf{e}_{x_3}}]$ → `regressor block 3` → `predictor layer 3` → $\hat{p}(x_3 \mid x_1, x_2)$.
  * **1(b) (`flat-model-gen.png`):** Starts from blue-shaded zero vector $[\mathbf{0}_{\mathbf{e}_{x_1}}, \mathbf{0}_{\mathbf{e}_{x_2}}, \mathbf{0}_{\mathbf{e}_{x_3}}]$ → `regressor block 1` → `predictor layer 1` → $\hat{p}(x_1)$ → `random draw 1` → $x_1^{(k)}$, fed back via `embedding layer 1` into both Branch 2 ($[\mathbf{e}_{x_1}, \mathbf{0}_{\mathbf{e}_{x_2}}, \mathbf{0}_{\mathbf{e}_{x_3}}]$) and Branch 3; `random draw 2` produces $x_2^{(m)}$, fed back via `embedding layer 2` into Branch 3 ($[\mathbf{e}_{x_1}, \mathbf{e}_{x_2}, \mathbf{0}_{\mathbf{e}_{x_3}}]$), yielding `random draw 3` → $x_3^{(n)}$. Note `embedding layer 3` is omitted in 1(b) because $x_3$ is the last column in order `[1, 2, 3]`.
* **Scientific Claim:** Illustrates parallel single-pass teacher-forced multi-task training via batch-level permutation masking vs. sequential column-by-column auto-regressive sampling during generation.

---

## Unused Image Asset: `flat-model-trn-nocolor.png`

* **Location:** `tex_src/images/flat-model-trn-nocolor.png` (not referenced in `paper.tex`, `main/*.tex`, or `appendix/*.tex`; absent from `2501.12012v2.pdf`).
* **Visual Inspection Details (`read_file`):** Identical node structure, arrows, and mathematical notation to `flat-model-trn.png` (Figure 1a), except rendered strictly in black-and-white with no color fills on `embedding layer 1`, `embedding layer 2`, or the $\mathbf{e}_{x_1}, \mathbf{e}_{x_2}, \mathbf{e}_{x_3}$ highlight boxes.

---

## Figure 2: Sequential Table Model with Flat Context (`sequential_model_with_context.png`)

* **PDF Location:** Section 3.6, p. 7 (`tex_src/main/framework.tex` L122–128; also appears commented out at L85–91).
* **Axes / Plotted Datasets / Plotted Models:** Non-empirical architecture diagram (no datasets, no numeric axes).
* **Caption & Text Claims:**
  * Caption (p. 7): *Training phase of a three-column TabularARGN sequential model with a two-column flat context, column order `[1, 2, 3]`. Sequential input features $x_{i;1:T}$ are embedded and sent through both the permutation masking layer and the history encoder block (blue) to condition on preceding columns and time steps. Flat context features $x_{ci}$ are ingested by the context processor (orange), encoded, compressed, and fed to all sequential column predictors.*
* **Visual Inspection Details (`read_file`):**
  * **Orange Context Processor branch:** $x_{c1}, x_{c2}$ → `embedding layer c1`, `embedding layer c2` → $[\mathbf{e}_{x_{c1}}, \mathbf{e}_{x_{c2}}]$ → `compression layer` → $\mathbf{c}_{\text{context}}$, routed to all 3 sequential branches.
  * **Sequential & Blue History branch:** $x_{1;1:T}, x_{2;1:T}, x_{3;1:T}$ → `embedding layer 1..3` → $[\mathbf{e}_{x_{1;1:T}}, \mathbf{e}_{x_{2;1:T}}, \mathbf{e}_{x_{3;1:T}}]$, which splits to:
    1. `permutation masking layer` (same-step column masking), and
    2. `temporal causal shift` (blue) → $[\mathbf{e}_{x_{1;0:T-1}}, \mathbf{e}_{x_{2;0:T-1}}, \mathbf{e}_{x_{3;0:T-1}}]$ → `history encoder` (LSTM per Section 3.5) → $\mathcal{H}_{0:T-1}$.
  * **Three regressor/predictor heads:**
    * Head 1 input: $[\mathbf{0}_{\mathbf{e}_{x_1}}, \mathbf{0}_{\mathbf{e}_{x_2}}, \mathbf{0}_{\mathbf{e}_{x_3}}, \mathcal{H}_{0:T-1}, \mathbf{c}_{\text{context}}]$ → $\hat{p}(x_{1;t=t'} \mid \mathcal{H}_{0:t'-1}, \mathbf{c}_{\text{context}})$, $t' \in [1, T]$.
    * Head 2 input: $[\mathbf{e}_{x_{1;1:T}}, \mathbf{0}_{\mathbf{e}_{x_2}}, \mathbf{0}_{\mathbf{e}_{x_3}}, \mathcal{H}_{0:T-1}, \mathbf{c}_{\text{context}}]$ → $\hat{p}(x_{2;t=t'} \mid x_{1,t=t'}, \mathcal{H}_{0:t'-1}, \mathbf{c}_{\text{context}})$, $t' \in [1, T]$.
    * Head 3 input: $[\mathbf{e}_{x_{1;1:T}}, \mathbf{e}_{x_{2;1:T}}, \mathbf{0}_{\mathbf{e}_{x_3}}, \mathcal{H}_{0:T-1}, \mathbf{c}_{\text{context}}]$ → $\hat{p}(x_{3;t=t'} \mid x_{1,t=t'}, x_{2,t=t'}, \mathcal{H}_{0:t'-1}, \mathbf{c}_{\text{context}})$, $t' \in [1, T]$.
  * **Minor notation inconsistency observed in diagram:** Regressor input boxes denote the whole sequence slice $\mathbf{e}_{x_{1;1:T}}$ and $\mathcal{H}_{0:T-1}$, while output boxes index individual steps $t' \in [1, T]$ with $\mathcal{H}_{0:t'-1}$.
* **Scientific Claim:** Demonstrates how TabularARGN unifies column-wise any-order auto-regression, temporal auto-regression (via causal-shifted LSTM history), and parent-table context conditioning in one parallel training pass.

---

## Figure 3: Main-Body Empirical Benchmark — Adult & Baseball (`results_mainbody.png`)

* **PDF Location:** Section 4, p. 8 (`tex_src/main/results.tex` L30–36, `\label{fig:results}`).
* **Layout & Axes:** 2×2 grid of bar charts.
  * **Top row Y-axis:** `TrainingTime [min]` (left panel range `0–105`; right panel range `0–1550`).
  * **Bottom row Y-axis:** `Accuracy` (range `0.0–1.0`, higher is better; Eq. 9 for Adult, Eq. 10 for Baseball).
  * **Left column (`adult (flat table)`):** 7 models along X-axis (ordered ascending by training time): `TabularARGN`, `TabularARGN - DP avg. ε=2.39`, `TabMT`, `TabSyn`, `CTGAN`, `STaSy`, `UnmaskingTrees`.
  * **Right column (`baseball (sequential table)`):** 6 models along X-axis (ordered ascending by training time): `TabularARGN`, `TabularARGN - DP avg. ε=3.83`, `ClavaDDPM`, `SDV/PARSynthesizer`, `RC-TGAN`, `REaLTabFormer`.
  * Green bars highlight `TabularARGN` and `TabularARGN - DP`; gray bars represent baselines.
* **Caption & Main-Text Claims:**
  * Caption (p. 8): Values are averages over **five** full training and generation runs; error bars denote **minimum and maximum** values (not SD). `UnmaskingTrees` runs on CPU (non-DL); TabularARGN CPU training on `Adult` takes approximately **2.5 minutes**.
  * Main text (Section 4.1, p. 7): On `Adult` (referred to as "24k rows", i.e. training rows), TabularARGN matches SOTA (`TabSyn`) in accuracy while beating all baselines in runtime by a large margin; with DP ($\epsilon \sim 2.5, \delta = 10^{-5}$), accuracy drops modestly and runtime stays well below baselines.
  * Main text (Section 4.2, p. 8): On `Baseball`, TabularARGN surpasses all baselines by nearly 10 percentage points; with DP ($\epsilon \sim 4, \delta = 10^{-5}$), it matches top baselines while training time increases by ~10× (exact ratio from bars: $36.61 / 3.06 = 11.96\times$) yet stays 1–2 orders of magnitude faster than baselines.
* **Plot-Read Exact Printed Bar Values (Printed Directly on Bars in `results_mainbody.png`):**

### Panel Left: `adult (flat table)`

| Model (X-axis label verbatim) | Printed Training Time [min] | Visual Error-Bar Range [min] (plot-read) | Printed Accuracy | Table 6 Accuracy (`Mean [Min, Max]`) |
| :--- | :---: | :---: | :---: | :---: |
| `TabularARGN` | **1.49** | ~[1.2, 1.8] | **0.98** | `0.98 [0.97, 0.98]` |
| `TabularARGN - DP` (`avg. ε=2.39`) | **4.56** | ~[3.8, 5.4] | **0.94** | `0.94 [0.93, 0.95]` |
| `TabMT` | **31.86** | ~[31.7, 32.0] | **0.96** | `0.96 [0.95, 0.96]` |
| `TabSyn` | **38.01** | ~[32.5, 43.3] | **0.98** | `0.98 [0.96, 0.98]` |
| `CTGAN` | **45.07** | ~[32.0, 67.5] | **0.76** *(Note 1)* | `0.77 [0.75, 0.78]` *(Note 1)* |
| `STaSy` | **85.58** | ~[84.9, 86.2] | **0.87** | `0.87 [0.85, 0.88]` |
| `UnmaskingTrees` | **98.31** | ~[97.5, 100.8] | **0.86** | `0.86 [0.83, 0.87]` |

*Note 1 (Paper-Internal Discrepancy):* `CTGAN` on `Adult` prints **`0.76`** on the Figure 3 bar, whereas Table 6 reports **`0.77 [0.75, 0.78]`** (consistent with exact midpoint $\approx 0.765$ rounded half-to-even in matplotlib vs. half-up in Table 6).

### Panel Right: `baseball (sequential table)`

| Model (X-axis label verbatim) | Printed Training Time [min] | Visual Error-Bar Range [min] (plot-read) | Printed Accuracy | Table 7 Accuracy (`Mean [Min, Max]`) |
| :--- | :---: | :---: | :---: | :---: |
| `TabularARGN` | **3.06** | ~[2.8, 3.3] | **0.88** | `0.88 [0.87, 0.89]` |
| `TabularARGN - DP` (`avg. ε=3.83`) | **36.61** | ~[32, 42] | **0.79** | `0.79 [0.78, 0.80]` |
| `ClavaDDPM` | **66.36** | ~[65, 68] | **0.79** | `0.79 [0.79, 0.80]` |
| `SDV/PARSynthesizer` | **187.01** | ~[185, 189] | **0.30** | `0.30 [0.29, 0.30]` |
| `RC-TGAN` | **692.33** | ~[681, 703] | **0.70** | `0.70 [0.69, 0.71]` |
| `REaLTabFormer` | **1498.92** | ~[1440, 1525] | **0.77** | `0.77 [0.77, 0.78]` |

* **Scientific Claim:** TabularARGN achieves parity with SOTA (`TabSyn`) on flat `Adult` at ~25× lower training time (`1.49` vs `38.01` min), and outperforms all sequential baselines on `Baseball` by ~9–11 percentage points while training 21×–490× faster (`3.06` min vs `66.36`–`1498.92` min).

---

## Figure 4: All Flat Datasets — Accuracy & Training Time (`results_flat.png`)

* **PDF Location:** Appendix G, p. 19 (`tex_src/appendix/further_results.tex` L11–16, `\label{fig:results_flat}`).
* **Layout & Axes:** 2×1 stacked grouped bar chart (note row order is **inverted** relative to Figure 3):
  * **Top panel Y-axis:** `Accuracy` (`0.0–1.0`, ticks every `0.2`).
  * **Bottom panel Y-axis:** `Training Time [min]` (`0–200`, ticks every `25`).
  * **X-axis (`Data Set`):** 4 dataset groups (`adult`, `acs-income`, `default`, `shoppers`), each with 7 bars in fixed order: `TabularARGN`, `TabularARGN - DP - avg. ε=<val>`, `TabMT`, `TabSyn`, `CTGAN`, `STaSy`, `UnmaskingTrees`.
* **Caption & Appendix G Text Claims:**
  * Caption (p. 19): Averages over **five** full training and generation runs; error bars show min/max. `UnmaskingTrees` runs on CPU (caption writes "UnmaskingTree" once and "UnmaskingTrees" once); TabularARGN on CPU for `Adult` takes ~2.5 min.
  * Appendix G text (p. 19): TabularARGN matches or slightly exceeds SOTA accuracy across all 4 flat datasets and always has the shortest training time (without DP). On `ACS-Income` (~700k training rows, exact 738,108), `UnmaskingTrees` hits OOM on 61 GiB RAM, `CTGAN` times out (>16 h), and `STaSy` finishes with "very low accuracy numbers" that the authors omit from publication.
* **Plot-Read Printed Labels (Inside Bars):**
  * `adult`: `TabularARGN - DP - avg. ε=2.39`
  * `acs-income`: `TabularARGN - DP - avg. ε=1.67`
  * `default`: `TabularARGN - DP - avg. ε=2.13`
  * `shoppers`: `TabularARGN - DP - avg. ε=2.22`
* **Plot-Read Training Times (Pixel-Calibrated Bar Tops — NOT Tabulated Anywhere in Paper):**
  * *Calibration check:* Linear pixel-to-value calibration on the bottom-panel Y-axis ticks (`0..200`, max fit residual `0.11 min`) reproduces all 7 printed `adult` training times from Figure 3 within `≤ 0.16 min` (`1.33` vs `1.49`, `4.44` vs `4.56`, `31.80` vs `31.86`, `38.01` vs `38.01`, `45.00` vs `45.07`, `85.56` vs `85.58`, `98.37` vs `98.31`). Accuracy bar heights match Table 6 verbatim.

| Dataset | Model | Accuracy (Table 6 verbatim) | Training Time [min] (Plot-Read Estimate) | Missing / Notes |
| :--- | :--- | :---: | :---: | :--- |
| `adult` | `TabularARGN` | `0.98 [0.97, 0.98]` | `1.49` *(exact Fig. 3)* | Pixel read: `~1.3` |
| `adult` | `TabularARGN-DP` | `0.94 [0.93, 0.95]` | `4.56` *(exact Fig. 3)* | `avg. ε=2.39` |
| `adult` | `TabMT` | `0.96 [0.95, 0.96]` | `31.86` *(exact Fig. 3)* | — |
| `adult` | `TabSyn` | `0.98 [0.96, 0.98]` | `38.01` *(exact Fig. 3)* | — |
| `adult` | `CTGAN` | `0.77 [0.75, 0.78]` | `45.07` *(exact Fig. 3)* | Wide error bar ~[32, 68] min |
| `adult` | `STaSy` | `0.87 [0.85, 0.88]` | `85.58` *(exact Fig. 3)* | — |
| `adult` | `UnmaskingTrees` | `0.86 [0.83, 0.87]` | `98.31` *(exact Fig. 3)* | CPU (`p3.2xlarge`) |
| `acs-income` | `TabularARGN` | `0.98 [0.98, 0.98]` | `~68.7` | Visual err bar ~[57, 81] min |
| `acs-income` | `TabularARGN-DP` | `0.96 [0.96, 0.96]` | `~178.1` | `avg. ε=1.67`; **slower than TabMT & TabSyn**; err bar ~[142, 195] min |
| `acs-income` | `TabMT` | `0.97 [0.97, 0.97]` | `~157.4` | Tight err bar ~[157, 158] min |
| `acs-income` | `TabSyn` | `0.95 [0.94, 0.96]` | `~121.7` | Visual err bar ~[119, 131] min |
| `acs-income` | `CTGAN` | `-` | *(missing / 0-height bar)* | Timeout >16 h |
| `acs-income` | `STaSy` | `-` | *(missing / 0-height bar)* | Finished w/ very low accuracy; omitted by authors |
| `acs-income` | `UnmaskingTrees` | `-` | *(missing / 0-height bar)* | OOM on 61 GiB RAM |
| `default` | `TabularARGN` | `0.92 [0.91, 0.93]` | `~2.9` | Tight err bar |
| `default` | `TabularARGN-DP` | `0.84 [0.83, 0.85]` | `~7.4` | `avg. ε=2.13`; err bar ~[3, 12] min |
| `default` | `TabMT` | `0.93 [0.92, 0.95]` | `~26.0` | Tight err bar |
| `default` | `TabSyn` | `0.95 [0.94, 0.96]` | `~7.7` | Highest accuracy; runtime near TabularARGN-DP |
| `default` | `CTGAN` | `0.77 [0.76, 0.78]` | `~35.5` | Visual err bar ~[26, 44] min |
| `default` | `STaSy` | `0.89 [0.85, 0.91]` | `~61.9` | Visual err bar ~[59, 64] min |
| `default` | `UnmaskingTrees` | `0.78 [0.78, 0.78]` | `~171.0` | CPU; err bar ~[169, 174] min |
| `shoppers` | `TabularARGN` | `0.95 [0.95, 0.95]` | `~1.0` | Tight err bar |
| `shoppers` | `TabularARGN-DP` | `0.85 [0.82, 0.89]` | `~4.8` | `avg. ε=2.22`; err bar ~[3, 6] min |
| `shoppers` | `TabMT` | `0.94 [0.91, 0.95]` | `~9.5` | Tight err bar |
| `shoppers` | `TabSyn` | `0.94 [0.93, 0.95]` | `~6.2` | Tight err bar |
| `shoppers` | `CTGAN` | `0.86 [0.83, 0.88]` | `~15.7` | Visual err bar ~[11, 22] min |
| `shoppers` | `STaSy` | `0.80 [0.71, 0.86]` | `~45.2` | Visual err bar ~[43, 47] min |
| `shoppers` | `UnmaskingTrees` | `0.76 [0.76, 0.76]` | `~33.6` | CPU; tight err bar |

* **Scientific Claim:** Non-DP TabularARGN consistently achieves the lowest training time across all 4 flat datasets while matching or slightly surpassing SOTA (`TabSyn`, `TabMT`) in accuracy (trailing `TabSyn` by 3 percentage points on `Default`: `0.92` vs `0.95`, and leading on `ACS-Income`: `0.98` vs `0.95` and `Shoppers`: `0.95` vs `0.94`). DP-SGD accuracy loss shrinks on large datasets (`ACS-Income`: `0.98 → 0.96`), though DP training time (`~178 min`) exceeds non-DP `TabSyn` (`~122 min`) and `TabMT` (`~157 min`) on `ACS-Income`.

---

## Figure 5: All Sequential Datasets — Accuracy & Training Time (`results_seq.png`)

* **PDF Location:** Appendix G, p. 20 (`tex_src/appendix/further_results.tex` L107–112, `\label{fig:results_seq}`).
* **Layout & Axes:** 2×1 stacked grouped bar chart (row order inverted relative to Figure 3):
  * **Top panel Y-axis:** `Accuracy` (`0.0–1.0`, ticks every `0.2`).
  * **Bottom panel Y-axis:** `Training Time [min]` (`0–1550`, ticks every `200` up to `1400`).
  * **X-axis (`Data Set`):** 3 dataset groups (`baseball`, `california`, `berka`), each with 6 bars in fixed order: `TabularARGN`, `TabularARGN - DP - avg. ε=<val>`, `ClavaDDPM`, `RC-TGAN`, `REaLTabFormer`, `SDV/PARSynthesizer`. (Note: bar order differs from Figure 3 right column, where `SDV/PARSynthesizer` was placed 4th instead of 6th.)
* **Caption & Appendix G Text Claims:**
  * Caption (p. 20): *"Reported values are averages over **at least three** full training and generation runs, error bars indicate the minimum and maximum values."* **Contradiction:** Figure 3 caption (p. 8) and Table 7 caption (p. 23) both claim averages over **five** independent runs!
  * Caption & Appendix G text (p. 20): `RC-TGAN` fails on `Berka` (OOM) and `SDV/PARSynthesizer` fails on `California` (OOM). TabularARGN achieves the highest accuracy across all 3 sequential datasets and fastest training time except on `California`, where `ClavaDDPM` trains faster (`~76 min` vs `~97 min`) at substantially lower accuracy (`0.77` vs `0.99`). DP-SGD causes the sharpest accuracy drop on `Berka` (`0.79 → 0.45`), attributed to having only 2,250 training entities and long sequences.
* **Plot-Read Printed Labels (Inside Bars):**
  * `baseball`: `TabularARGN - DP - avg. ε=3.83`
  * `california`: `TabularARGN - DP - avg. ε=1.24`
  * `berka`: `TabARGN-DP - avg. ε=1.87` *(inconsistent abbreviated label `TabARGN-DP` vs `TabularARGN - DP` on other datasets)*
* **Plot-Read Training Times (Pixel-Calibrated Bar Tops — NOT Tabulated Anywhere in Paper):**
  * *Calibration check:* Linear pixel-to-value calibration on the bottom-panel Y-axis ticks (`0..1400`, max fit residual `0.84 min`) reproduces all 6 printed `baseball` training times from Figure 3 within `≤ 0.50 min` (`2.72` vs `3.06`, `36.14` vs `36.61`, `66.52` vs `66.36`, `692.31` vs `692.33`, `1498.86` vs `1498.92`, `186.51` vs `187.01`). Accuracy bar tops match Table 7 verbatim (including `ClavaDDPM` on `berka` at `~0.492` despite the `(0.63+0.63+0.38)/3 = 0.547` arithmetic discrepancy in Table 7!).

| Dataset | Model | Accuracy (Table 7 verbatim) | Training Time [min] (Plot-Read Estimate) | Missing / Notes |
| :--- | :--- | :---: | :---: | :--- |
| `baseball` | `TabularARGN` | `0.88 [0.87, 0.89]` | `3.06` *(exact Fig. 3)* | Pixel read: `~2.7` |
| `baseball` | `TabularARGN-DP` | `0.79 [0.78, 0.80]` | `36.61` *(exact Fig. 3)* | `avg. ε=3.83` |
| `baseball` | `ClavaDDPM` | `0.79 [0.79, 0.80]` | `66.36` *(exact Fig. 3)* | — |
| `baseball` | `RC-TGAN` | `0.70 [0.69, 0.71]` | `692.33` *(exact Fig. 3)* | — |
| `baseball` | `REaLTabFormer` | `0.77 [0.77, 0.78]` | `1498.92` *(exact Fig. 3)* | Longest training (~25 h!) |
| `baseball` | `SDV/PARSynthesizer` | `0.30 [0.29, 0.30]` | `187.01` *(exact Fig. 3)* | — |
| `california` | `TabularARGN` | `0.99 [0.98, 0.99]` | `~96.9` | Visual err bar ~[87, 110] min |
| `california` | `TabularARGN-DP` | `0.94 [0.94, 0.94]` | `~309.5` | `avg. ε=1.24`; tight err bar |
| `california` | `ClavaDDPM` | `0.77 [0.77, 0.78]` | `~75.6` | **Faster than TabularARGN**; lower accuracy |
| `california` | `RC-TGAN` | `0.72 [0.69, 0.74]` | `~883.7` | Visual err bar ~[870, 895] min |
| `california` | `REaLTabFormer` | `0.89 [0.88, 0.92]` | `~576.9` | Visual err bar ~[535, 620] min |
| `california` | `SDV/PARSynthesizer` | `-` | *(missing / 0-height bar)* | OOM error |
| `berka` | `TabularARGN` | `0.79 [0.77, 0.80]` | `~4.2` | Tight err bar |
| `berka` | `TabularARGN-DP` | `0.45 [0.44, 0.47]` | `~22.5` | `avg. ε=1.87`; severe DP drop |
| `berka` | `ClavaDDPM` | `0.49 [0.49, 0.49]` | `~71.1` | Plot height `~0.492` matches Table 7 Accuracy (contradicts Table 7 components avg `0.547`) |
| `berka` | `RC-TGAN` | `-` | *(missing / 0-height bar)* | OOM error |
| `berka` | `REaLTabFormer` | `0.74 [0.73, 0.75]` | `~333.9` | Visual err bar ~[265, 365] min |
| `berka` | `SDV/PARSynthesizer` | `0.27 [0.26, 0.28]` | `~39.2` | Tight err bar |

* **Scientific Claim:** TabularARGN leads all sequential baselines in overall accuracy across `Baseball` (`0.88`), `California` (`0.99`), and `Berka` (`0.79`), while training faster than every baseline except `ClavaDDPM` on `California`. Note also that `REaLTabFormer` on `Baseball` took `1498.92 min` (~25.0 hours), exceeding the "16 hrs" cutoff mentioned in the Table 7 caption!
