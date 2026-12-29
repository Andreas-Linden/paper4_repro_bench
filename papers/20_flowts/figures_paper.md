# Figures Inventory — Paper #20: FlowTS (`arXiv:2411.07506v3`)

**Source:** Local arXiv `2411.07506v3.pdf` (10 pages; no compiled appendix) and `tex_src/fig/` (34 files total).  
**Epistemic boundary:** All captions, text claims, visual observations, and vector-calibrated curve coordinates are extracted strictly from local paper files (`2411.07506v3.pdf`, `tex_src/*.tex`, `tex_src/fig/*`). No external repository or web resource was consulted.

---

## Summary Table of All 8 Compiled Figures (15 Compiled Image Files + 19 Unused Assets)

| Compiled Figure | Image File(s) (`tex_src/fig/`) | PDF Page | LaTeX Label | Type | Status in Compiled PDF |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Figure 1** | `pipe002.png` | p. 1 | `fig:pipeline002` | Conceptual 3D trajectory comparison (DDPM vs. Rectified Flow) | Compiled |
| **Figure 2** | `pipe001.png` | p. 3 | `fig:pipeline001` | Method pipeline schematic (Unconditional Training & Conditional Sampling) | Compiled |
| **Figure 3** | `model.pdf` | p. 5 | `fig:model-architechure` | Model architecture diagram (Encoder-Decoder Transformer + Registers + RoPE + Decomposition) | Compiled |
| **Figure 4** | `train-infer-fid.pdf` | p. 5 | `fig:eff` | Empirical line plot (Energy FID vs. Train Epochs across $N \in \{30, 100, 200\}$) | Compiled |
| **Figure 5** | `timefid.pdf` | p. 6 | `timefid` | Empirical log-log line plot (Energy Context-FID vs. Inference time across $N \in \{1, 2, 4, 8, 16, 32\}$) | Compiled |
| **Figure 6** | `forcast.png` | p. 7 | `solar_demo` | Empirical qualitative trace (Solar forecasting `168 -> 24` single example) | Compiled |
| **Figure 7(a)** | `missing_rate_0.7_visualization.pdf` | p. 8 | `ksampling` | Empirical log-log line plot (MuJoCo 70% imputation MSE vs. $k$ and $N$) | Compiled |
| **Figure 7(b)** | `missing_rate_0.8_visualization.pdf` | p. 8 | `ksampling` | Empirical log-log line plot (MuJoCo 80% imputation MSE vs. $k$ and $N$) | Compiled |
| **Figure 7(c)** | `forcast_vis.pdf` | p. 8 | `ksampling` | Empirical log-log line plot (Solar forecasting MSE vs. $k$ and $N$) | Compiled |
| **Figure 8(a)** | `pca_visualization_FM-TS_with_box.png` | p. 8 | `fig:pca-fm-ts` (parent `tsne`) | Empirical 2D PCA scatter (FlowTS vs. Original, dataset unspecified) | Compiled |
| **Figure 8(b)** | `tsne_visualization_FM-TS.png` | p. 8 | `fig:tsne-fm-ts` (parent `tsne`) | Empirical 2D t-SNE scatter (FlowTS vs. Original, dataset unspecified) | Compiled |
| **Figure 8(c)** | `kernel_density_visualization_FM-TS.png` | p. 8 | `fig:kde-fm-ts` (parent `tsne`) | Empirical 1D KDE plot (FlowTS vs. Original, dataset unspecified) | Compiled |
| **Figure 8(d)** | `pca_visualization_Diffusion-TS_with_box.png` | p. 8 | `fig:pca-diffusion-ts` (parent `tsne`) | Empirical 2D PCA scatter (Diffusion-TS vs. Original, dataset unspecified) | Compiled |
| **Figure 8(e)** | `tsne_visualization_Diffusion-TS.png` | p. 8 | `fig:tsne-diffusion-ts` (parent `tsne`) | Empirical 2D t-SNE scatter (Diffusion-TS vs. Original, dataset unspecified) | Compiled |
| **Figure 8(f)** | `kernel_density_visualization_Diffusion-TS.png` | p. 8 | `fig:kde-diffusion-ts` (parent `tsne`) | Empirical 1D KDE plot (Diffusion-TS vs. Original, dataset unspecified) | Compiled |

### Complete Inventory of 19 Unused Image Assets in `tex_src/fig/` (Absent from Compiled PDF)

* **Draft/legacy pipeline & architecture figures (7):** `pipe-arxiv.png` (referenced only in commented-out `framework.tex` L207), `pipe927.pdf`, `pipe929.pdf`, `fm-ts.pdf`, `fm-ts1.pdf`, `fm-ts2.pdf`, `model.jpg` (raster duplicate of `model.pdf`).
* **Alternative/zoomed embedding plots (12):** `combined_image.png`, `pca_visualization_FM-TS.png`, `pca_visualization_FM-TS.pdf`, `pca_visualization_FM-TS_zoomed.png`, `pca_visualization_Diffusion-TS.png`, `pca_visualization_Diffusion-TS.pdf`, `pca_visualization_Diffusion-TS_zoomed.png`, `tsne_visualization_FM-TS.pdf`, `tsne_visualization_Diffusion-TS.pdf`, `kernel_density_visualization_FM-TS.pdf`, `kernel_density_visualization_Diffusion-TS.pdf`. *(Note: `relatedwork.tex` L49 also references `fig/pipe002.jpg` inside a commented-out block; no `.jpg` exists, only `pipe002.png`.)*

---

## Figure 1: Process Evolution Comparison (`pipe002.png`)

* **PDF Location:** Section 1 (Introduction), p. 1 (`tex_src/introduction.tex` L1–8, `\label{fig:pipeline002}`).
* **Caption & Text Claims:**
  * Caption (p. 1): *"Process evolution comparison. The evolution processes from initial state $Z_0 \sim \pi_0$ (blue) to final state $Z_1 \sim \pi_1$ (red) are visualized for both models. The intermediate states (purple) illustrate the continuous evolution between the two endpoints. Rectified Flow exhibits a linear transformation path, while DDPM demonstrates a curved trajectory from $Z_0$ to $Z_1$."*
  * Text (Section 1, p. 1): *"Unlike iterative denoising diffusion methods, FlowTS learns to transport the data distribution $\pi_0$ to the target $\pi_1$ via straight-line paths in the probability space."*
* **Plot-Read Observations:**
  * Two stacked 3D matplotlib wireframes on identical axes: `Time Series Index` (`0` to `100`, ticks every `20`) and amplitude (`-2` to `2`).
  * Top panel titled `DDPM:` $Z_t = \sqrt{\bar{\alpha}_t} Z_1 + \sqrt{1 - \bar{\alpha}_t} Z_0$, horizontal axis `Denoising Time` (`0.0` to `1.0`, ticks every `0.2`). Six intermediate slices transition from blue Gaussian noise at `0.0` to a red 1D random-walk-like trajectory at `1.0`; three black dotted lines tracing fixed time-series indices show gentle curvature.
  * Bottom panel titled `Rectified Flow:` $Z_t = t Z_1 + (1 - t) Z_0$, horizontal axis `Flow Time` (`0.0` to `1.0`). Same endpoints $Z_0, Z_1$; the three black dotted trajectories are straight lines.
  * **Notation observation:** Standard DDPM indexes clean data at $t = 0$ and noise at $t = T$ with $\bar{\alpha}_t$ decreasing in $t$; here the diagram reverses the time axis so `Denoising Time = 0.0` is pure noise $Z_0$ and `1.0` is clean $Z_1$, implying $\bar{\alpha}_t$ increases with $t$. Purely illustrative (synthetic 1D example, not from any benchmark dataset).

---

## Figure 2: FlowTS Pipeline (`pipe001.png`)

* **PDF Location:** Section 3.1/3.2, p. 3 (`tex_src/framework.tex` L42–51, `\label{fig:pipeline001}`).
* **Caption & Text Claims:**
  * Caption (p. 3): *"FlowTS pipeline. FlowTS is trained to learn an ODE to transport samples from $Z_0$ to $Z_1$ via a linear path. After training, through adaptive sampling, FlowTS can be applied to both unconditional and conditional generation. The details of sampling are included in Algorithm 1 and 2, respectively."*
  * Text (Section 3.2, p. 3): *"Once trained, the unconditional model can be directly applied to conditional generation tasks without requiring task-specific training for a separate conditional model."*
* **Plot-Read Observations:**
  * **Top-left dashed box (`Unconditional Training`):** Displays $Z_1 \rightarrow Z_{t_i} = t_i Z_1 + (1 - t_i) Z_0 \leftarrow Z_0$ and loss $\mathcal{L} = \mathbb{E}_{t \sim \text{Logit-Normal}}[\|Z_1 - Z_0 - G_\theta(Z_t, t)\|^2]$ (note subscript $\theta$ is present here, omitted in Eq. 5 in the prose). Below are 6 vertical time-series panels transitioning left-to-right from clean red ($Z_1$) to noisy blue ($Z_0$).
  * **Top-right arrows:** Hollow arrow labeled `Unconditional` points right to an ellipsis `...` (**unconditional sampling is not illustrated**). A curved downward hollow arrow labeled `Conditional` points into the bottom box (with a small stray black ink mark under the bend).
  * **Bottom dashed box (`Conditional Sampling`):** Inputs $M$, $Z_1 \odot M$, and $Z_0$ connect to two equations:
    $$\hat{Z} = \bigl(\hat{Z}_{t_j} + (1 - t_j) G_\theta(\hat{Z}_{t_j}, t_j)\bigr), \qquad \hat{Z}_{t_i} = t_i\bigl(\hat{Z} \odot (1 - M) + Z_1 \odot M\bigr) + (1 - t_i) Z_0,$$
    leading to output $\hat{Z}_1$. Below are 9 panels illustrating a horizontal observation mask (gray bands = observed, white bands = missing), masked ground truth $Z_1 \odot M$ (red inside gray bands, zeroed flat line inside white bands), Gaussian noise $Z_0$ (blue), and 6 progressive refinement steps filling in the missing white bands while preserving the gray observed bands.
  * **Discrepancy:** The diagram introduces distinct indices $t_j$ and $t_i$ without defining their relation (Algorithm 2 uses a single loop index $i$ and overwrites $\hat{\mathbf{Z}}_1$ directly).

---

## Figure 3: Model Architecture (`model.pdf`)

* **PDF Location:** Section 3.4 (Model Architecture), p. 5 (`tex_src/framework.tex` L245–253, `\label{fig:model-architechure}`).
* **Caption & Text Claims:**
  * Caption (p. 5): *"The FlowTS model builds on the standard Transformer architecture. The blue components represent the basic encoder-decoder structure, while the green components highlight novel additions, including attention registers, RoPE, Trend and Fourier Synthetic Layers. The model processes input $Z_t$ and timestep $t$ through $N$ encoder and $M$ decoder blocks to produce the drift force $v_t$ at time $t$."*
  * Text (Section 3.4, p. 4): Notes that Trend Synthetic Layers and Fourier Synthetic Layers are *"Inspired by (Yuan & Qiao, 2024)"* (Diffusion-TS) and *"decompos[e] the prediction target into residual, mean, trend, and seasonality components."*
* **Plot-Read Observations:**
  * **Inputs & Embedding:** Gold inputs `Z_t` and `t` feed into a blue `Embedding` block, which feeds both an encoder stack (`N×`) and a decoder stack (`M×`).
  * **Top-left legend & token inset:** `⊖ = Decompose`, `⊗ = Matrix Product`, `⊕ = Concat`. Inset shows 4 green `Register Token` bars concatenated with 8 blue `Original Token` bars.
  * **Encoder stack (`N×`, titled `Encoder Bolock` *[typo]*):** Concatenates `Register` via `⊕`; splits into V (direct to `Multi-Head Attention`) and Q/K (multiplied by `RoPE` via `⊗` before `Multi-Head Attention`), with residual skip to `Add & Norm`, followed by `Feed Forward` + residual `Add & Norm`. Note: `RoPE` is drawn *after* concatenating `Register` tokens (whether register tokens receive positional rotation is not clarified in the text).
  * **Decoder stack (`M×`, titled `Decoder Bolock` *[typo]*):**
    * Self-attention sub-block: `Register` (`⊕`) → `RoPE` (`⊗` on Q/K) → `Masked Multi-Head Attention` → `Add & Norm`. *(Presence of causal "Masked" attention in a non-autoregressive continuous flow model is inherited visually from the standard Transformer diagram and unaddressed in text.)*
    * Cross-attention sub-block: Concatenates green `Register` tokens to both encoder outputs (`Register → ⊕`) and decoder self-attention outputs (`⊕ ← Register`) before `Multi-Head Attention` → `Add & Norm`.
    * Decomposition head: Branches left to `Feed Forward` → blue box truncated as **`Add &`** (missing `Norm`) → `⊖` (`Decompose`) splitting into `Residual` and `Mean`; branches right to green `Projection Layer` → parallel `Trend Synthetic Layer` (`Trend`) and `Fourier Synthetic Layer` (`Seasonality`).
    * **Diagram defect on `Mean` output:** Gold output arrows merging into `v_t` at the top originate from **`Residual`, `Trend`, and `Seasonality` only** — the `Mean` block has **no outgoing arrow** to `v_t`, contradicting Section 3.4 text stating that prediction is decomposed into residual, mean, trend, and seasonality.
  * **Attribution discrepancy:** The caption highlights `Trend` and `Fourier Synthetic Layers` in green as *"novel additions"*, although Section 3.4 text explicitly credits them to Diffusion-TS (Yuan & Qiao, 2024).
  * **Typos observed:** `Encoder Bolock`, `Decoder Bolock`, truncated `Add &`, and LaTeX label `\label{fig:model-architechure}`.

---

## Figure 4: Training Efficiency — FID vs. Train Epochs on Energy (`train-infer-fid.pdf`)

* **PDF Location:** Section 4.2 (Higher Efficiency), p. 5 (`tex_src/experiment.tex` L59–66, `\label{fig:eff}`).
* **Caption & Text Claims:**
  * Caption (p. 5): *"FID curves of FlowTS and Diffusion-TS on Energy dataset across training epochs (2,500–25,000) and sampling steps. FlowTS demonstrates superior efficiency, achieving lower FID scores with fewer training and sampling epochs."*
  * Text (Section 4.2, p. 5): *"As shown in Figure 4, FlowTS consistently outperforms Diffusion-TS in achieving superior FID scores, with training iterations ranging from 2,500 to 25,000. Remarkably, FlowTS achieves superior performance with only 30 sampling iterations ($N=30$) after just 2,500 training iterations, whereas Diffusion-TS fails to reach the same level of efficiency even with 200 inference steps ($N=200$) after 10,000 training iterations."*
* **Plot-Read Observations (Exact Vector-Calibrated Values from `train-infer-fid.pdf`):**
  * **Plot title:** `FID Curves for Different Methods and Training Epochs & N`.
  * **Axes:** Linear X-axis `Train Epochs` (`2500` to `25000`, gridlines every `2500`; **no data point is plotted at `17500`** — only 9 checkpoints are evaluated); linear Y-axis `FID` (`0.0` to `~2.9`, gridlines `0.0, 0.5, 1.0, 1.5, 2.0, 2.5`). No error bars or seed counts shown. Sequence length is unspecified (final FIDs `~0.03` and `~0.08–0.10` match Table 1's 24-length Energy Context-FID of `0.031` and `0.089`).

| Train Epochs / Iters | Diffusion-TS (`N=30`) | Diffusion-TS (`N=100`) | Diffusion-TS (`N=200`) | FlowTS (`N=30`) | FlowTS (`N=100`) | FlowTS (`N=200`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2500` | `2.035` | `2.845` | `2.645` | `0.393` | `0.460` | `0.429` |
| `5000` | `0.712` | `0.715` | `0.887` | `0.259` | `0.261` | `0.221` |
| `7500` | `0.381` | `0.409` | `0.543` | `0.170` | `0.172` | `0.127` |
| `10000` | `0.474` | `0.494` | `0.615` | `0.098` | `0.067` | `0.070` |
| `12500` | `0.313` | `0.357` | `0.422` | `0.071` | `0.038` | `0.041` |
| `15000` | `0.215` | `0.200` | `0.193` | `0.057` | `0.034` | `0.030` |
| `20000` | `0.139` | `0.141` | `0.108` | `0.063` | `0.026` | `0.034` |
| `22500` | `0.142` | `0.106` | `0.136` | `0.061` | `0.030` | `0.021` |
| `25000` | `0.077` | `0.099` | `0.080` | `0.056` | `0.029` | `0.029` |

* **Discrepancies & Notable Patterns:**
  1. **Epochs vs. iterations terminology clash:** X-axis and caption refer to `Train Epochs` / `training epochs` (and caption writes *"sampling epochs"*), while Section 4.2 text calls them `training iterations`.
  2. **Selective NFE comparison in prose:** For Diffusion-TS at early checkpoints (`2500–12500`), $N=200$ actually yields *worse* FID than $N=30$ (`0.615` vs `0.474` at `10000`). While FlowTS (`N=30`, `2500`, FID `0.393`) does beat Diffusion-TS (`N=200`, `10000`, FID `0.615`), Diffusion-TS (`N=30`) already reaches `0.381` at `7500` — marginally lower than FlowTS (`N=30`, `2500`).
  3. **Missing checkpoint `17500`:** Straight line segments bridge `15000` directly to `20000`.

---

## Figure 5: Inference Efficiency — Context-FID vs. Inference Time on Energy (`timefid.pdf`)

* **PDF Location:** Section 4.2 (Higher Efficiency), p. 6 (`tex_src/experiment.tex` L154–160, `\label{timefid}`).
* **Caption & Text Claims:**
  * Caption (p. 6): *"Context-FID scores with different sampling iterations (1, 2, 4, 8, 16, 32) on Energy, measured against cumulative sampling time. FlowTS outperforms Diffusion-TS in both accuracy and sampling speed."*
  * Text (Section 4.2, p. 6): *"To assess inference efficiency, we measure the sampling time (seconds) on the Energy dataset with varying sampling steps (1, 2, 4, 8, 16, 32) for Diffusion-TS and FlowTS. As shown in Figure 5, FlowTS outperforms Diffusion-TS in both accuracy and sampling speed."*
* **Plot-Read Observations (Exact Vector-Calibrated Values from `timefid.pdf`):**
  * **Axes:** Log-log plot; X-axis `Inference time (seconds)` (`~1.2` to `100`, major ticks `2, 5, 10, 20, 50, 100`); Y-axis `FID` (`~0.014` to `0.5`, major ticks `0.02, 0.05, 0.1, 0.2, 0.5`). Two curves: `FlowTS` (blue circles) and `Diffusion-TS` (red circles), 6 points each left-to-right for $N \in \{1, 2, 4, 8, 16, 32\}$. Hardware/GPU, batch size, generated sample count, and sequence length are **unspecified**.

| Sampling Steps ($N$) | FlowTS Time (s) | FlowTS Time / Step (s) | FlowTS FID | Diffusion-TS Time (s) | Diffusion-TS Time / Step (s) | Diffusion-TS FID |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `2.282` | `2.282` | `0.2328` | `2.091` | `2.091` | `0.3064` |
| `2` | `4.565` | `2.283` | `0.0912` | `4.182` | `2.091` | `0.1562` |
| `4` | `9.130` | `2.283` | `0.0553` | `8.365` | `2.091` | `0.1625` |
| `8` | `18.259` | `2.282` | `0.0338` | `16.730` | `2.091` | `0.0887` |
| `16` | `36.518` | `2.282` | `0.0266` | `33.459` | `2.091` | `0.1013` |
| `32` | `73.037` | `2.282` | `0.0265` | `66.918` | `2.091` | `0.1010` |

* **Key Findings & Discrepancies:**
  1. **Per-step latency is 9.1% SLOWER for FlowTS than Diffusion-TS:** At every fixed $N \in \{1, 2, 4, 8, 16, 32\}$, FlowTS takes `2.282 s/step` vs. Diffusion-TS's `2.091 s/step` (consistent with adding RoPE and attention register tokens on top of the shared Transformer backbone). FlowTS's speed advantage holds strictly in **accuracy-normalized (Pareto) time**: e.g., FlowTS reaches FID `0.0912` at $N=2$ (`4.565 s`), roughly matching Diffusion-TS's best FID (`0.0887` at $N=8$, `16.730 s`, ~3.66× faster to reach FID ~0.09), and saturates at `0.0266` by $N=16$ (`36.518 s`), a quality level Diffusion-TS never reaches.
  2. **Exact linear scaling of plotted times:** Every doubling of $N$ multiplies the plotted X-coordinate by exactly `2.0000×` to 4 significant digits (`time / N = 2.2824 s` for FlowTS and `2.0912 s` for Diffusion-TS with zero fixed overhead or timing jitter), suggesting the X-axis times were computed as $N \times t_{\text{step}}$ rather than independently timed wall-clock runs.
  3. **Better than Table 1 at $N=16, 32$:** FlowTS reaches FID `0.0265` at $N=32$ (lower than Table 1's `0.031 ± 0.004`), while Diffusion-TS achieves `0.0887` at $N=8$ (matching Table 1's `0.089 ± 0.024`) before *degrading* to `0.101` at $N=16, 32$.

---

## Figure 6: Solar Forecasting Qualitative Example (`forcast.png`)

* **PDF Location:** Section 4.3 (Better Performance — Conditional Sampling), p. 7 (`tex_src/experiment.tex` L343–348, `\label{solar_demo}`).
* **Caption & Text Claims:**
  * Caption (p. 7): *"An example of solar forecasting results."*
  * Text (Section 4.3, p. 7): *"With a sequence length of 168, FlowTS achieved a MSE of 213 for the next 24 time points, significantly outperforming Diffusion-TS (375)... Figure 6 further illustrates the forecasting results, showing how FlowTS effectively captures the incoming peak in the future time series."*
* **Plot-Read Observations:**
  * Single 1D trace (one unspecified channel of the Solar dataset; X- and Y-axes have no labels or units).
  * X-axis ticks `0, 25, 50, 75, 100, 125, 150, 175, 200`; Y-axis ticks `0, 50, 100, 150, 200` (max ~230).
  * **Cyan (`History`):** Indices `0–167` (168 hourly points = 7 diurnal solar cycles with daytime peaks around `74, 75, 203, 125, 229, 230, 102` and flat `0` nighttime troughs).
  * **Green (`Ground Truth`):** Indices `167–191` (24 points, confirming total window length = **192**, i.e., `168 + 24`, clarifying the slightly ambiguous prose phrase *"With a sequence length of 168... for the next 24 time points"*). Sharp 8th peak reaches `~88` near index `178`, returning to flat `0` during nighttime (`167–172` and `183–191`).
  * **Red (`Prediction`):** Indices `167–191`. Captures the diurnal peak timing around index `178`, but **under-predicts the peak amplitude by ~36%** (`~56` vs. `~88`) and exhibits **spurious non-zero nighttime oscillations** (`~15–22` around indices `169–173` and `~18` around index `186`) where ground truth is identically `0`. No baseline prediction (e.g., Diffusion-TS) is plotted for comparison.

---

## Figure 7 (Subfigures 7a, 7b, 7c): Adaptive Sampling $k$-Selection & $N$ Sweep (`missing_rate_0.7_visualization.pdf`, `missing_rate_0.8_visualization.pdf`, `forcast_vis.pdf`)

* **PDF Location:** Section 4.4 (Further Experiments — $k$-selection), p. 8 (`tex_src/experiment.tex` L397–414, `\label{ksampling}`).
* **Caption & Text Claims:**
  * Main caption (p. 8): *"Conditional generation with different $k$"*
  * Subcaptions: (a) *"MSE with changing $N$ and $k$ on Mujoco dataset imputation tasks, with missing ratio 0.7"*; (b) *"MSE with changing $N$ and $k$ on Mujoco dataset imputation tasks, with missing ratio 0.8"*; (c) *"MSE with changing $N$ and $k$ on solar dataset forecasting tasks"*.
  * Text (Section 4.4, p. 8): *"In Fig. 7, we compare different values of $k \in (0, 1]$ for generation under varying numbers of sampling iterations $N_s$. We evaluate the imputation task on Mujoco and the forecasting task on Solar with missing ratios of 0.7 and 0.8. First, we demonstrate that adaptive sampling consistently achieves superior results across all settings. Second, we observe that as $k$ decreases, the MSE loss also decreases, indicating more stable inference. This suggests that a smaller $k$ can lead to better performance."*
* **Plot-Read Observations (Exact Vector-Calibrated Values from the 3 Vector PDFs):**
  * All three panels are **log-log plots**: X-axis `k` evaluated at the 6 dyadic grid points $k \in \{0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0\}$ (`2^-5` to `2^0`), Y-axis `MSE`. Each panel draws a horizontal dashed `Previous SOTA` reference line and marks the minimum with a red star labeled `Our SOTA`.

### Figure 7(a): MuJoCo Imputation (Missing Ratio 0.7) — `Previous SOTA: 2.70e-04`, `Our SOTA: 6.53e-05`

| $N$ | $k = 0.03125$ | $k = 0.0625$ | $k = 0.125$ | $k = 0.25$ | $k = 0.5$ | $k = 1.0$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `N=10` | `1.260e-03` | `7.021e-04` | `6.300e-04` | `8.566e-04` | `1.709e-03` | `4.118e-03` |
| `N=100` | **`6.530e-05` (★)** | `7.088e-05` | `8.454e-05` | `1.045e-04` | `1.520e-04` | `2.219e-04` |

### Figure 7(b): MuJoCo Imputation (Missing Ratio 0.8) — `Previous SOTA: 3.20e-04`, `Our SOTA: 1.35e-04`

| $N$ | $k = 0.03125$ | $k = 0.0625$ | $k = 0.125$ | $k = 0.25$ | $k = 0.5$ | $k = 1.0$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `N=10` | `4.419e-03` | `2.672e-03` | `2.283e-03` | `2.732e-03` | `5.084e-03` | `1.049e-02` |
| `N=100` | **`1.350e-04` (★)** | `1.444e-04` | `1.706e-04` | `2.131e-04` | `2.929e-04` | `4.501e-04` |

### Figure 7(c): Solar Forecasting (`168 -> 24`) — `Previous SOTA: 375`, `Our SOTA: 213`

| $N$ | $k = 0.03125$ | $k = 0.0625$ | $k = 0.125$ | $k = 0.25$ | $k = 0.5$ | $k = 1.0$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `N=10` | `6204.1` | `3923.6` | `2856.6` | `2394.8` | `2263.7` | `3406.2` |
| `N=100` | `1019.8` | `858.2` | `689.5` | `1054.0` | `1058.2` | `1522.9` |
| `N=200` | `483.2` | `463.9` | `514.0` | `650.8` | `772.3` | `1004.3` |
| `N=400` | `262.6` | `283.9` | `348.7` | `457.7` | `700.8` | `810.9` |
| `N=800` | **`213.0` (★)** | `226.3` | `256.1` | `325.1` | `443.6` | `559.8` |

* **Major Discrepancies Between Plot and Text Claims:**
  1. **Headline Solar MSE (`213`) requires $N = 800$ NFEs!** Abstract/Introduction/Conclusion claim FlowTS overcomes diffusion models' *"hundreds to thousands of drift function evaluations"* by *"eliminating iterative steps"*, yet Figure 7(c) shows that **$N = 10, 100,$ and $200$ ALL fail to beat Diffusion-TS (`375`) at every tested $k$**. Beating `375` requires $N = 400$ ($k \le 0.125$) or $N = 800$ ($k \le 0.25$), and the Table 3 headline `213` occurs specifically at **`N = 800, k = 0.03125`**. Similarly, Table 3 MuJoCo imputation headlines (`0.07e-3` = `6.53e-5` rounded; `0.14e-3` = `1.35e-4` rounded) occur at **`N = 100, k = 0.03125`**, while `N = 10` fails to beat previous SOTA by 2–10×.
  2. **Prose claim of monotonic improvement with smaller $k$ is false at lower $N$:** Section 4.4 states *"as $k$ decreases, the MSE loss also decreases"*, but for `N=10` (all 3 panels), `N=100` (Solar), and `N=200` (Solar), the curves are clearly **U-shaped** — reducing $k$ below the optimal turning point sharply *degrades* MSE (e.g., Solar `N=10` worsens from `2264` at $k=0.5$ to `6204` at $k=0.03125$; MuJoCo 70% `N=10` doubles from `6.30e-4` at $k=0.125$ to `1.26e-3` at $k=0.03125$).
  3. **Wrong `Previous SOTA` baseline in Figure 7(a):** Dashed line plots `2.70e-04` (Diffusion-TS), overlooking **`CSDI = 0.24e-3` (`2.40e-04`)** reported in Table 3 of the same paper.
  4. **Notation/phrasing errors:** Text writes `$N_s$` while plots use `$N$`; prose reads *"the forecasting task on Solar with missing ratios of 0.7 and 0.8"* (misplacing the MuJoCo missing-ratio modifier onto Solar).

---

## Figure 8 (Subfigures 8a–8f): Embedding Visualizations — PCA, t-SNE, KDE (`pca_visualization_*_with_box.png`, `tsne_visualization_*.png`, `kernel_density_visualization_*.png`)

* **PDF Location:** Section 4.4 (Further Experiments — Visualization), p. 8 (`tex_src/experiment.tex` L442–493, `\label{tsne}`).
* **Caption & Text Claims:**
  * Caption (p. 8): *"Embedding visualization comparison of generated sequences by FlowTS and Diffusion-TS methods relative to the target sequences using PCA, t-SNE, and Kernel Density Estimation. Here red indicates the target sequences, where blue indicates the generated sequences."*
  * Subcaptions: (a) `PCA (FlowTS)`, (b) `t-SNE (FlowTS)`, (c) `KDE (FlowTS)`, (d) `PCA (Diffusion-TS)`, (e) `t-SNE (Diffusion-TS)`, (f) `KDE (Diffusion-TS)`.
  * Text (Section 4.4, p. 8): *"To directly compare generated and target sequences, we follow the approach in (Yuan & Qiao, 2024), mapping both into an embedding space using PCA and t-SNE. As shown in Figure 8, the KDE for FlowTS aligns more closely with the target sequences, especially on the right slope, where Diffusion-TS exhibits noticeable fluctuations, further validating FlowTS's superior accuracy."*
* **Plot-Read Observations:**
  * **Dataset & sequence length completely UNSPECIFIED:** Neither the caption nor Section 4.4 names which of the 6–7 datasets or which sequence length is visualized.
  * **Cropped plot titles & legacy filenames:** All 6 PNGs show clipped black descender tips along the top axis border (from cropped-off matplotlib titles), and FlowTS files still carry the legacy draft prefix `FM-TS` (`*_FM-TS*.png`).
  * **PCA panels 8(a) vs. 8(d):** Axes `x-pca` (`~-0.9` to `~1.2`, ticks `-0.5, 0.0, 0.5, 1.0`) and `y_pca` (`-0.15` to `0.18`). Legend: red `Original`, blue `Synthetic`. Both panels contain an **unexplained bright magenta rectangle** spanning roughly `x ∈ [0.2, 1.0], y ∈ [-0.125, 0.088]` (never mentioned in caption or text; leftover zoom indicator corresponding to unused `*_zoomed.png` assets in `tex_src/fig/`). Inside this right-hand box (`x ∈ [0.5, 1.0]`), `Diffusion-TS` (8d) shows visible vertical striations/banding of blue synthetic points, whereas `FlowTS` (8a) spreads blue points more evenly across the red cloud.
  * **t-SNE panels 8(b) vs. 8(e):** Axes `x-tsne` (`-15` to `15`, ticks `-10, 0, 10`) and `y_tsne` (`-3` to `3`). **Not a shared projection:** the red `Original` point clouds have completely different global shapes in 8(b) (central body + separated right lobe with flat horizontal tails to `x = ±14`) vs. 8(e) (left peak at `x ≈ -8`, arched right lobe peaking at `y ≈ 2.1`, sharp downward dip to `y ≈ -0.9` at `x ≈ 11`), confirming separate t-SNE fits per model. Within each separate embedding, blue points closely overlap red points.
  * **KDE panels 8(c) vs. 8(f):** Unlabeled X-axis (`~0.22` to `~0.75`; ticks `0.2–0.7` in 8c vs. `0.3–0.7` in 8f); Y-axis `Data Density Estimate` (`0` to `~5.9`, top tick `5` in 8c vs. `0` to `6`, top tick `6` in 8f — mismatched tick grids).
    * **Comparison with prose claim:** On the right slope (`x ∈ [0.46, 0.58]`), `FlowTS` (8c) hugs the red `Original` curve closely, whereas `Diffusion-TS` (8f) sits systematically *below/left* of the red curve (a slight leftward shift/underestimation rather than prominent "fluctuations"). Near the main peak (`x ∈ [0.38, 0.46]`), `Original` has a slightly dipped multi-modal crown (`~5.1`, dip `~4.9`, `~5.45`, `~5.4`): `FlowTS` smooths this into a single higher peak (`~5.7` at `0.43`), while `Diffusion-TS` actually tracks the twin-peak dip (`~5.4`, dip `~5.2`, `~5.7`) at the cost of overshooting on the left shoulder (`x ∈ [0.33, 0.40]`). Both models mildly underestimate the minor right-tail hump at `x ≈ 0.60`.
