# Figures Inventory — Paper #15: DoppelGANger (`arXiv:1909.13403v5`)

**Source:** Local arXiv `1909.13403v5.pdf` (20 pages; ACM IMC '20 camera-ready preprint), `tex_src/main.tex`, `tex_src/sections_nsdi20_v1/*.tex`, and `tex_src/figure_nsdi20/` (71 PDF image files total).  
**Epistemic boundary:** All captions, text claims, visual inspections (`read_file`), and vector-verified plot values are extracted strictly from the local paper files. No external repository or web source was accessed.

---

## Summary Table of All 26 Compiled Figures (70 Unique Image Files / 72 `\includegraphics` Calls) + 1 Unused Asset

*(Note: Two image files—`google_cluster/length_hist/DoppelGANger/length_hist_NSDI2020.pdf` and `google_cluster/length_hist/RNN/length_hist_NSDI2020.pdf`—are compiled twice: once in main-body Figure 9 and again inside complete-baseline Appendix Figure 18.)*

| Compiled Figure | PDF Page | LaTeX File & Label | Image Asset(s) under `tex_src/figure_nsdi20/` | Type | Status in Compiled PDF |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **Figure 1** | p. 3 | `motivation_nsdi20_v1.tex` (`fig:wiki-autocorr`) | `wiki_web/autocorr_nsdi20_annotated.pdf` | Empirical line plot (WWT autocorrelation) | Compiled |
| **Figure 2** | p. 4 | `overview_nsdi20_v1.tex` (`fig:gans`, `fig:karras`) | `gan/gans.pdf` | Background schematic (canonical GAN) | Compiled |
| **Figure 3** | p. 5 | `design_nsdi20_v2.tex` (`fig:batch_gen`) | `batch_gen1.pdf`, `batch_gen2.pdf` | Architecture schematic (batch generation, $S=3$) | Compiled |
| **Figure 4** | p. 5 | `design_nsdi20_v2.tex` (`fig:s_param`) | `wiki_web/autocorr_mse_S.pdf` | Empirical ablation curve (MSE vs. $S$) | Compiled |
| **Figure 5** | p. 6 | `design_nsdi20_v2.tex` (`fig:modecollapse`) | `wiki_web/design_choice/autonormalization/{unnormalized,normalized},output-0,dim-0.pdf` (2 files) | Empirical sample trace plots (auto-normalization) | Compiled |
| **Figure 6** | p. 7 | `design_nsdi20_v2.tex` (`fig:(max+min)/2`) | `wiki_web/design_choice/{minmax,minmax+2nd_disd,TimeGAN,RCGAN}/_2.pdf` (4 files) | Empirical histograms (`(max+min)/2` ablation & baselines) | Compiled |
| **Figure 7** | p. 7 | `design_nsdi20_v2.tex` (`fig:architecture`) | `architecture.pdf` | Architecture schematic (full DoppelGANger workflow) | Compiled |
| **Figure 8** | p. 9 | `evaluation_nsdi20_v1.tex` (`fig:google-cluster-mea-corr`) | `google_cluster/measurement_correlation/0_2-annotated-flat.pdf` | Empirical CDF (GCUT CPU–memory Pearson corr.) | Compiled |
| **Figure 9** | p. 9 | `evaluation_nsdi20_v1.tex` (`fig:google-length-hist`) | `google_cluster/length_hist/{DoppelGANger,RNN}/length_hist_NSDI2020.pdf` (2 files) | Empirical histograms (GCUT sequence length, DG vs. RNN) | Compiled |
| **Figure 10** | p. 10 | `evaluation_nsdi20_v1.tex` (`fig:google-exit-hist`) | `google_cluster/attribute_hist/{DoppelGANger,Naive_GANs}/attribute0_hist_NSDI2020.pdf` (2 files) | Empirical histograms (GCUT end event type) | Compiled |
| **Figure 11** | p. 10 | `evaluation_nsdi20_v1.tex` (`fig:wiki-autocorr-mse-training-size`) | `wiki_web/training_size/autocorr_mse_training_size_median.pdf` | Empirical scatter + median line (WWT MSE vs. training size) | Compiled |
| **Figure 12** | p. 11 | `evaluation_nsdi20_v1.tex` (`fig:evaluation-set`) | `data_split.pdf` | Experimental split diagram ($A, A', B, B'$) | Compiled |
| **Figure 13** | p. 11 | `evaluation_nsdi20_v1.tex` (`fig:google-acc`) | `google_cluster/acc_NSDI2020.pdf` | Empirical grouped bar chart (GCUT TSTR accuracy) | Compiled |
| **Figure 14** | p. 12 | `evaluation_nsdi20_v1.tex` (`fig:cpu-ibm`) | `IBM/container-3_cpu-usage-pct_max_hist_combined_no_font.pdf` | Empirical log-density histograms (IBM max CPU %) | Compiled |
| *(Unused)* | — | *(none)* | `IBM/container-3_cpu-usage-pct_max_hist_combined.pdf` | Identical to Fig. 14 with embedded text fonts | **Not compiled** |
| **Figure 15** | p. 12 | `privacy.tex` (`fig:wiki-membership-num-training`) | `wiki_web/membership_num_training_NSDI2020.pdf` | Empirical curve (WWT membership inference vs. $N$) | Compiled |
| **Figure 16** | p. 13 | `privacy.tex` (`fig:dp_one`) | `auto-corr_15_arxiv.pdf` | Empirical 5-panel line plots (DP-DG WWT autocorr. vs. $\epsilon$) | Compiled |
| **Figure 17** | p. 18 | `app_implementation_v1.tex` (`fig:generation-flag`) | `generation_flag.pdf` | Schematic (variable-length generation flag & zero-padding) | Compiled |
| **Figure 18** | p. 19 | `app_fidelity_v1.tex` (`fig:google-length-hist-complete`) | `google_cluster/length_hist/{DoppelGANger,HMM,AR,RNN,Naive_GANs}/length_hist_NSDI2020.pdf` (5 files; 2 shared w/ Fig. 9) | Empirical histograms (GCUT sequence length, all 5 methods) | Compiled |
| **Figure 19** | p. 19 | `app_fidelity_v1.tex` (`fig:wiki-domain-hist`) | `wiki_web/attribute_hist/{DoppelGANger,Naive_GANs}/attribute0_hist_NSDI2020.pdf` (2 files) | Empirical histograms (WWT Wikipedia domain) | Compiled |
| **Figure 20** | p. 19 | `app_fidelity_v1.tex` (`fig:fcc-cdf-DSL`, `fig:fcc-cdf-cable`) | `FCC_MBA/cdf/cdf_dim1_value{0,3}_NSDI2020.pdf` (2 files) | Empirical CDFs (MBA 2-week bandwidth: DSL & Cable) | Compiled |
| **Figure 21** | p. 19 | `app_fidelity_v1.tex` (`fig:web-memorization`) | `wiki_web/memerization/{0,1,2}_{generated,real_0,real_1,real_2}.pdf` (12 files) | Qualitative nearest-neighbor traces (WWT page views) | Compiled |
| **Figure 22** | p. 19 | `app_fidelity_v1.tex` (`fig:google-memorization`) | `google_cluster/memerization/{0,1,2}_{generated,real_0,real_1,real_2}.pdf` (12 files) | Qualitative nearest-neighbor traces (GCUT CPU rate) | Compiled |
| **Figure 23** | p. 20 | `app_fidelity_v1.tex` (`fig:fcc-memorization`) | `FCC_MBA/memerization/{0,1,2}_{generated,real_0,real_1,real_2}.pdf` (12 files) | Qualitative nearest-neighbor traces (MBA byte counter) | Compiled |
| **Figure 24** | p. 20 | `app_downstream_v1.tex` (`fig:web-acc`) | `wiki_web/acc_NSDI2020.pdf` | Empirical grouped bar chart (WWT 500→50 forecasting $R^2$, TSTR) | Compiled |
| **Figure 25** | p. 20 | `app_downstream_v1.tex` (`fig:google-rank`) | `google_cluster/rank_NSDI2020.pdf` | Empirical grouped bar chart (GCUT algorithm ranking, TSTS) | Compiled |
| **Figure 26** | p. 20 | `app_downstream_v1.tex` (`fig:web-rank`) | `wiki_web/rank_NSDI2020.pdf` | Empirical grouped bar chart (WWT algorithm ranking, TSTS) | Compiled |

---

## Detailed Per-Figure Extraction

### Figure 1: Autocorrelation of Daily Page Views on WWT (`wiki_web/autocorr_nsdi20_annotated.pdf`)
* **PDF Location:** Section 2.2, p. 3 (`sections_nsdi20_v1/motivation_nsdi20_v1.tex` L80–88, `\label{fig:wiki-autocorr}`). Also referenced in Sections 3.3.2 & 5.2.
* **Axes:** X-axis: `Time lag (days)` (`0` to `~550`, ticks `0, 100, 200, 300, 400, 500`); Y-axis: `Autocorrelation` (`-0.65` to `1.05`, ticks `-0.50, -0.25, 0.00, 0.25, 0.50, 0.75, 1.00`).
* **Plotted Dataset:** Wikipedia Web Traffic (`WWT`, 50,000 training samples, $T = 550$ days).
* **Plotted Models (9 curves):** `Real` (orange), `DoppelGANger` (black), `RNN` (blue), `AR` (green), `HMM` (red), `Naive GAN` (gray), `TimeGAN` (purple), `RCGAN` (yellow), `MarketSimulator` (pink).
* **Caption & Paper-Text Claims:**
  * Caption: *"Autocorrelation of daily page views for Wikipedia Web Traffic dataset."*
  * Text (§2.2 p. 3, §5.2 p. 9): Real data exhibits short-term weekly periodicity and a long-term annual correlation peak around ~365 days. DoppelGANger captures both weekly spikes and the ~1-year peak, achieving **91.2% lower autocorrelation MSE** than the closest baseline (`RCGAN`, Table 3: `0.0009` vs `0.0103`). All baseline models fail to capture weekly and/or annual patterns.
* **Visual Inspection (`read_file`):**
  * `Real` (orange) starts near `~0.70` at lag 1, decays rapidly to `~0.0` by lag 100 with sharp 7-day periodic oscillations, dips slightly negative (`~-0.08`) around lag 180–220, rises to a distinct local annual peak at lag `~365` (`~+0.20`), and oscillates around `0.0` toward lag 549.
  * `DoppelGANger` (black) closely tracks `Real` across the entire 550-day horizon, including the 7-day spikes and the ~365-day peak (`~+0.15`), slightly dampening peak height at lag 365.
  * `RNN` (blue) preserves 7-day ripples but starts too high (`~0.96`) and decays slowly (`~0.50` at lag 120, `~0.10` at lag 300).
  * `AR` (green) starts at `~0.97` and decays smoothly/monotonically without weekly ripples or annual peak (`~0.35` at lag 350, `~0.06` at lag 550).
  * `HMM` (red) drops initially to `~0.58` around lag 40 and then climbs monotonically to `~0.97` at lag 550 (severe artifact).
  * `TimeGAN` (purple) drops from `~0.87` almost linearly to `~0.0` at lag 550 with no weekly or annual structure.
  * `RCGAN` (yellow) drops immediately to `~0.0` within ~15 days (consistent with mode collapse near `-1`).
  * `Naive GAN` (gray) fluctuates noisily around `0.0` with extreme high-lag variance (`+0.72` to `-0.58` near lag 540–550).
  * `MarketSimulator` (pink) starts near `~0.98`, falls below `0.0` around lag 110, bottoms out around `~-0.23` at lag 240, and remains negative/flat (`~-0.15` to `-0.10`) through lag 500.
* **Scientific Claim:** Demonstrates that DoppelGANger captures both short-term (weekly) and long-term (annual) temporal correlations over 550-step sequences where all classical and GAN/VAE baselines fail.

---

### Figure 2: Original GAN Architecture (`gan/gans.pdf`)
* **PDF Location:** Section 3.2, p. 4 (`sections_nsdi20_v1/overview_nsdi20_v1.tex` L57–69, `\label{fig:gans}`, duplicate unused label `\label{fig:karras}`).
* **Axes / Datasets / Models:** Non-empirical background schematic.
* **Caption & Paper-Text Claims:** *"Original GAN architecture from [49] (Goodfellow et al., 2014)."*
* **Visual Inspection (`read_file`):** Left: noise $z \in \mathbb{R}^d$ feeds into `Generator G` producing $x \in \mathbb{R}^p$; bottom-left `Data` box supplies real $x \in \mathbb{R}^p$; switch routes either synthetic or real $x$ into `Discriminator D` outputting `1 = real` / `0 = fake`.
* **Scientific Claim:** Pedagogical review of canonical GANs for the networking/systems audience.

---

### Figure 3: Standard RNN vs. Batch Generation (`batch_gen1.pdf`, `batch_gen2.pdf`)
* **PDF Location:** Section 4.1, p. 5 (`sections_nsdi20_v1/design_nsdi20_v2.tex` L26–38, `\label{fig:batch_gen}`).
* **Axes / Datasets / Models:** Non-empirical architecture diagram.
* **Caption & Paper-Text Claims:** *"(a) The usual way of generating time series. (b) Batch generation with $S=3$. The RNN is a single neural network, even though many units are illustrated. This unrolled representation conveys that the RNN is being used many times to generate samples."*
* **Visual Inspection (`read_file`):**
  * Panel (a) (`batch_gen1.pdf`): Unrolled RNN taking `Pass 1, Pass 2, Pass 3, Pass 4, ..., Pass T`, each emitting a single record `R_1, R_2, R_3, R_4, ..., R_T`.
  * Panel (b) (`batch_gen2.pdf`): Unrolled RNN taking `Pass 1, Pass 2, ..., Pass T/3`, where each pass emits a bracketed group of $S=3$ consecutive records (`{R_1, R_2, R_3}`, `{R_4, ...}`, `{..., R_T}`).
* **Scientific Claim:** Illustrates how generating $S$ records per RNN pass cuts unrolling depth by a factor of $S$ to mitigate RNN long-horizon forgetting.

---

### Figure 4: Autocorrelation MSE vs. Batch Parameter $S$ (`wiki_web/autocorr_mse_S.pdf`)
* **PDF Location:** Section 4.1, p. 5 (`sections_nsdi20_v1/design_nsdi20_v2.tex` L77–84, `\label{fig:s_param}`).
* **Axes:** X-axis: `S` (`0` to `50`, ticks `0, 10, 20, 30, 40, 50`); Y-axis: `Mean square error` (`~0.0003` to `0.0030`, ticks `0.001, 0.002, 0.003`).
* **Plotted Dataset & Model:** `WWT` dataset ($T=550$); `DoppelGANger` across 5 values of batch size $S$.
* **Caption & Paper-Text Claims:**
  * Caption: *"Error vs. batch parameter."*
  * Text (§4.1 p. 5): Shows MSE between autocorrelation of generated signals and real WWT data; even small $S > 1$ yields substantial improvement, with $S = 5$ performing best in practice (trade-off between fewer RNN passes and higher per-pass synthesis difficulty).
* **Plot-Read & Vector-Verified Exact Values (extracted from PDF line path):**

| Batch size $S$ | RNN Passes ($T/S$, $T=550$) | Autocorrelation MSE (exact PDF vector value) |
| :---: | :---: | :---: |
| `1` | `550` | `0.002889` |
| `5` | `110` | **`0.000430`** (minimum) |
| `10` | `55` | `0.000801` |
| `25` | `22` | `0.000642` |
| `50` | `11` | `0.001089` |

* **Anomaly / Observation:** Single curve with no error bars or run count disclosed; note that `MSE = 0.000430` at $S=5$ is lower than Table 3's median `0.0009` over 5 runs at 50,000 samples (consistent with Fig. 11 showing single runs ranging `0.000635–0.003230` at 50k, or a different run/split subset).
* **Scientific Claim:** Validates batch generation ($S > 1$) as a key driver of long-horizon autocorrelation fidelity, with an interior optimum around $S \in [5, 25]$.

---

### Figure 5: Mode Collapse Without vs. With Auto-Normalization (`wiki_web/design_choice/autonormalization/*.pdf`)
* **PDF Location:** Section 4.2, p. 6 (`sections_nsdi20_v1/design_nsdi20_v2.tex` L97–121, `\label{fig:modecollapse}`).
* **Subfigures:** Top (`unnormalized,output-0,dim-0.pdf`, overlaid label `Mode-collapsed`); Bottom (`normalized,output-0,dim-0.pdf`, overlaid label `Auto-normalized`).
* **Axes:** X-axis: time step `0` to `550` (unlabeled; ticks `0, 100, 200, 300, 400, 500`); Y-axis: overlaid label `Normalized page views` (`-1` to `~1.2`, ticks `-1, 0, 1`).
* **Plotted Dataset & Model:** `WWT` synthetic sample traces from `DoppelGANger` without vs. with per-sample auto-normalization.
* **Caption & Paper-Text Claims:**
  * Caption: *"Without auto-normalization, generated samples show telltale signs of mode collapse as they have similar shapes and amplitudes."*
  * Text (§4.2 p. 6): Traces are normalized and shifted to $[-1, 1]$. Without auto-normalization, generated samples collapse to homogeneous amplitudes/offsets; with auto-normalization, samples span a wide range of offsets, amplitudes, and shapes.
* **Visual Inspection (`read_file`):**
  * Top (`Mode-collapsed`): ~8–10 overlaid colored traces all tightly clustered in `[-0.5, +0.3]` (except an initial dip to `-0.7` near $t=10$), nearly indistinguishable in mean level and variance.
  * Bottom (`Auto-normalized`): ~8–10 distinct colored traces spanning offsets from `~-0.6` (brown) through `~-0.3` (red/gray), `~0.0` (cyan/blue/olive), `~+0.3` (pink), up to `~+0.6–0.9` (purple/orange) with varied volatility and trajectories.
  * **Out-of-Range Observation:** In the bottom (`Auto-normalized`) panel, several spikes of the orange and purple traces **exceed `+1.0`** (reaching `~+1.1`), even though text states data is normalized to `[-1, 1]`. This indicates no post-hoc range clamping is applied after rescaling normalized RNN outputs by the generated `(max ± min)/2` metadata.
* **Scientific Claim:** Qualitatively demonstrates that per-sample auto-normalization alleviates cross-sample amplitude/offset mode collapse.

---

### Figure 6: Distribution of `(max+min)/2` on WWT — Auxiliary Discriminator Ablation & Baselines (`wiki_web/design_choice/*/_2.pdf`)
* **PDF Location:** Section 4.3, p. 7 (`sections_nsdi20_v1/design_nsdi20_v2.tex` L246–257, `\label{fig:(max+min)/2}`). Also discussed in Section 5.2 (p. 9, where it is erroneously cited as `Figure 7` via `\ref{fig:architecture}`).
* **Subfigures (4 stacked histograms, top to bottom):**
  1. Panel (a): `wiki_web/design_choice/minmax/_2.pdf` — `DoppelGANger` **without** auxiliary discriminator.
  2. Panel (b): `wiki_web/design_choice/minmax+2nd_disd/_2.pdf` — `DoppelGANger` **with** auxiliary discriminator.
  3. Panel (c): `wiki_web/design_choice/TimeGAN/_2.pdf` — `TimeGAN`.
  4. Panel (d): `wiki_web/design_choice/RCGAN/_2.pdf` — `RCGAN` (**NOTE LEGEND BUG BELOW**).
* **Axes:** X-axis: normalized `(max+min)/2` in `[-1.0, 1.0]` (unlabeled; ticks `-1.0, -0.5, 0.0, 0.5, 1.0`); Y-axis: sample count (unlabeled; scales differ across panels: `0–3500` in (a), `0–2500` in (b), `0–7200` in (c), `0–45000` in (d)).
* **Caption & Paper-Text Claims:**
  * Caption: *"Distribution of (max+min)/2 of (a) DG without and (b) DG with the auxiliary discriminator, (c) TimeGAN, and (d) RCGAN (WWT data)."*
  * Text (§4.3 p. 7 & §5.2 p. 9): Adding the auxiliary discriminator substantially improves the `(max+min)/2` distribution, especially in the tails. `TimeGAN` captures the two modes but misses the tails. `RCGAN` suffers severe mode collapse with nearly all generated values near `-1`.
* **Visual Inspection (`read_file`):**
  * `Real` (blue) is bimodal with a broad left shoulder/mode near `-0.72` (count ~1250), trough around `-0.5`, main peak near `-0.23` (count ~2350), and right tail tapering to `+0.25`.
  * Panel (a) (`DG without aux D`): Spiky, over-concentrated near `-0.26` (peak ~3500) and `-0.72` (~1800), with a collapsed right tail terminating near `0.02`.
  * Panel (b) (`DG with aux D`): Smoothly tracks both modes and extends through the right tail (`0.0` to `+0.35`, with a tiny artifact bar at `+1.0` and `-1.0`), though slightly under-predicting the `-0.23` peak (~1850 vs ~2350).
  * Panel (c) (`TimeGAN`): Collapses into razor-sharp spikes at `-0.74` (~7200) and `-0.19` (~6200) plus a minor spike at `-0.50` (~1800), with **zero support** outside `[-0.76, -0.16]`.
  * Panel (d) (`RCGAN`): Almost all 50,000 samples collapse into 2 bins at `[-1.0, -0.96]` (peak ~45,000).
  * **PLOT LEGEND BUG (Panel d):** In `figure_nsdi20/wiki_web/design_choice/RCGAN/_2.pdf`, the embedded legend says **`TimeGAN`** instead of **`RCGAN`**, contradicting both the file path (`RCGAN/_2.pdf`) and the Figure 6 caption (`(d) RCGAN`).
  * **Panel labels `(a)–(d)` absent in graphic:** The LaTeX figure stacks the 4 PDFs without drawing `(a)`, `(b)`, `(c)`, `(d)` labels on the image.
* **Scientific Claim:** Demonstrates that the auxiliary metadata discriminator eliminates tail collapse in fake min/max metadata and outperforms TimeGAN and RCGAN in reproducing the amplitude/offset distribution on WWT.

---

### Figure 7: Architecture of DoppelGANger (`architecture.pdf`)
* **PDF Location:** Section 4.4, p. 7 (`sections_nsdi20_v1/design_nsdi20_v2.tex` L277–283, `\label{fig:architecture}`).
* **Axes / Datasets / Models:** Non-empirical architecture diagram.
* **Caption & Paper-Text Claims:** *"Architecture of DG highlighting key ideas and extensions to canonical GAN approaches."*
* **Visual Inspection (`read_file`):**
  * **Stage 1 (blue):** `Noise` → `Metadata Generator (MLP)` → `(A_1, ..., A_m)`. Annotated: *"Decoupling attributes + conditioned generation to capture relationships (4.3)"*.
  * **Stage 2 (orange):** `(A_1, ..., A_m)` + `Noise` → `Min/Max Generator (MLP)` → `(min±max)/2` *(note sign-order typo vs. text footnote 3 `(\max \pm \min)/2`)*. Annotated: *"Normalization to tackle mode collapse (4.2)"*.
  * **Stage 3 (green):** At each RNN pass, `(A_1, ..., A_m)` + `(min±max)/2` + per-pass `Noise` feed into `RNN` → emits batched records `R_1,...,R_S`, ..., `R_{T-s+1},...,R_T` *(note lowercase `s` typo vs. uppercase `S`)*. Annotated: *"RNN with batched generation for capturing temporal correlation (4.1)"*.
  * **Discriminators (bottom):**
    * `Auxiliary Discriminator` (yellow) takes **both** `(A_1, ..., A_m)` **and** `(min±max)/2` (golden bracket covers both boxes!), weighted by `× α`. Annotated: *"Auxiliary discriminator to improve fidelity (4.3)"*.
    * `Discriminator` (gray) takes all outputs `(A_1, ..., A_m)`, `(min±max)/2`, and `R_1, ..., R_T`, weighted by `× 1`.
    * Both feed into `Combined Discriminator` → `(float)` Real/Fake score.
* **Scientific Claim:** Summarizes the complete 3-stage decoupled generator + dual-discriminator WGAN-GP workflow of DoppelGANger.

---

### Figure 8: CDF of CPU–Memory Pearson Correlation on GCUT (`google_cluster/measurement_correlation/0_2-annotated-flat.pdf`)
* **PDF Location:** Section 5.2, p. 9 (`sections_nsdi20_v1/evaluation_nsdi20_v1.tex` L102–108, `\label{fig:google-cluster-mea-corr}`).
* **Axes:** X-axis: `Pearson correlation` (`-1.0` to `1.0`, ticks `-1.0, -0.5, 0.0, 0.5, 1.0`); Y-axis: `CDF` (`0.0` to `1.0`, ticks `0.0, 0.2, 0.4, 0.6, 0.8, 1.0`).
* **Plotted Dataset & Models:** `GCUT`; 6 curves: `Real` (solid blue), `DoppelGANger` (dotted orange), `RNN` (dashed green), `AR` (dash-dot red), `HMM` (dash-dot-dot purple), `Naive GAN` (long-dash-dot brown).
* **Caption & Paper-Text Claims:**
  * Caption: *"CDF of Pearson correlation between CPU rate and assigned memory usage from GCUT."*
  * Text (§5.2 p. 9): DoppelGANger closely mirrors the true correlation distribution compared to all baselines. *(Note text typo on L156: calls it "auto-correlation coefficient distribution" instead of cross-measurement Pearson correlation.)*
* **Visual Inspection (`read_file`):**
  * At $r = 0.0$ (fraction of tasks with negative CPU–memory correlation): `Real ≈ 0.05`, `DoppelGANger ≈ 0.06`, whereas `HMM ≈ 0.22`, `Naive GAN ≈ 0.22` (flat horizontal plateau from `-1.0` to `+0.48` indicating ~22% mass concentrated at `-1.0`!), `AR ≈ 0.25`, `RNN ≈ 0.34`.
  * At $r = +0.5$: `Real ≈ 0.22`, `DoppelGANger ≈ 0.19`, `Naive GAN ≈ 0.24`, `AR ≈ 0.42`, `RNN ≈ 0.48`, `HMM ≈ 0.51`.
  * At $r = +0.8$: `Real ≈ 0.45`, `DoppelGANger ≈ 0.40`, `Naive GAN ≈ 0.28` (then jumps steeply near `r = 1.0`), `AR ≈ 0.60`, `RNN ≈ 0.72`, `HMM ≈ 0.73`.
* **Scientific Claim:** Shows that DoppelGANger preserves cross-dimensional measurement correlations (CPU rate vs. assigned memory) far better than all baselines.

---

### Figure 9: Task Duration / Sequence Length Histogram on GCUT — DG vs. RNN (`google_cluster/length_hist/{DoppelGANger,RNN}/length_hist_NSDI2020.pdf`)
* **PDF Location:** Section 5.2, p. 9 (`sections_nsdi20_v1/evaluation_nsdi20_v1.tex` L140–150, `\label{fig:google-length-hist}`).
* **Subfigures:** Top (`DoppelGANger` vs `Real`); Bottom (`RNN` vs `Real`).
* **Axes:** X-axis: `0` to `50` (ticks `0, 10, 20, 30, 40, 50`; LaTeX overlaid label **`Task duration (seconds)`**); Y-axis: `Count` (`0–10000` top, `0–17000` bottom).
* **Plotted Dataset & Models:** `GCUT` (50,000 samples); `Real`, `DoppelGANger`, `RNN`.
* **Caption & Paper-Text Claims:**
  * Caption: *"Histogram of task duration for the Google Cluster Usage Traces. RNN-generated data misses the second mode, but DoppelGANger captures it."*
  * Text (§5.2 p. 9): DoppelGANger reproduces the bimodal task-duration distribution via its generation stop-flag, whereas RNN misses the second mode. TimeGAN is excluded because it copies the empirical training length distribution directly to truncate fixed-length generations.
* **Plot-Read & Vector-Verified Values (49 integer bars for lengths 1–49):**
  * **X-AXIS UNIT MISLABEL:** Appendix A states GCUT aggregates measurements **every 5 minutes (300 s)** and *"97.06% samples have length within 50."* The 49 integer bins sum to **`48,502`** real samples (`97.00%` of 50,000), proving the x-axis is **number of 5-minute measurement records ($T^i$)**, NOT seconds!
  * `Real` modes: length 2 = `9,952`, length 4 = `7,540`, length 3 = `7,345`, and **second distinct mode at length 9 ≈ `6,590`**; sum in `[1, 49]` = `48,502` / `50,000` (`97.0%`).
  * `DoppelGANger`: length 2 = `9,548`, length 4 = `7,725`, length 3 = `7,715`, second mode at length 9 ≈ `6,200`; sum in `[1, 49]` = `48,183` / `50,000` (`96.4%`).
  * `RNN`: massively over-predicts length 2 (`16,843`), under-predicts lengths 3–6 and misses the sharp mode at length 9 (`~2,629`), and only places `37,330` / `50,000` (`74.7%`) samples in `[1, 49]` (leaving `~12,670` samples with length $\ge 50$).
* **Scientific Claim:** Validates DoppelGANger's learned variable-length generation flag on bimodal sequence durations.

---

### Figure 10: End Event Type Histograms on GCUT (`google_cluster/attribute_hist/{DoppelGANger,Naive_GANs}/attribute0_hist_NSDI2020.pdf`)
* **PDF Location:** Section 5.2, p. 10 (`sections_nsdi20_v1/evaluation_nsdi20_v1.tex` L170–179, `\label{fig:google-exit-hist}`).
* **Subfigures:** Top (`DoppelGANger` vs `Real`); Bottom (`Naive GAN` vs `Real`).
* **Axes:** X-axis: `End Event Type` (`EVICT`, `FAIL`, `FINISH`, `KILL`); Y-axis: `Count` (`0–22500` top, `0–27000` bottom).
* **Caption & Paper-Text Claims:**
  * Caption: *"Histograms of end event types from GCUT."*
  * Text (§5.2 p. 9): HMM, AR, and RNN sample metadata directly from the empirical multinomial distribution (trivially exact). DoppelGANger closely learns the metadata distribution, while Naive GAN completely drops one category (`KILL`) due to mode collapse.
* **Plot-Read & Vector-Verified Exact Counts (total = `50,000` real and `50,000` synthetic samples):**

| End Event Type | `Real` Count | `DoppelGANger` Count | `Naive GAN` Count |
| :--- | :---: | :---: | :---: |
| `EVICT` | `6,529` | `6,194` | `5,765` |
| `FAIL` | `16,156` | `15,932` | `17,903` |
| `FINISH` | `21,276` | `22,349` | `26,332` |
| `KILL` | `6,039` | `5,525` | **`0`** (dropped) |
| **Total** | **`50,000`** | **`50,000`** | **`50,000`** |

* **Scientific Claim:** Demonstrates that DoppelGANger's decoupled metadata generator + auxiliary discriminator prevents categorical metadata mode collapse seen in Naive GAN.

---

### Figure 11: WWT Autocorrelation MSE vs. Number of Training Samples (`wiki_web/training_size/autocorr_mse_training_size_median.pdf`)
* **PDF Location:** Section 5.2, p. 10 (`sections_nsdi20_v1/evaluation_nsdi20_v1.tex` L221–226, `\label{fig:wiki-autocorr-mse-training-size}`).
* **Axes:** X-axis (log scale): `#Training samples` (ticks labeled `10^3`, `10^4`; actual points span `200` to `50,000`); Y-axis: `Mean square error` (`0.0000` to `0.0085`, ticks `0.0000, 0.0025, 0.0050, 0.0075`).
* **Plotted Dataset & Model:** `WWT`; `DoppelGANger` (5 independent runs per training size + blue line connecting medians).
* **Caption & Paper-Text Claims:**
  * Caption: *"Mean square error of autocorrelation of the daily page views v.s. number of training samples for WWT dataset. For each training set size, 5 independent runs are executed and their MSE are plotted in the figure. The line connects the median MSE of the 5 independent runs."*
  * Text (§5.2 p. 10): Autocorrelation MSE drops by **60%** as training data grows by 2 orders of magnitude; even at 500 samples (worst median for DG), DG (`0.0024`, Table 3) beats all baselines trained on 50,000 samples. Notes GAN training instability across runs.
* **Plot-Read & Vector-Verified Exact Values (5 individual runs + median per training size):**

| `#Training samples` | Median MSE (blue curve) | All 5 Independent Run MSEs (sorted ascending) |
| :---: | :---: | :--- |
| `200` | `0.002384` | `0.001115`, `0.002083`, `0.002384`, `0.002474`, `0.004307` |
| `500` | `0.002439` *(Table 3: `0.0024`)* | `0.000898`, `0.001904`, `0.002439`, `0.002856`, `0.006649` |
| `1,000` | `0.002405` | `0.000291`, `0.001325`, `0.002405`, `0.003222`, `0.004671` |
| `2,000` | `0.001991` | `0.001052`, `0.001317`, `0.001991`, `0.002838`, `0.002998` |
| `5,000` | `0.001053` | `0.000757`, `0.000916`, `0.001053`, `0.001218`, `0.003283` |
| `10,000` | `0.001674` | `0.000528`, `0.000786`, `0.001674`, `0.002158`, `0.008160` |
| `20,000` | `0.001205` | `0.000704`, `0.000908`, `0.001205`, `0.001225`, `0.001967` |
| `50,000` | `0.000905` *(Table 3: `0.0009`)* | `0.000635`, `0.000784`, `0.000905`, `0.000995`, `0.003230` |

* **Verification:** Median drop from `N=500` (`0.002439`) to `N=50,000` (`0.000905`) is **62.9%** (62.5% using rounded Table 3 values), confirming the paper's "60%" claim; notice run-to-run variance includes high outliers (`0.008160` at $N=10,000$, `0.003230` at $N=50,000$).
* **Scientific Claim:** Demonstrates strong sample efficiency alongside noticeable GAN run-to-run variance.

---

### Figure 12: Predictive Modeling & Algorithm Comparison Data Split (`data_split.pdf`)
* **PDF Location:** Section 5.2, p. 11 (`sections_nsdi20_v1/evaluation_nsdi20_v1.tex` L282–289, `\label{fig:evaluation-set}`).
* **Axes / Datasets / Models:** Non-empirical protocol schematic.
* **Caption & Paper-Text Claims:** *"Predictive modeling setup: Using training data $A$, we generate samples $B \cup B'$. Subsequent experiments train downstream tasks on $A$ or $B$, our training sets, and then test on $A'$ or $B'$."*
* **Visual Inspection (`read_file`):** Left box (`Real Data`) partitioned 50% / 50% into `A` and `A'`. `A` feeds into `Generative Model (e.g. GAN)` which generates `Generated Data` partitioned 50% / 50% into `B` and `B'`.
* **Scientific Claim:** Formalizes the clean 50/50 entity-level holdout split used to evaluate TSTR ($B \to A'$ vs. TRTR $A \to A'$) and TSTS algorithm ranking ($B \to B'$ vs. $A \to A'$).

---

### Figure 13: Event-Type Prediction Accuracy on GCUT — TSTR (`google_cluster/acc_NSDI2020.pdf`)
* **PDF Location:** Section 5.2, p. 11 (`sections_nsdi20_v1/evaluation_nsdi20_v1.tex` L308–316, `\label{fig:google-acc}`).
* **Axes:** X-axis: 5 classifiers (`MLP`, `NaiveBayes`, `LogisticRegression`, `DecisionTree`, `LinearSVM`); Y-axis: `Accuracy` (overlaid LaTeX label; ticks `0.0, 0.2, 0.4, 0.6, 0.8`).
* **Plotted Dataset & Models:** `GCUT` (train classifier on generated $B$ or real $A$, test on held-out real $A'$); 6 training sources: `Real`, `DoppelGANger`, `RNN`, `AR`, `HMM`, `Naive GAN` (with vertical error bars; statistic—SD vs. SE—and replicate count not stated in caption or text).
* **Caption & Paper-Text Claims:**
  * Caption: *"Event-type prediction accuracy on GCUT."*
  * Text (§5.2 p. 11): *"However, we find that **DG performs better than other baselines for all five classifiers**. For instance, on the MLP predictive model, DG-generated data has **43% higher accuracy** than the next-best baseline (AR), and **80% of the real data accuracy**."*
* **Plot-Read & Vector-Verified Exact Values (bar height ± half error-bar length from PDF vectors):**

| Classifier | `Real` ($A \to A'$) | `DoppelGANger` ($B \to A'$) | `RNN` | `AR` | `HMM` | `Naive GAN` | Best Synthetic Model |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `MLP` | `0.8220 ± 0.0008` | **`0.6631 ± 0.0126`** | `0.3852 ± 0.0127` | `0.4635 ± 0.0319` | `0.4084 ± 0.0009` | `0.3942 ± 0.0189` | `DoppelGANger` (+43.1% over AR; 80.7% of Real) |
| `NaiveBayes` | `0.3697 ± 0.0000` | `0.3465 ± 0.0339` | **`0.4092 ± 0.0594`** | `0.3849 ± 0.0200` | `0.1290 ± 0.0027` | `0.3601 ± 0.0246` | **`RNN`** *(DG is 4th of 5 synthetic!)* |
| `LogisticRegression` | `0.6893 ± 0.0000` | **`0.6489 ± 0.0109`** | `0.5095 ± 0.0034` | `0.3950 ± 0.0093` | `0.4243 ± 0.0005` | `0.4302 ± 0.0738` | `DoppelGANger` |
| `DecisionTree` | `0.8070 ± 0.0002` | `0.3722 ± 0.0412` | **`0.3864 ± 0.0275`** | `0.3568 ± 0.0272` | `0.3410 ± 0.0461` | `0.3629 ± 0.0179` | **`RNN`** *(DG is 2nd!)* |
| `LinearSVM` | `0.7127 ± 0.0000` | **`0.6718 ± 0.0102`** | `0.4938 ± 0.0043` | `0.3988 ± 0.0083` | `0.4228 ± 0.0005` | `0.4190 ± 0.0813` | `DoppelGANger` |

* **DIRECT PAPER-TEXT CONTRADICTION:** The text claims DG beats all baselines *"for all five classifiers"*, whereas the plotted bars show DG wins on only **3 of 5** (`MLP`, `LogisticRegression`, `LinearSVM`) and **loses to `RNN` on `DecisionTree`** (`0.3722` vs `0.3864`) and **loses to `RNN`, `AR`, and `Naive GAN` on `NaiveBayes`** (`0.3465` vs `0.4092`, `0.3849`, `0.3601`)! The abstract's headline *"up to 43% better fidelity"* comes specifically from the `MLP` relative gain: $(0.6631 - 0.4635)/0.4635 = 43.06\%$.
* **Scientific Claim:** Evaluates downstream TSTR predictive utility of synthetic GCUT data across 5 classifier families.

---

### Figure 14: IBM Cloud Container Maximum CPU Usage (`IBM/container-3_cpu-usage-pct_max_hist_combined_no_font.pdf`)
* **PDF Location:** Section 5.3, p. 12 (`sections_nsdi20_v1/evaluation_nsdi20_v1.tex` L364–371, `\label{fig:cpu-ibm}`).
* **Subfigures:** 2 stacked log-scale histograms: top (`real` vs `RNN`), bottom (`real` vs `DoppelGANger`).
* **Axes:** X-axis: `0` to `100` (unlabeled in figure; text states maximum CPU usage in percent); Y-axis (log scale): `~2×10^-4` to `~2×10^-1` (unlabeled; ticks `10^-3, 10^-2, 10^-1`, empirical probability density/frequency).
* **Plotted Dataset & Models:** Proprietary internal **IBM** cloud ML-service container resource usage dataset (`container-3`, metadata = container image name); `real`, `RNN`, `DoppelGANger`.
* **Caption & Paper-Text Claims:**
  * Caption: *"Maximum CPU usage."*
  * Text (§5.3 p. 12): IBM internally validated DG on container resource usage time series with container image name as metadata; DG closely matches the heavy-tailed peak CPU usage distribution.
* **Visual Inspection (`read_file`):**
  * `real` peaks near `12–16%` (`~0.055`), decays smoothly to `~5×10^-4` around `70–94%`, and exhibits a boundary spike near `98–100%` (`~2.8×10^-3`).
  * `RNN` (top) severely collapses below `22%` (peak `~0.15` around `8–10%`) with **zero generated mass above 22%**.
  * `DoppelGANger` (bottom) closely matches both the bulk (`0–60%`) and the heavy tail up to the `98–100%` boundary spike (`~2.2×10^-3`), with only minor underestimation around `90–96%`.
* **Scientific Claim:** External industrial validation of DoppelGANger's heavy-tail fidelity on a proprietary cloud container workload.

#### Unused Image Asset: `IBM/container-3_cpu-usage-pct_max_hist_combined.pdf`
* **Status:** Present in `tex_src/figure_nsdi20/IBM/` but **not referenced** in any `.tex` file or compiled into `1909.13403v5.pdf`.
* **Visual Inspection (`read_file`):** Visually identical to Figure 14 (`container-3_cpu-usage-pct_max_hist_combined_no_font.pdf`), differing only in keeping live PDF font glyphs rather than outlined vector paths (`_no_font`).

---

### Figure 15: Membership Inference Attack Success Rate vs. Training Set Size (`wiki_web/membership_num_training_NSDI2020.pdf`)
* **PDF Location:** Section 6.2, p. 12 (`sections_nsdi20_v1/privacy.tex` L28–35, `\label{fig:wiki-membership-num-training}`).
* **Axes:** X-axis (linear scale): `#Training samples` (`0` to `50,000`, ticks `0, 10000, 20000, 30000, 40000, 50000`); Y-axis: `Attack success rate` (`~0.49` to `1.02`, ticks `0.6, 0.8, 1.0`).
* **Plotted Dataset & Model:** `WWT`; LOGAN membership inference attack (Hayes et al., 2019) against `DoppelGANger`.
* **Caption & Paper-Text Claims:**
  * Caption: *"Membership inference attack against DG in WWT dataset vs. training set size."*
  * Text (§6.2 p. 13): Naive random guessing gives `50%`. At full training size (`50,000`), attack success rate is **`51%`**; as training set shrinks, vulnerability climbs sharply, reaching **`99.5%`** at `200` training samples.
* **Plot-Read & Vector-Verified Exact Values (extracted from PDF line path):**

| `#Training samples` | Attack Success Rate (exact PDF vector value) | Percentage |
| :---: | :---: | :---: |
| `200` | `0.9950` | **`99.50%`** *(text: `99.5%`)* |
| `500` | `0.9020` | `90.20%` |
| `1,000` | `0.9120` | `91.20%` |
| `2,000` | `0.7420` | `74.20%` |
| `5,000` | `0.5932` | `59.32%` |
| `10,000` | `0.5288` | `52.88%` |
| `20,000` | `0.5190` | `51.90%` |
| `50,000` | `0.5108` | **`51.08%`** *(text: `51%`)* |

* **Scientific Claim:** Shows that training DoppelGANger on larger datasets suppresses LOGAN membership inference attacks nearly to chance (`51.1%` at $N=50\text{k}$), countering conventional subsampling heuristics.

---

### Figure 16: Autocorrelation of DP-GAN DoppelGANger Across Privacy Budgets $\epsilon$ (`auto-corr_15_arxiv.pdf`)
* **PDF Location:** Section 6.2, p. 13 (`sections_nsdi20_v1/privacy.tex` L40–47, `\label{fig:dp_one}`).
* **Layout & Axes:** 5 side-by-side panels (`Time lag (days)` `0–550` on X; `Autocorrelation` `-0.25` to `1.00` on Y), each comparing `Real` (red) vs `DoppelGANger` (black) trained with TensorFlow Privacy DP-SGD evaluated at **epoch 15** (paper notes fidelity worsens further after epoch 15; $\delta$, noise multiplier, and clipping norm are **not reported**).
* **Plotted $\epsilon$ Values (exact panel titles from visual/OCR inspection):**
  1. `ε=1.87e+08`: Tracks `Real` closely (weekly oscillations and ~365-day peak preserved; virtually non-private).
  2. `ε=1.64e+06`: Tracks `Real` fairly closely with slight positive drift at lags 400–550 (still practically vacuous privacy).
  3. `ε=1.05e+01` (`10.5`): Catastrophic degradation — autocorrelation jumps to a flat noisy plateau around `0.65–0.85` across all lags `1–550`.
  4. `ε=1.45e+00` (`1.45`): Severely distorted — dips to `~-0.18` near lag 150, peaks prematurely around lag 320 (`~+0.32`), then spikes up to `~+0.82` near lag 550.
  5. `ε=4.56e-01` (`0.456`): Complete collapse into high-frequency noise spanning `~0.10–0.55` across lags `80–550`.
* **Caption & Paper-Text Claims:** *"Autocorrelation for real and DP-GANs with different values of $\epsilon$."* Text (§6.2 p. 13) argues DP-SGD destroys temporal structure even at weak privacy budgets ($\epsilon \approx 10.5$), whereas meaningful privacy requires $\epsilon \approx 1$.
* **Scientific Claim:** Demonstrates that off-the-shelf DP-GAN training (via TensorFlow Privacy) destroys temporal fidelity on WWT at any meaningful $\epsilon$.

---

### Figure 17: Generation Flag for Variable-Length Sequences (`generation_flag.pdf`)
* **PDF Location:** Appendix B, p. 18 (`sections_nsdi20_v1/app_implementation_v1.tex` L35–40, `\label{fig:generation-flag}`).
* **Axes / Datasets / Models:** Non-empirical data-encoding schematic.
* **Caption & Paper-Text Claims:** *"Generation flag for enabling variable length sequence."* Text (App. B p. 17) specifies appending a 2-dim softmax flag `[1, 0]` while continuing and `[0, 1]` at the final active record, then stopping unrolling when $p_1 < p_2$ and padding remaining steps with zeros.
* **Visual Inspection (`read_file`):** Illustrates a length-3 sequence with 2 measurement dimensions (`R_1=[0.8, 0.2]`, `R_2=[0.2, 0.0]`, `R_3=[1.0, 0.9]`) and 2-dim generation flags (`R_1=[1,0]`, `R_2=[1,0]`, `R_3=[0,1]`), followed by gray `Paddings` (`R_4, R_5, ...`) where **both measurements and generation flags are padded with `[0, 0]`** (note `[0, 0]` rather than `[0, 1]` for post-termination padding).
* **Scientific Claim:** Explains how DoppelGANger disambiguates genuine zero measurements from zero-padding in variable-length sequences.

---

### Figure 18: Complete GCUT Task Duration / Sequence Length Histograms (`google_cluster/length_hist/*/length_hist_NSDI2020.pdf`)
* **PDF Location:** Appendix C, p. 19 (`sections_nsdi20_v1/app_fidelity_v1.tex` L7–24, `\label{fig:google-length-hist-complete}`).
* **Subfigures (5 stacked panels):** `DoppelGANger` (identical file to Fig. 9 top), `HMM`, `AR`, `RNN` (identical file to Fig. 9 bottom), `Naive GAN`.
* **Axes:** Same as Figure 9 (`0–50`, mislabeled `Task duration (seconds)` instead of 5-min record count; `Count` on Y).
* **Plot-Read & Vector-Verified Comparison (49 integer bins, lengths 1–49, out of `50,000` samples):**
  * `Real`: sum in `[1, 49]` = `48,502`; peaks at length 2 (`9,952`), 4 (`7,540`), 3 (`7,345`), and second mode at length 9 (`~6,590`).
  * `DoppelGANger`: sum = `48,183`; captures both modes (`9,548` at len 2; `~6,200` at len 9).
  * `HMM`: sum = `49,925`; smooth geometric/exponential decay starting at len 2 (`5,226`), completely missing the length-9 mode and over-predicting lengths `10–30`.
  * `AR`: sum = `42,987`; sharp unimodal spike at len 3 (`17,058`) and len 2 (`11,467`), totally missing the len-9 mode (`~500`).
  * `RNN`: sum = `37,330`; sharp spike at len 2 (`16,843`), weak bump at len 9 (`~2,629`), excessive tail >49.
  * `Naive GAN`: sum = `49,787`; jagged collapsed spikes at len 10 (`13,000`), len 2 (`11,687`), len 9 (`10,499`), and spurious peaks at len 17 (`~2,000`) and len 34–35.
* **Scientific Claim:** Extends Figure 9 across all 5 generative methods supporting variable-length GCUT generation.

---

### Figure 19: Wikipedia Domain Metadata Histograms on WWT (`wiki_web/attribute_hist/{DoppelGANger,Naive_GANs}/attribute0_hist_NSDI2020.pdf`)
* **PDF Location:** Appendix C, p. 19 (`sections_nsdi20_v1/app_fidelity_v1.tex` L30–41, `\label{fig:wiki-domain-hist}`).
* **Subfigures:** Top (`DoppelGANger` vs `Real`); Bottom (`Naive GAN` vs `Real`).
* **Axes:** X-axis: 9 `Wikipedia domain` categories; Y-axis: `Count` (`0–8000` top, `0–22000` bottom).
* **Caption & Paper-Text Claims:** *"Histograms of Wikipedia domain from WWT dataset."* Text (App. C p. 18): DG learns the 9-class categorical distribution well, while Naive GAN fails dramatically.
* **Plot-Read & Vector-Verified Exact Counts (`50,000` real & `50,000` synthetic samples):**

| Wikipedia Domain | `Real` Count | `DoppelGANger` Count | `Naive GAN` Count |
| :--- | :---: | :---: | :---: |
| `commons.wikimedia.org` | `2,346` | `2,306` | `1` |
| `de.wikipedia.org` | `6,795` | `6,593` | `10` |
| `en.wikipedia.org` | `7,876` | `6,586` | `21,189` |
| `es.wikipedia.org` | `5,633` | `5,609` | `853` |
| `fr.wikipedia.org` | `6,653` | `7,470` | `13` |
| `ja.wikipedia.org` | `7,808` | `7,763` | `11,273` |
| `ru.wikipedia.org` | `5,689` | `5,510` | `60` |
| `www.mediawiki.org` | `1,614` | `1,848` | `32` |
| `zh.wikipedia.org` | `5,586` | `6,315` | `16,569` |
| **Total** | **`50,000`** | **`50,000`** | **`50,000`** |

* **Scientific Claim:** Confirms metadata mode collapse in Naive GAN (5 of 9 domains effectively dropped) vs. accurate 9-class recovery by DoppelGANger.

---

### Figure 20: Two-Week Total Bandwidth CDFs on FCC MBA — DSL & Cable (`FCC_MBA/cdf/cdf_dim1_value{0,3}_NSDI2020.pdf`)
* **PDF Location:** Appendix C, p. 19 (`sections_nsdi20_v1/app_fidelity_v1.tex` L63–81, `\label{fig:fcc-cdf-DSL}`, `\label{fig:fcc-cdf-cable}`).
* **Subfigures:** (a) DSL (`cdf_dim1_value0_NSDI2020.pdf`); (b) Cable (`cdf_dim1_value3_NSDI2020.pdf`).
* **Axes:** X-axis: `Bandwidth (GB)` (`0` to `60`, ticks `0, 10, 20, 30, 40, 50, 60`); Y-axis: `CDF` (`0.0` to `1.0`).
* **Plotted Models (6 curves):** `Real` (orange), `AR` (gray), `RNN` (blue), `HMM` (red), `DoppelGANger` (black), `Naive GAN` (green).
* **Caption & Paper-Text Claims:** *"Total bandwidth usage in 2 weeks in MBA dataset for (a) DSL and (b) cable users."* Quantitative Wasserstein-1 distances are given in Table 2 (`DSL`: DG `0.68` vs Naive GAN `1.14`, AR `1.34`, RNN `2.33`, HMM `3.46`; `Cable`: DG `0.74` vs Naive GAN `0.87`, RNN `2.46`, AR `6.57`, HMM `7.98`).
* **Visual Inspection (`read_file`):**
  * Panel (a) (`DSL`): Real median (CDF = 0.5) is at `~5.2 GB`, 90th percentile at `~15 GB`, reaching 1.0 by `~28 GB`. `DoppelGANger` tracks `Real` closely across the entire curve (slight step-flatness around `15–18 GB` due to small sample size in 300-home test/gen set). `HMM` overestimates bandwidth (median `~8.5 GB`, tail to `~42 GB`); `RNN` is overly concentrated (steep rise at `4–9 GB`); `AR` has a point mass near `0 GB` (`CDF(0) ≈ 0.16`).
  * Panel (b) (`Cable`): Real median is higher at `~13.5 GB`, 90th percentile at `~26 GB`, tail to `~58 GB`. Both `DoppelGANger` and `Naive GAN` closely track `Real`, whereas `HMM` and `AR` have ~19% point mass at `0 GB` (`CDF(0) ≈ 0.19`) and severely underestimate median bandwidth (`~5.5 GB` and `~8.8 GB`).
* **Scientific Claim:** Visual companion to Table 2 confirming DoppelGANger captures conditional metadata–measurement relationships (`technology` → 2-week bandwidth).

---

### Figures 21, 22, 23: Qualitative Memorization / Nearest-Neighbor Checks (`{wiki_web,google_cluster,FCC_MBA}/memerization/*.pdf`)
* **PDF Locations:**
  * **Figure 21** (WWT, p. 19, `app_fidelity_v1.tex` L88–121, `\label{fig:web-memorization}`): 3×4 grid (`12` PDFs) showing 3 uniformly sampled DG synthetic WWT daily page-view series (normalized, X `0–550`, Y in `[-1, 1]`, e.g., sample (a) in `[-1.0, -0.6]`) alongside their top-3 squared-error nearest neighbors from real training data.
  * **Figure 22** (GCUT, p. 19, `app_fidelity_v1.tex` L123–156, `\label{fig:google-memorization}`): 3×4 grid (`12` PDFs) showing 3 uniformly sampled DG synthetic GCUT normalized CPU rate traces (Y in `[0, 1]`, e.g., sample (a) has length 4 `[0..3]` with peak `~0.053`, while 1st nearest neighbor has length 3 `[0..2]` with peak `~0.055`) alongside top-3 nearest neighbors.
  * **Figure 23** (MBA, p. 20, `app_fidelity_v1.tex` L158–191, `\label{fig:fcc-memorization}`): 3×4 grid (`12` PDFs) showing 3 uniformly sampled DG synthetic MBA normalized traffic byte counter traces (X `0–55`, Y in `[0, 1]`, e.g., sample (a) in `[0.0, 0.30]`) alongside top-3 nearest neighbors.
* **Caption & Paper-Text Claims (§5.2 p. 10, App. C p. 18):** Following Arora & Zhang (2017), synthetic samples differ visibly and in squared error from their closest training neighbors on all three datasets, indicating DG learns underlying structure rather than verbatim memorization.
* **Visual Inspection (`read_file` on row (a) of each dataset):**
  * Confirms per-dataset normalization range used during training: `WWT` operates on `[-1, 1]`, while `GCUT` and `MBA` operate on `[0, 1]`.
  * On `WWT` and `GCUT`, generated trajectories clearly differ in fine-grained peaks/lengths from their 1st nearest neighbor.
  * On `MBA` sample (a), both generated and 1st nearest neighbor share synchronized spikes at time indices `t=24` (`~0.29` vs `~0.21`) and `t=47` (`~0.21` vs `~0.225`), reflecting dataset-wide calendar-aligned peaks across homes during the fixed 2-week measurement window (`10/01/2017–10/15/2017`), while differing in detailed baseline fluctuations.
  * *(Minor directory typo in source tree: folder named `memerization/`.)*
* **Scientific Claim:** Qualitative non-memorization check across all three public datasets.

---

### Figure 24: WWT Time-Series Forecasting $R^2$ — TSTR (`wiki_web/acc_NSDI2020.pdf`)
* **PDF Location:** Appendix D, p. 20 (`sections_nsdi20_v1/app_downstream_v1.tex` L16–21, `\label{fig:web-acc}`).
* **Axes:** X-axis: 4 regression models (`KernelRidge`, `LinearRegression`, `MLP (1 layer)`, `MLP (5 layers)`); Y-axis: $R^2$ (unlabeled in graphic; ticks `0.00, 0.25, 0.50, 0.75, 1.00`, bottom axis clipped at `~-0.05`).
* **Plotted Dataset & Models:** `WWT` (predict days `501–550` from days `1–500`; train on generated $B$ or real $A$, test on held-out real $A'$); 6 sources: `real data`, `DoppelGANger`, `RNN`, `AR`, `HMM`, `Naive GAN`.
* **Caption & Paper-Text Claims:**
  * Caption: *"Coefficient of determination for WWT time series forecasting. Higher is better."*
  * Text (App. D p. 20): DoppelGANger beats all baselines on all 4 regression models; RNN, AR, and Naive GAN occasionally have large negative $R^2$ clipped below the plot.
* **Plot-Read & Vector-Verified Exact Values (bar height ± half error-bar length from PDF vectors):**

| Regression Model | `real data` ($A \to A'$) | `DoppelGANger` ($B \to A'$) | `RNN` | `AR` | `HMM` | `Naive GAN` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `KernelRidge` (RBF) | `0.9090 ± 0.0000` | **`0.8809 ± 0.0065`** | `0.8545 ± 0.0151` | `0.8480 ± 0.0043` | `0.6601 ± 0.0258` | `0.2834 ± 0.0950` |
| `LinearRegression` | `0.9100 ± 0.0000` | **`0.7926 ± 0.0248`** | `-180535.39` *(clipped)* | `-0.3186` *(clipped; upper err bar to `+0.65`)* | `0.7190 ± 0.0174` | `-6.9701` *(clipped)* |
| `MLP (1 layer)` (100 units) | `0.9068 ± 0.0003` | **`0.8676 ± 0.0076`** | `0.7930 ± 0.0210` | `0.8001 ± 0.0021` | `0.6822 ± 0.0298` | `0.3525 ± 0.1253` |
| `MLP (5 layers)` (200 units ea.) | `0.9215 ± 0.0007` | **`0.8552 ± 0.0102`** | `0.7816 ± 0.0336` | `0.8306 ± 0.0063` | `0.3708 ± 0.1449` | `-0.7264` *(clipped)* |

* **Verification:** Unlike Figure 13 (GCUT), here DoppelGANger genuinely outperforms every baseline on all 4 regression models!
* **Scientific Claim:** Demonstrates superior TSTR forecasting utility on long-horizon (500→50 day) WWT traffic prediction.

---

### Figure 25: Ranking of End Event Type Prediction Algorithms on GCUT — TSTS (`google_cluster/rank_NSDI2020.pdf`)
* **PDF Location:** Appendix D, p. 20 (`sections_nsdi20_v1/app_downstream_v1.tex` L30–35, `\label{fig:google-rank}`).
* **Axes:** X-axis: 6 datasets (`real data`, `DoppelGANger`, `RNN`, `AR`, `HMM`, `Naive GAN` — note overlapping text `DoppelGANgerRNN` on X-axis); Y-axis: Accuracy (`0.00` to `1.00`, unlabeled).
* **Plotted Protocol:** Train each of the 5 classifiers on $B$ and test on $B'$ (TSTS), compared to ground-truth ranking $A \to A'$ (`real data`). Summarized by Spearman rank correlation in Table 5.
* **CRITICAL LEGEND BUG DISCOVERED (Cross-Checking Fig. 25 `real data` vs. Fig. 13 `Real`):**
  * The 5 `real data` bars in Figure 25 have exact heights `[0.8220, 0.8070, 0.7127, 0.6893, 0.3697]` — **identical to 4 decimal places** to Figure 13's `Real` accuracies sorted descending: **`[MLP, DecisionTree, LinearSVM, LogisticRegression, NaiveBayes]`**!
  * However, the Figure 25 **legend** lists the 5 bar colors in the **unsorted** order **`[MLP, NaiveBayes, LogisticRegr., DecisionTree, LinearSVM]`**! Thus bars 2–5 are mislabeled in the legend (`DecisionTree` labeled `NaiveBayes`, `LinearSVM` labeled `LogisticRegr.`, `LogisticRegression` labeled `DecisionTree`, `NaiveBayes` labeled `LinearSVM`).
* **Plot-Read & Vector-Verified Exact Values (bar height ± half error-bar length from PDF vectors):**

| Dataset (TSTS $B \to B'$, except `real data` $A \to A'$) | Bar 1 (`MLP`, legend `MLP`) | Bar 2 (true `DecisionTree`, legend `NaiveBayes`) | Bar 3 (true `LinearSVM`, legend `LogisticRegr.`) | Bar 4 (true `LogisticRegr.`, legend `DecisionTree`) | Bar 5 (true `NaiveBayes`, legend `LinearSVM`) | Exact Spearman $\rho$ vs `real` | Table 5 Reported $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `real data` | `0.8220 ± 0.0008` | `0.8070 ± 0.0002` | `0.7127 ± 0.0000` | `0.6893 ± 0.0000` | `0.3697 ± 0.0000` | `1.0000` | *(reference)* |
| `DoppelGANger` | `0.8558 ± 0.0078` | `0.7749 ± 0.0098` | `0.7664 ± 0.0083` | `0.7332 ± 0.0112` | `0.3580 ± 0.0375` | **`1.0000`** | `1.00` |
| `RNN` | `0.9656 ± 0.0022` | `0.9471 ± 0.0009` | `0.8909 ± 0.0041` | `0.8203 ± 0.0199` | `0.4898 ± 0.0667` | **`1.0000`** | `1.00` |
| `AR` | `0.7263 ± 0.0299` | `0.6611 ± 0.0266` | `0.5570 ± 0.0116` | `0.5471 ± 0.0138` | `0.4403 ± 0.0426` | **`1.0000`** | `1.00` |
| `HMM` | `0.4020 ± 0.0021` | `0.3148 ± 0.0017` | `0.4221 ± 0.0006` | `0.4238 ± 0.0005` | `0.1319 ± 0.0033` | **`0.1000`** | **`0.01`** *(TYPO!)* |
| `Naive GAN` | `0.9672 ± 0.0066` | `0.9812 ± 0.0033` | `0.7884 ± 0.0113` | `0.7391 ± 0.0064` | `0.4353 ± 0.0325` | **`0.9000`** | `0.90` |

* **TABLE 5 TRANSPOSITION TYPO PROVEN:** For $n = 5$ distinct ranks, Spearman $\rho = 1 - \frac{6\sum d_i^2}{120} = 1 - \frac{\sum d_i^2}{20}$ can only be a multiple of `0.10`. Computing $\rho$ directly on Figure 25's `HMM` mean bars (`ranks [3, 4, 2, 1, 5]` vs `[1, 2, 3, 4, 5]`, $\sum d_i^2 = 18$) gives **`0.10`**, proving Table 5's **`0.01`** is a digit-transposition typo of `0.10`!
* **Scientific Claim:** Visual backing for Table 5's GCUT algorithm-comparison rank correlation.

---

### Figure 26: Ranking of Traffic Prediction Algorithms on WWT — TSTS (`wiki_web/rank_NSDI2020.pdf`)
* **PDF Location:** Appendix D, p. 20 (`sections_nsdi20_v1/app_downstream_v1.tex` L37–42, `\label{fig:web-rank}`).
* **Axes:** X-axis: 6 datasets (`real data`, `DoppelGANger`, `RNN`, `AR`, `HMM`, `Naive GAN` — note overlapping `DoppelGANgerRNN` text); Y-axis: $R^2$ (`0.00` to `1.00`, unlabeled).
* **Plotted Models:** 4 regressors in legend (`MLP (5 layers)`, `LinearRegr.`, `KernelRidge`, `MLP (1 layer)` — correctly ordered matching `real data` descending $R^2$ from Fig. 24!).
* **Plot-Read & Vector-Verified Exact Values (bar height ± half error-bar length from PDF vectors):**

| Dataset (TSTS $B \to B'$, except `real data` $A \to A'$) | `MLP (5 layers)` | `LinearRegr.` | `KernelRidge` | `MLP (1 layer)` | Exact Spearman $\rho$ vs `real` | Table 5 Reported $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `real data` | `0.9215 ± 0.0007` | `0.9100 ± 0.0000` | `0.9090 ± 0.0000` | `0.9068 ± 0.0003` | `1.0000` | *(reference)* |
| `DoppelGANger` | `0.8375 ± 0.0311` | `0.8402 ± 0.0308` | `0.8312 ± 0.0309` | `0.8269 ± 0.0371` | **`0.8000`** | `0.80` |
| `RNN` | `0.9963 ± 0.0021` | `0.8023 ± 0.1580` | `0.9840 ± 0.0079` | `0.9906 ± 0.0031` | **`0.2000`** | `0.20` |
| `AR` | `0.9999 ± 0.0000` | `1.0000 ± 0.0000` | `0.9993 ± 0.0004` | `0.9989 ± 0.0006` | **`0.8000`** | `0.80` |
| `HMM` | `0.4293 ± 0.0792` | `0.4288 ± 0.1156` | `0.4669 ± 0.0916` | `0.4485 ± 0.0997` | **`-0.6000`** | `-0.60` |
| `Naive GAN` | `0.9855 ± 0.0037` | `0.9593 ± 0.0040` | `0.9902 ± 0.0028` | `0.9861 ± 0.0039` | **`-0.6000`** | `-0.60` |

* **Verification:** Every single one of the 5 Spearman correlations on `WWT` matches Table 5 to exact precision! Note also why Section 5.2 warns that `AR`'s `0.80` is misleading: on AR-generated synthetic data, all four models get near-degenerate $R^2 \in [0.9989, 1.0000]$ because AR produces near-deterministic sequences with minimal stochasticity. Notice similarly that `DG`'s four bars (`0.8269–0.8402`) have overlapping error bars (`±0.031`) larger than the gaps between regressors, making its single-point ranking sensitive to run variance.
* **Scientific Claim:** Visual backing for Table 5's WWT algorithm-comparison rank correlation.
